"""Typer CLI orchestrating ETL, OOT training, HITL promotion, morning scoring, and drift checks."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer

from clivi_prioritizer.config import load_settings
from clivi_prioritizer.etl.cleaner import run_etl
from clivi_prioritizer.model.scorer import (
    close_day,
    run_scoring,
    score_incoming_lead,
    start_new_day,
)
from clivi_prioritizer.model.trainer import (
    evaluate_promotion_gate,
    promote_candidate,
    train_pipeline,
)
from clivi_prioritizer.monitoring.drift_detector import run_drift_detection

app = typer.Typer(
    name="clivi-prioritizer",
    help="Sistema modular de priorización matutina de leads para Clivi (Misión A).",
    no_args_is_help=True,
)


@app.command()
def etl(
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Ruta a settings.yaml"),
) -> None:
    """Limpia leads crudos, estandariza fechas y separa anomalías."""
    settings = load_settings(config)
    res = run_etl(settings)
    typer.echo(
        f"[ETL OK] Filas limpias: {res.total_rows:,} | Teléfonos únicos: {res.unique_phones:,} "
        f"| Anomalías auditadas: {res.anomaly_rows:,}"
    )
    typer.echo(f"  -> Clean: {res.clean_path}")
    typer.echo(f"  -> Anomalies: {res.anomalies_path}")


@app.command()
def train(
    model: str = typer.Option("auto", "--model", "-m", help="Modelo: auto | lightgbm | logistic_regression"),
    auto_promote: bool = typer.Option(
        False,
        "--auto-promote",
        help="Promover automáticamente candidate_bundle -> model_bundle sin espera HITL.",
    ),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Ruta a settings.yaml"),
) -> None:
    """Entrena modelos calibrados en split OOT, genera explainer SHAP y guarda candidato."""
    settings = load_settings(config)
    res = train_pipeline(settings, model_choice=model, auto_promote=auto_promote)
    winner_m = res.metrics["oot_comparison"][res.winner_name]
    typer.echo(
        f"[TRAIN OK] Ganador OOT: {res.winner_name} | ROC-AUC: {winner_m['roc_auc']:.4f} "
        f"| PR-AUC: {winner_m['pr_auc']:.4f} | Brier: {winner_m['brier_score']:.5f} "
        f"| Top-20% Lift: {winner_m['top_20pct_lift']:.2f}x"
    )
    typer.echo(f"  -> Candidato: {res.candidate_path}")
    typer.echo(f"  -> Promovido a producción: {'Sí' if res.promoted else 'No (pendiente validación HITL)'}")


@app.command()
def promote(
    force: bool = typer.Option(False, "--force", help="Forzar promoción ignorando compuertas OOT."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Solo evaluar compuertas sin promover."),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Ruta a settings.yaml"),
) -> None:
    """Flujo Human-in-the-Loop: evalúa y promueve candidate_bundle.joblib a model_bundle.joblib."""
    settings = load_settings(config)
    gate = evaluate_promotion_gate(settings)
    typer.echo(f"[HITL GATE] Candidato: {gate['candidate_model']} | Pasa compuerta: {gate['passes_gate']}")
    typer.echo(f"  -> {gate['reason']}")
    if dry_run:
        return
    out = promote_candidate(settings, force=force)
    typer.echo(f"[PROMOTED] Modelo activo actualizado: {out['model_name']} ({out['model_path']})")


@app.command()
def score(
    reference_time: Optional[str] = typer.Option(
        None,
        "--reference-time",
        help="Timestamp de corte 8:00 AM (ej. '2026-11-09 08:00').",
    ),
    only_uncontacted: bool = typer.Option(
        False,
        "--only-uncontacted",
        help="Incluir únicamente leads sin_contactar (omitir en_seguimiento).",
    ),
    preserve_state: bool = typer.Option(
        False,
        "--preserve-state/--reset-day",
        help="Preservar las llamadas atendidas/reintentos de hoy al regenerar la cola.",
    ),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Ruta a settings.yaml"),
) -> None:
    """Genera la cola priorizada de las 8:00 AM con razones SHAP y simulación de impacto."""
    settings = load_settings(config)
    res = run_scoring(
        settings,
        reference_time=reference_time,
        include_followups=not only_uncontacted,
        preserve_today_state=preserve_state,
    )
    prim = res.simulation.get("primary_capacity_comparison", {})
    typer.echo(
        f"[SCORE OK] Cola generada: {res.queue_size:,} leads | "
        f"Ingreso esperado total: ${res.total_expected_revenue_mxn:,.2f} MXN"
    )
    if prim:
        typer.echo(
            f"  -> Capacidad {prim['capacidad_llamadas']} llamadas/día: "
            f"IA ${prim['ai_ingreso_esperado_mxn']:,.2f} vs FIFO ${prim['fifo_ingreso_esperado_mxn']:,.2f} "
            f"(+{prim['lift_ingreso_pct']:.1f}% ingreso esperado)"
        )
    typer.echo(f"  -> Cola CSV: {res.queue_path}")
    typer.echo(f"  -> Simulación JSON: {res.simulation_path}")


@app.command("score-live")
def score_live(
    canal: str = typer.Option("Google", "--canal", help="Canal: Google | Meta | TikTok | Referido | Organico"),
    plan: float = typer.Option(2499.0, "--plan", help="Plan de interés: 1299 | 1599 | 2499"),
    objetivo: str = typer.Option("control de peso", "--objetivo", help="control de peso | diabetes tipo 2"),
    estado: str = typer.Option("CDMX", "--estado", help="Estado de la República"),
    edad: int = typer.Option(38, "--edad", help="Edad del paciente"),
    telefono: str = typer.Option("55-99990001", "--telefono", help="Teléfono del lead"),
    anuncio: str = typer.Option("Busqueda marca", "--anuncio", help="Anuncio de origen"),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Ruta a settings.yaml"),
) -> None:
    """Puntúa un lead recién llegado en tiempo real y actualiza cola_matutina.csv al instante."""
    settings = load_settings(config)
    res = score_incoming_lead(
        {
            "canal": canal,
            "plan_de_interes": plan,
            "objetivo": objetivo,
            "estado": estado,
            "edad": edad,
            "telefono": telefono,
            "anuncio": anuncio,
        },
        settings,
        append_to_queue=True,
    )
    typer.echo(
        f"[LIVE SCORE OK] {res['lead_id']} -> Ranking #{res['ranking']} ({res['prioridad_tier']}) "
        f"| Asesor: {res['asesor_sugerido']} | Prob: {res['prob_conversion']*100:.1f}% "
        f"| Ingreso esp: ${res['ingreso_esperado_mxn']:,.2f} MXN"
    )
    typer.echo(f"  -> Razones: {res['razones_shap']}")


@app.command("close-day")
def close_day_cmd(
    fecha_corte: Optional[str] = typer.Option(None, "--fecha", help="Fecha de corte YYYY-MM-DD."),
    actor: str = typer.Option("Sistema", "--actor", help="Quién ejecuta el cierre."),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Ruta a settings.yaml"),
) -> None:
    """Cierra la jornada: guarda el snapshot y el conteo real de llamadas (contestó / no contestó)."""
    settings = load_settings(config)
    rep = close_day(settings, fecha_corte=fecha_corte, actor=actor)
    typer.echo(
        f"[CLOSE-DAY OK] Corte {rep['fecha_corte']} | Contestó: {rep['contestaron_hoy']} | "
        f"No contestó: {rep['no_contestaron_hoy']} | Pendientes: {rep['pendientes_sin_marcar']}"
    )
    typer.echo(f"  -> Snapshot: {rep['snapshot_path']}")


@app.command("start-day")
def start_day_cmd(
    reference_time: Optional[str] = typer.Option(
        None,
        "--reference-time",
        help="Timestamp de apertura 8:00 AM (ej. '2026-11-10 08:00').",
    ),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Ruta a settings.yaml"),
) -> None:
    """Inicia una nueva jornada 8:00 AM: corre ETL con leads nocturnos y reinicia contadores."""
    settings = load_settings(config)
    etl_res = run_etl(settings)
    res = start_new_day(settings, reference_time=reference_time)
    typer.echo(f"[START-DAY OK] ETL: {etl_res.total_rows:,} filas | Nueva cola: {res.queue_size:,} leads")


@app.command()
def drift(
    window_days: Optional[int] = typer.Option(None, "--window-days", help="Ventana reciente en días."),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Ruta a settings.yaml"),
) -> None:
    """Ejecuta monitoreo independiente de Data Drift (PSI + KS) y guarda drift_report.json."""
    settings = load_settings(config)
    res = run_drift_detection(settings, recent_window_days=window_days)
    flagged = ", ".join(res.report["flagged_features"]) if res.report["flagged_features"] else "Ninguna"
    typer.echo(f"[DRIFT {res.overall_status}] Features con alerta: {flagged}")
    typer.echo(f"  -> Reporte: {res.report_path}")


@app.command("run-all")
def run_all(
    model: str = typer.Option("auto", "--model", "-m", help="Modelo: auto | lightgbm | logistic_regression"),
    auto_promote: bool = typer.Option(True, "--auto-promote/--no-auto-promote"),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Ruta a settings.yaml"),
) -> None:
    """Ejecuta el pipeline completo: ETL -> Train -> Score 8:00 AM -> Drift."""
    settings = load_settings(config)
    etl_res = run_etl(settings)
    typer.echo(f"[1/4 ETL] {etl_res.total_rows:,} filas limpias | {etl_res.anomaly_rows:,} anomalías")

    train_res = train_pipeline(settings, model_choice=model, auto_promote=auto_promote)
    m = train_res.metrics["oot_comparison"][train_res.winner_name]
    typer.echo(
        f"[2/4 TRAIN] Ganador: {train_res.winner_name} | ROC-AUC={m['roc_auc']:.4f} "
        f"| PR-AUC={m['pr_auc']:.4f} | Brier={m['brier_score']:.5f}"
    )

    score_res = run_scoring(settings)
    prim = score_res.simulation.get("primary_capacity_comparison", {})
    typer.echo(
        f"[3/4 SCORE] Cola 8:00 AM: {score_res.queue_size:,} leads | "
        f"Lift ingreso (+{prim.get('lift_ingreso_pct', 0):.1f}% vs FIFO)"
    )

    drift_res = run_drift_detection(settings)
    typer.echo(f"[4/4 DRIFT] Estado global: {drift_res.overall_status} -> {drift_res.report_path}")


if __name__ == "__main__":
    app()
