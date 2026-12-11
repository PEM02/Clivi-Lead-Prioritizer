"""Morning 8:00 AM queue scoring, live single-lead scoring, 1-click status tracking, and daily close."""

from __future__ import annotations

import json
import threading
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from clivi_prioritizer.config import Settings, load_settings
from clivi_prioritizer.model.features import (
    CATEGORICAL_FEATURES,
    FEATURE_DISPLAY_LABELS,
    build_feature_frame,
)
from clivi_prioritizer.storage import get_supabase_client

_QUEUE_LOCK = threading.Lock()
VALID_CALL_STATUSES = {"pendiente", "contesto", "no_contesto"}


@dataclass(frozen=True)
class ScoreResult:
    queue_path: Path
    simulation_path: Path
    queue_size: int
    total_expected_revenue_mxn: float
    simulation: dict[str, Any]


def _atomic_write_csv(df: pd.DataFrame, path: Path) -> None:
    """Write CSV atomically via a temporary file to prevent partial reads/corruptions."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp.csv")
    df.to_csv(tmp_path, index=False, encoding="utf-8-sig")
    tmp_path.replace(path)


def _extract_shap_matrix(explainer: Any, X_transformed: np.ndarray) -> np.ndarray:
    """Safely extract 2D (n_samples, n_features) SHAP values for the positive class."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw_vals = explainer.shap_values(X_transformed)

    if isinstance(raw_vals, list):
        arr = np.asarray(raw_vals[-1], dtype=float)
    else:
        arr = np.asarray(raw_vals, dtype=float)
        if arr.ndim == 3:
            arr = arr[:, :, -1]
    return arr


def _raw_feature_from_transformed(transformed_name: str) -> str:
    if transformed_name.startswith("cat__"):
        raw = transformed_name[len("cat__") :]
        for col in CATEGORICAL_FEATURES:
            if raw.startswith(f"{col}_"):
                return col
        return raw
    if transformed_name.startswith("num__"):
        return transformed_name[len("num__") :]
    return transformed_name


def _top_shap_reasons(
    shap_row: np.ndarray,
    feature_names: list[str],
    raw_row: pd.Series,
    top_k: int = 3,
) -> str:
    """Aggregate one-hot SHAP contributions back to original business features."""
    grouped: dict[str, float] = {}
    for idx, fname in enumerate(feature_names):
        base_col = _raw_feature_from_transformed(fname)
        grouped[base_col] = grouped.get(base_col, 0.0) + float(shap_row[idx])

    ranked = sorted(grouped.items(), key=lambda kv: abs(kv[1]), reverse=True)[:top_k]
    parts: list[str] = []
    for col, val in ranked:
        if abs(val) < 1e-4:
            continue
        sign = "+" if val > 0 else "-"
        label = FEATURE_DISPLAY_LABELS.get(col, col)
        if col in CATEGORICAL_FEATURES and col in raw_row.index:
            parts.append(f"{label}={raw_row[col]} ({sign}{abs(val):.2f})")
        else:
            parts.append(f"{label} ({sign}{abs(val):.2f})")
    return " | ".join(parts) if parts else "Sin factores dominantes"


def _assign_priority_tier(expected_rev: float, settings: Settings) -> str:
    t = settings.scoring.tier_thresholds
    if expected_rev >= t.p1_hot_min_expected_revenue:
        return "P1 - Crítico"
    if expected_rev >= t.p2_warm_min_expected_revenue:
        return "P2 - Alto"
    return "P3 - Estándar"


def _suggest_action(row: pd.Series) -> str:
    if row["resultado"] == "sin_contactar" and row["prioridad_tier"] == "P1 - Crítico":
        return "Llamada inmediata 8:00 AM + WhatsApp personalizado"
    if row["resultado"] == "sin_contactar":
        return "Primer contacto telefónico AM + mensaje de bienvenida"
    if row["prioridad_tier"] == "P1 - Crítico":
        return "Seguimiento prioritario de cierre (llamada AM)"
    if row["prioridad_tier"] == "P2 - Alto":
        return "Reintento de llamada + recordatorio de plan por WhatsApp"
    return "Seguimiento por WhatsApp / bloque vespertino"


def _assign_advisors(
    queue_df: pd.DataFrame,
    advisors: list[str],
    max_per_advisor: int,
) -> list[str]:
    """Keep existing advisor for active followups when under capacity; round-robin uncontacted leads."""
    loads = {adv: 0 for adv in advisors}
    assigned: list[str] = []

    for _, row in queue_df.iterrows():
        existing = row.get("asesor_limpio", "sin_asignar")
        if existing in loads and loads[existing] < max_per_advisor:
            chosen = existing
        else:
            chosen = min(advisors, key=lambda a: loads[a])
        loads[chosen] += 1
        assigned.append(chosen)
    return assigned


def _recompute_per_advisor_capacity(df: pd.DataFrame, settings: Settings) -> pd.Series:
    """Compute en_capacidad_hoy per advisor so nobody exceeds calls_per_advisor_per_day."""
    per_adv_cap = settings.scoring.calls_per_advisor_per_day
    estado_col = (
        df["estado_cola"].fillna("pendiente").astype(str)
        if "estado_cola" in df.columns
        else pd.Series("pendiente", index=df.index)
    )
    atendido_col = (
        df["atendido_por"].fillna("").astype(str)
        if "atendido_por" in df.columns
        else pd.Series("", index=df.index)
    )

    handled_mask = estado_col.isin(["contesto", "no_contesto"])
    handled_counts = atendido_col[handled_mask].value_counts().to_dict()
    pending_mask = estado_col == "pendiente"

    in_cap = pd.Series(False, index=df.index, dtype=bool)
    if pending_mask.any():
        pending_pos = df.loc[pending_mask].groupby("asesor_sugerido").cumcount() + 1
        remaining_quota = df.loc[pending_mask, "asesor_sugerido"].map(
            lambda adv: max(0, per_adv_cap - int(handled_counts.get(str(adv), 0)))
        )
        in_cap.loc[pending_mask] = pending_pos <= remaining_quota
    return in_cap


def _simulate_capacity_impact(
    queue_df: pd.DataFrame,
    bundle: dict[str, Any],
    settings: Settings,
) -> dict[str, Any]:
    """Technical evaluation: compare FIFO vs AI-prioritized queue under daily advisor capacity and OOT holdout."""
    daily_capacity = settings.scoring.advisors_count * settings.scoring.calls_per_advisor_per_day
    avg_call_hours = settings.scoring.avg_call_minutes / 60.0

    fifo_df = queue_df.sort_values(["fecha_registro_dt", "lead_id"], ascending=True)
    ai_df = queue_df.sort_values("priority_score", ascending=False)

    capacities = sorted(
        {
            min(len(queue_df), c)
            for c in [50, 75, 100, daily_capacity, 150, 200]
            if c > 0
        }
    )
    curve: list[dict[str, Any]] = []
    for cap in capacities:
        fifo_top = fifo_df.head(cap)
        ai_top = ai_df.head(cap)
        fifo_conv = float(fifo_top["prob_conversion"].sum())
        ai_conv = float(ai_top["prob_conversion"].sum())
        fifo_rev = float(fifo_top["ingreso_esperado_mxn"].sum())
        ai_rev = float(ai_top["ingreso_esperado_mxn"].sum())
        total_hours = max(cap * avg_call_hours, 1e-6)

        curve.append(
            {
                "capacidad_llamadas": int(cap),
                "horas_asesor": round(total_hours, 2),
                "fifo_conversiones_esperadas": round(fifo_conv, 2),
                "ai_conversiones_esperadas": round(ai_conv, 2),
                "lift_conversiones_pct": round(((ai_conv / fifo_conv) - 1) * 100, 2) if fifo_conv > 0 else 0.0,
                "fifo_ingreso_esperado_mxn": round(fifo_rev, 2),
                "ai_ingreso_esperado_mxn": round(ai_rev, 2),
                "lift_ingreso_pct": round(((ai_rev / fifo_rev) - 1) * 100, 2) if fifo_rev > 0 else 0.0,
                "fifo_ingreso_por_hora_mxn": round(fifo_rev / total_hours, 2),
                "ai_ingreso_por_hora_mxn": round(ai_rev / total_hours, 2),
            }
        )

    primary_row = next(
        (r for r in curve if r["capacidad_llamadas"] == min(len(queue_df), daily_capacity)),
        curve[0] if curve else {},
    )

    oot_eval = bundle.get("oot_holdout_eval", {})
    oot_backtest: dict[str, Any] = {}
    if oot_eval and oot_eval.get("y_true"):
        holdout = pd.DataFrame(oot_eval)
        holdout["expected_rev"] = holdout["y_prob"] * holdout["plan_de_interes"]
        k = max(1, int(round(len(holdout) * 0.30)))
        fifo_h = holdout.sort_values("fecha_registro_dt").head(k)
        ai_h = holdout.sort_values("expected_rev", ascending=False).head(k)
        fifo_sales = int(fifo_h["y_true"].sum())
        ai_sales = int(ai_h["y_true"].sum())
        fifo_h_rev = float((fifo_h["y_true"] * fifo_h["plan_de_interes"]).sum())
        ai_h_rev = float((ai_h["y_true"] * ai_h["plan_de_interes"]).sum())
        oot_backtest = {
            "oot_total_leads": int(len(holdout)),
            "oot_top_30pct_leads": int(k),
            "fifo_ventas_reales": fifo_sales,
            "ai_ventas_reales": ai_sales,
            "lift_ventas_reales_pct": round(((ai_sales / fifo_sales) - 1) * 100, 2)
            if fifo_sales > 0
            else None,
            "fifo_ingreso_real_mxn": round(fifo_h_rev, 2),
            "ai_ingreso_real_mxn": round(ai_h_rev, 2),
        }

    return {
        "daily_capacity_calls": int(daily_capacity),
        "advisors_count": int(settings.scoring.advisors_count),
        "calls_per_advisor_per_day": int(settings.scoring.calls_per_advisor_per_day),
        "avg_call_minutes": float(settings.scoring.avg_call_minutes),
        "queue_total_actionable": int(len(queue_df)),
        "queue_uncontacted_count": int((queue_df["resultado"] == "sin_contactar").sum()),
        "queue_followup_count": int((queue_df["resultado"] == "en_seguimiento").sum()),
        "primary_capacity_comparison": primary_row,
        "capacity_sensitivity_curve": curve,
        "oot_historical_backtest": oot_backtest,
    }


def run_scoring(
    settings: Settings | None = None,
    *,
    reference_time: str | pd.Timestamp | None = None,
    include_followups: bool = True,
    preserve_today_state: bool = False,
) -> ScoreResult:
    """Generate the prioritized queue CSV and technical impact simulation JSON."""
    cfg = settings or load_settings()
    clean_path = cfg.resolve_path(cfg.paths.clean_leads)
    model_path = cfg.resolve_path(cfg.paths.model_bundle)
    queue_path = cfg.resolve_path(cfg.paths.morning_queue)
    sim_path = cfg.resolve_path(cfg.paths.impact_simulation)

    if not clean_path.exists():
        raise FileNotFoundError(f"Cleaned leads parquet not found at {clean_path}. Run ETL first.")
    if not model_path.exists():
        raise FileNotFoundError(f"Model bundle not found at {model_path}. Run training first.")

    prev_state_map: dict[str, dict[str, Any]] = {}
    if preserve_today_state and queue_path.exists():
        prev_q = pd.read_csv(queue_path)
        if not prev_q.empty and "lead_id" in prev_q.columns:
            for _, r in prev_q.iterrows():
                lid = str(r["lead_id"])
                raw_st = str(r.get("estado_cola", "pendiente") or "pendiente")
                if raw_st == "atendida":
                    raw_st = "contesto"
                elif raw_st == "reintento":
                    raw_st = "no_contesto"
                prev_state_map[lid] = {
                    "estado_cola": raw_st if raw_st in VALID_CALL_STATUSES else "pendiente",
                    "atendido_por": "" if pd.isna(r.get("atendido_por")) else str(r.get("atendido_por", "")),
                    "atendido_at": "" if pd.isna(r.get("atendido_at")) else str(r.get("atendido_at", "")),
                    "asesor_sugerido": "" if pd.isna(r.get("asesor_sugerido")) else str(r.get("asesor_sugerido", "")),
                }

    df = pd.read_parquet(clean_path)
    df["fecha_registro_dt"] = pd.to_datetime(df["fecha_registro_dt"])
    bundle = joblib.load(model_path)

    if reference_time is None:
        max_reg = df["fecha_registro_dt"].max()
        same_day_cutoff = max_reg.normalize() + pd.Timedelta(hours=cfg.project.queue_cutoff_hour)
        ref_dt = same_day_cutoff if max_reg <= same_day_cutoff else same_day_cutoff + pd.Timedelta(days=1)
    else:
        ref_dt = pd.Timestamp(reference_time)

    statuses = ["sin_contactar", "en_seguimiento"] if include_followups else ["sin_contactar"]
    actionable = df[df["resultado"].isin(statuses)].copy()
    actionable = (
        actionable.sort_values(["fecha_registro_dt", "lead_id"])
        .drop_duplicates(subset=["telefono_norm"], keep="last")
        .reset_index(drop=True)
    )

    wait_now_hours = (
        (ref_dt - pd.to_datetime(actionable["fecha_registro_dt"])).dt.total_seconds() / 3600.0
    ).clip(lower=0.0, upper=72.0)
    X_now = build_feature_frame(actionable, wait_hours_override=wait_now_hours)
    delayed_wait = (wait_now_hours + 8.0).clip(upper=72.0)
    X_later = build_feature_frame(actionable, wait_hours_override=delayed_wait)

    preprocessor = bundle["preprocessor"]
    cal_model = bundle["calibrated_model"]
    explainer = bundle["explainer"]
    feature_names = bundle["feature_names"]

    X_now_t = preprocessor.transform(X_now)
    X_later_t = preprocessor.transform(X_later)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        prob_now = cal_model.predict_proba(X_now_t)[:, 1]
        prob_later = cal_model.predict_proba(X_later_t)[:, 1]

    shap_vals = _extract_shap_matrix(explainer, X_now_t)
    reasons = [
        _top_shap_reasons(shap_vals[i], feature_names, X_now.iloc[i], top_k=3)
        for i in range(len(actionable))
    ]

    plan_median = float(df["plan_de_interes"].median())
    plan_val = actionable["plan_de_interes"].fillna(plan_median).astype(float)

    actionable["fecha_cola_8am"] = ref_dt.strftime("%Y-%m-%d %H:%M")
    actionable["horas_esperando"] = wait_now_hours.round(2)
    actionable["prob_conversion"] = np.round(prob_now, 4)
    actionable["prob_si_espera_8h"] = np.round(prob_later, 4)
    actionable["urgencia_caida_prob"] = np.round(np.maximum(prob_now - prob_later, 0.0), 4)
    actionable["ingreso_esperado_mxn"] = np.round(prob_now * plan_val, 2)
    actionable["ingreso_en_riesgo_8h_mxn"] = np.round(
        np.maximum(prob_now - prob_later, 0.0) * plan_val, 2
    )
    actionable["ingreso_por_hora_asesor_mxn"] = np.round(
        actionable["ingreso_esperado_mxn"] * (60.0 / cfg.scoring.avg_call_minutes), 2
    )

    uncontacted_boost = np.where(actionable["resultado"] == "sin_contactar", 1.15, 1.0)
    actionable["priority_score"] = np.round(
        (actionable["ingreso_esperado_mxn"] + 0.5 * actionable["ingreso_en_riesgo_8h_mxn"])
        * uncontacted_boost,
        2,
    )
    actionable["prioridad_tier"] = actionable["ingreso_esperado_mxn"].apply(
        lambda v: _assign_priority_tier(float(v), cfg)
    )
    actionable["razones_shap"] = reasons

    actionable["estado_cola"] = "pendiente"
    actionable["atendido_por"] = ""
    actionable["atendido_at"] = ""
    if prev_state_map:
        for idx, lid in actionable["lead_id"].astype(str).items():
            if lid in prev_state_map:
                st_info = prev_state_map[lid]
                actionable.at[idx, "estado_cola"] = st_info["estado_cola"]
                actionable.at[idx, "atendido_por"] = st_info["atendido_por"]
                actionable.at[idx, "atendido_at"] = st_info["atendido_at"]

    status_order = {"pendiente": 0, "no_contesto": 1, "contesto": 2}
    actionable["_sort_status"] = actionable["estado_cola"].map(status_order).fillna(0)
    actionable = (
        actionable.sort_values(
            ["_sort_status", "priority_score", "ingreso_esperado_mxn", "horas_esperando"],
            ascending=[True, False, False, True],
        )
        .drop(columns=["_sort_status"])
        .reset_index(drop=True)
    )
    actionable["ranking"] = np.arange(1, len(actionable) + 1)

    known_advisors = sorted(
        a for a in df["asesor"].dropna().unique().tolist() if str(a).strip() != ""
    )
    if not known_advisors:
        known_advisors = [f"Asesor {chr(65 + i)}" for i in range(cfg.scoring.advisors_count)]
    actionable["asesor_sugerido"] = _assign_advisors(
        actionable,
        known_advisors,
        max_per_advisor=cfg.scoring.calls_per_advisor_per_day,
    )
    if prev_state_map:
        for idx, lid in actionable["lead_id"].astype(str).items():
            if lid in prev_state_map and prev_state_map[lid]["asesor_sugerido"] in known_advisors:
                actionable.at[idx, "asesor_sugerido"] = prev_state_map[lid]["asesor_sugerido"]

    actionable["accion_sugerida"] = actionable.apply(_suggest_action, axis=1)
    actionable["en_capacidad_hoy"] = _recompute_per_advisor_capacity(actionable, cfg)

    output_cols = [
        "ranking",
        "prioridad_tier",
        "en_capacidad_hoy",
        "estado_cola",
        "asesor_sugerido",
        "atendido_por",
        "atendido_at",
        "lead_id",
        "telefono",
        "resultado",
        "canal",
        "anuncio_limpio",
        "objetivo",
        "estado",
        "edad_limpia",
        "plan_de_interes",
        "fecha_registro_dt",
        "fecha_cola_8am",
        "horas_esperando",
        "num_registros_previos",
        "prob_conversion",
        "urgencia_caida_prob",
        "ingreso_esperado_mxn",
        "ingreso_en_riesgo_8h_mxn",
        "ingreso_por_hora_asesor_mxn",
        "priority_score",
        "razones_shap",
        "accion_sugerida",
    ]
    queue_out = actionable[output_cols].copy()

    sim_path.parent.mkdir(parents=True, exist_ok=True)
    with _QUEUE_LOCK:
        _atomic_write_csv(queue_out, queue_path)

    sb = get_supabase_client()
    if sb.enabled:
        sb.upsert_records("queue_state", queue_out.to_dict(orient="records"), on_conflict="lead_id")

    simulation = _simulate_capacity_impact(actionable, bundle, cfg)
    simulation["reference_time_8am"] = str(ref_dt)
    simulation["model_name"] = bundle["model_name"]
    with sim_path.open("w", encoding="utf-8") as fh:
        json.dump(simulation, fh, indent=2, ensure_ascii=False)

    return ScoreResult(
        queue_path=queue_path,
        simulation_path=sim_path,
        queue_size=len(queue_out),
        total_expected_revenue_mxn=round(float(queue_out["ingreso_esperado_mxn"].sum()), 2),
        simulation=simulation,
    )


def score_incoming_lead(
    lead_data: dict[str, Any],
    settings: Settings | None = None,
    *,
    append_to_queue: bool = True,
) -> dict[str, Any]:
    """Score a single newly arrived lead in real time and optionally upsert it into cola_matutina.csv."""
    cfg = settings or load_settings()
    model_path = cfg.resolve_path(cfg.paths.model_bundle)
    queue_path = cfg.resolve_path(cfg.paths.morning_queue)
    clean_path = cfg.resolve_path(cfg.paths.clean_leads)

    if not model_path.exists():
        raise FileNotFoundError(f"Model bundle not found at {model_path}. Run training first.")

    bundle = joblib.load(model_path)
    now_dt = pd.Timestamp(lead_data.get("fecha_registro_dt") or pd.Timestamp.now()).floor("min")
    telefono_raw = str(lead_data.get("telefono", "55-00000000")).strip()
    telefono_norm = "".join(ch for ch in telefono_raw if ch.isdigit())

    existing_queue = pd.read_csv(queue_path) if queue_path.exists() else pd.DataFrame()

    num_prev = int(lead_data.get("num_registros_previos", 0))
    gasto_dia = float(lead_data.get("gasto_canal_dia", 0.0))
    gasto_7d = float(lead_data.get("gasto_canal_7d", 0.0))
    known_advisors = [f"Asesor {chr(65 + i)}" for i in range(cfg.scoring.advisors_count)]

    if clean_path.exists():
        hist = pd.read_parquet(clean_path)
        if telefono_norm and "telefono_norm" in hist.columns:
            num_prev = max(num_prev, int((hist["telefono_norm"].astype(str) == telefono_norm).sum()))
        canal_val = str(lead_data.get("canal", "Meta"))
        canal_rows = hist[hist["canal"] == canal_val]
        if not canal_rows.empty:
            if gasto_dia == 0.0 and "gasto_canal_dia" in canal_rows.columns:
                gasto_dia = float(canal_rows["gasto_canal_dia"].iloc[-1])
            if gasto_7d == 0.0 and "gasto_canal_7d" in canal_rows.columns:
                gasto_7d = float(canal_rows["gasto_canal_7d"].iloc[-1])
        advisors_in_hist = sorted(a for a in hist["asesor"].dropna().unique().tolist() if str(a).strip())
        if advisors_in_hist:
            known_advisors = advisors_in_hist

    edad_raw = pd.to_numeric(lead_data.get("edad"), errors="coerce")
    anom_edad = bool(
        pd.isna(edad_raw)
        or float(edad_raw) < cfg.etl.min_valid_age
        or float(edad_raw) > cfg.etl.max_valid_age
    )
    edad_limpia = np.nan if anom_edad else float(edad_raw)
    plan_val = float(lead_data.get("plan_de_interes", 1599.0))
    anuncio_val = str(lead_data.get("anuncio") or "sin_anuncio").strip() or "sin_anuncio"

    lead_id = str(lead_data.get("lead_id") or f"LIVE-{now_dt.strftime('%H%M%S')}")
    single_df = pd.DataFrame(
        [
            {
                "lead_id": lead_id,
                "telefono": telefono_raw,
                "resultado": "sin_contactar",
                "canal": str(lead_data.get("canal", "Google")),
                "anuncio_limpio": anuncio_val,
                "objetivo": str(lead_data.get("objetivo", "control de peso")),
                "estado": str(lead_data.get("estado", "CDMX")),
                "edad_limpia": edad_limpia,
                "anom_edad": anom_edad,
                "plan_de_interes": plan_val,
                "fecha_registro_dt": now_dt,
                "num_registros_previos": num_prev,
                "gasto_canal_dia": gasto_dia,
                "gasto_canal_7d": gasto_7d,
            }
        ]
    )

    wait_now = float(lead_data.get("horas_espera", 0.0))
    X_now = build_feature_frame(single_df, wait_hours_override=wait_now)
    X_later = build_feature_frame(single_df, wait_hours_override=min(wait_now + 8.0, 72.0))

    preprocessor = bundle["preprocessor"]
    cal_model = bundle["calibrated_model"]
    explainer = bundle["explainer"]
    feature_names = bundle["feature_names"]

    X_now_t = preprocessor.transform(X_now)
    X_later_t = preprocessor.transform(X_later)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        prob_now = float(cal_model.predict_proba(X_now_t)[0, 1])
        prob_later = float(cal_model.predict_proba(X_later_t)[0, 1])

    shap_vals = _extract_shap_matrix(explainer, X_now_t)
    reasons = _top_shap_reasons(shap_vals[0], feature_names, X_now.iloc[0], top_k=3)

    urg_drop = max(prob_now - prob_later, 0.0)
    ingreso_esp = round(prob_now * plan_val, 2)
    ingreso_riesgo = round(urg_drop * plan_val, 2)
    ingreso_hora = round(ingreso_esp * (60.0 / cfg.scoring.avg_call_minutes), 2)
    priority_score = round((ingreso_esp + 0.5 * ingreso_riesgo) * 1.15, 2)
    tier = _assign_priority_tier(ingreso_esp, cfg)

    loads = {adv: 0 for adv in known_advisors}
    if not existing_queue.empty and "asesor_sugerido" in existing_queue.columns:
        active_cap = existing_queue
        if "estado_cola" in active_cap.columns:
            active_cap = active_cap[active_cap["estado_cola"].fillna("pendiente") == "pendiente"]
        if "en_capacidad_hoy" in active_cap.columns:
            active_cap = active_cap[active_cap["en_capacidad_hoy"] == True]  # noqa: E712
        counts = active_cap["asesor_sugerido"].value_counts().to_dict()
        for adv in loads:
            loads[adv] = int(counts.get(adv, 0))
    chosen_advisor = str(lead_data.get("asesor_sugerido") or min(known_advisors, key=lambda a: loads[a]))

    row_dict = {
        "ranking": 1,
        "prioridad_tier": tier,
        "en_capacidad_hoy": True,
        "estado_cola": "pendiente",
        "asesor_sugerido": chosen_advisor,
        "atendido_por": "",
        "atendido_at": "",
        "lead_id": lead_id,
        "telefono": telefono_raw,
        "resultado": "sin_contactar",
        "canal": single_df["canal"].iloc[0],
        "anuncio_limpio": anuncio_val,
        "objetivo": single_df["objetivo"].iloc[0],
        "estado": single_df["estado"].iloc[0],
        "edad_limpia": edad_limpia,
        "plan_de_interes": plan_val,
        "fecha_registro_dt": now_dt.strftime("%Y-%m-%d %H:%M:%S"),
        "fecha_cola_8am": now_dt.strftime("%Y-%m-%d %H:%M"),
        "horas_esperando": round(wait_now, 2),
        "num_registros_previos": num_prev,
        "prob_conversion": round(prob_now, 4),
        "urgencia_caida_prob": round(urg_drop, 4),
        "ingreso_esperado_mxn": ingreso_esp,
        "ingreso_en_riesgo_8h_mxn": ingreso_riesgo,
        "ingreso_por_hora_asesor_mxn": ingreso_hora,
        "priority_score": priority_score,
        "razones_shap": reasons,
        "accion_sugerida": _suggest_action(
            pd.Series({"resultado": "sin_contactar", "prioridad_tier": tier})
        ),
    }

    if append_to_queue:
        new_row_df = pd.DataFrame([row_dict])
        if not existing_queue.empty:
            existing_norm = existing_queue["telefono"].astype(str).str.replace(r"\D+", "", regex=True)
            merged = pd.concat(
                [existing_queue[existing_norm != telefono_norm], new_row_df],
                ignore_index=True,
            )
        else:
            merged = new_row_df

        status_order = {"pendiente": 0, "no_contesto": 1, "contesto": 2}
        if "estado_cola" not in merged.columns:
            merged["estado_cola"] = "pendiente"
        merged["_sort_status"] = merged["estado_cola"].fillna("pendiente").map(status_order).fillna(0)
        merged = (
            merged.sort_values(
                ["_sort_status", "priority_score", "ingreso_esperado_mxn", "horas_esperando"],
                ascending=[True, False, False, True],
            )
            .drop(columns=["_sort_status"])
            .reset_index(drop=True)
        )
        merged["ranking"] = np.arange(1, len(merged) + 1)
        merged["en_capacidad_hoy"] = _recompute_per_advisor_capacity(merged, cfg)

        with _QUEUE_LOCK:
            _atomic_write_csv(merged, queue_path)

        sb = get_supabase_client()
        if sb.enabled:
            sb.upsert_records("queue_state", [row_dict], on_conflict="lead_id")

        row_dict["ranking"] = int(merged.loc[merged["lead_id"] == lead_id, "ranking"].iloc[0])
        row_dict["en_capacidad_hoy"] = bool(
            merged.loc[merged["lead_id"] == lead_id, "en_capacidad_hoy"].iloc[0]
        )

    return row_dict


def update_lead_call_status(
    lead_id: str,
    new_status: str,
    actor: str,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Update a lead's lightweight call state (`pendiente`, `contesto`, `no_contesto`) with actor attribution."""
    if new_status not in VALID_CALL_STATUSES:
        raise ValueError(f"Invalid status '{new_status}'. Expected one of {VALID_CALL_STATUSES}.")

    cfg = settings or load_settings()
    queue_path = cfg.resolve_path(cfg.paths.morning_queue)
    if not queue_path.exists():
        raise FileNotFoundError(f"Queue CSV not found at {queue_path}.")

    with _QUEUE_LOCK:
        df = pd.read_csv(queue_path)
        for col, default in [("estado_cola", "pendiente"), ("atendido_por", ""), ("atendido_at", "")]:
            if col not in df.columns:
                df[col] = default

        df["estado_cola"] = df["estado_cola"].fillna("pendiente").astype(str)
        df["atendido_por"] = df["atendido_por"].fillna("").astype(str)
        df["atendido_at"] = df["atendido_at"].fillna("").astype(str)

        mask = df["lead_id"].astype(str) == str(lead_id)
        if not mask.any():
            raise KeyError(f"Lead '{lead_id}' not found in {queue_path}.")

        now_str = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
        df.loc[mask, "estado_cola"] = new_status
        if new_status == "pendiente":
            df.loc[mask, "atendido_por"] = ""
            df.loc[mask, "atendido_at"] = ""
        else:
            df.loc[mask, "atendido_por"] = actor
            df.loc[mask, "atendido_at"] = now_str

        status_order = {"pendiente": 0, "no_contesto": 1, "contesto": 2}
        df["_sort_status"] = df["estado_cola"].map(status_order).fillna(0)
        df = (
            df.sort_values(
                ["_sort_status", "priority_score", "ingreso_esperado_mxn", "horas_esperando"],
                ascending=[True, False, False, True],
            )
            .drop(columns=["_sort_status"])
            .reset_index(drop=True)
        )
        df["ranking"] = np.arange(1, len(df) + 1)
        df["en_capacidad_hoy"] = _recompute_per_advisor_capacity(df, cfg)
        _atomic_write_csv(df, queue_path)

    updated_row = df.loc[df["lead_id"].astype(str) == str(lead_id)].iloc[0].to_dict()
    sb = get_supabase_client()
    if sb.enabled:
        sb.upsert_records("queue_state", [updated_row], on_conflict="lead_id")
    return updated_row


def reassign_lead_advisor(
    lead_id: str,
    new_advisor: str,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Reassign a single lead to another advisor, recompute per-advisor capacity, and persist atomically."""
    cfg = settings or load_settings()
    queue_path = cfg.resolve_path(cfg.paths.morning_queue)
    if not queue_path.exists():
        raise FileNotFoundError(f"Queue CSV not found at {queue_path}.")

    clean_advisor = str(new_advisor).strip()
    if not clean_advisor:
        raise ValueError("El asesor destino no puede estar vacío.")

    with _QUEUE_LOCK:
        df = pd.read_csv(queue_path)
        mask = df["lead_id"].astype(str) == str(lead_id)
        if not mask.any():
            raise KeyError(f"Lead {lead_id} not found in queue.")

        old_advisor = str(df.loc[mask, "asesor_sugerido"].iloc[0])
        df.loc[mask, "asesor_sugerido"] = clean_advisor
        df["en_capacidad_hoy"] = _recompute_per_advisor_capacity(df, cfg)
        _atomic_write_csv(df, queue_path)

    updated_row = df.loc[df["lead_id"].astype(str) == str(lead_id)].iloc[0].to_dict()
    sb = get_supabase_client()
    if sb.enabled:
        sb.upsert_records("queue_state", [updated_row], on_conflict="lead_id")
    return {
        "lead_id": str(lead_id),
        "old_advisor": old_advisor,
        "new_advisor": clean_advisor,
        "row": updated_row,
    }


def reassign_advisor_pending_calls(
    from_advisor: str,
    target_advisor: str | None = None,
    settings: Settings | None = None,
    *,
    only_today_capacity: bool = True,
) -> dict[str, Any]:
    """Reassign all pending calls of an advisor to a specific teammate or evenly across the rest."""
    cfg = settings or load_settings()
    queue_path = cfg.resolve_path(cfg.paths.morning_queue)
    if not queue_path.exists():
        raise FileNotFoundError(f"Queue CSV not found at {queue_path}.")

    with _QUEUE_LOCK:
        df = pd.read_csv(queue_path)
        all_advisors = sorted(
            a for a in df["asesor_sugerido"].dropna().astype(str).unique().tolist() if a.strip() != ""
        )
        other_advisors = [a for a in all_advisors if a != from_advisor]
        if not other_advisors:
            raise ValueError("No hay otros asesores disponibles para reasignar.")

        if target_advisor is not None:
            clean_target = str(target_advisor).strip()
            if clean_target == from_advisor:
                raise ValueError("El asesor destino debe ser distinto al asesor origen.")
            targets = [clean_target]
        else:
            targets = other_advisors

        mask = (df["asesor_sugerido"].astype(str) == str(from_advisor)) & (
            df["estado_cola"].fillna("pendiente").astype(str) == "pendiente"
        )
        if only_today_capacity and "en_capacidad_hoy" in df.columns:
            mask = mask & (df["en_capacidad_hoy"] == True)  # noqa: E712

        idxs = df.index[mask].tolist()
        if not idxs:
            return {
                "from_advisor": from_advisor,
                "moved_count": 0,
                "distribution": {},
            }

        dist: dict[str, int] = {}
        for i, row_idx in enumerate(idxs):
            dest = targets[i % len(targets)]
            df.at[row_idx, "asesor_sugerido"] = dest
            dist[dest] = dist.get(dest, 0) + 1

        df["en_capacidad_hoy"] = _recompute_per_advisor_capacity(df, cfg)
        _atomic_write_csv(df, queue_path)

    sb = get_supabase_client()
    if sb.enabled:
        moved_records = df.loc[idxs].to_dict(orient="records")
        sb.upsert_records("queue_state", moved_records, on_conflict="lead_id")

    return {
        "from_advisor": from_advisor,
        "moved_count": len(idxs),
        "distribution": dist,
    }


def close_day(
    settings: Settings | None = None,
    *,
    fecha_corte: str | None = None,
    actor: str = "Sistema",
) -> dict[str, Any]:
    """Close the daily shift: archive snapshot and save real operational call counts (no estimated revenue)."""
    cfg = settings or load_settings()
    queue_path = cfg.resolve_path(cfg.paths.morning_queue)
    history_dir = cfg.resolve_path(cfg.paths.history_dir)

    if not queue_path.exists():
        raise FileNotFoundError(f"Queue CSV not found at {queue_path}.")

    df = pd.read_csv(queue_path)
    for col, default in [("estado_cola", "pendiente"), ("atendido_por", "")]:
        if col not in df.columns:
            df[col] = default

    df["estado_cola"] = df["estado_cola"].fillna("pendiente").astype(str)
    df["atendido_por"] = df["atendido_por"].fillna("").astype(str)

    corte = fecha_corte or pd.Timestamp.now().strftime("%Y-%m-%d")
    closed_utc = datetime.now(timezone.utc).isoformat()

    history_dir.mkdir(parents=True, exist_ok=True)
    snapshot_path = history_dir / f"cola_cierre_{corte}.csv"
    report_path = history_dir / f"resumen_{corte}.json"
    _atomic_write_csv(df, snapshot_path)

    answered = df[df["estado_cola"] == "contesto"]
    no_answer = df[df["estado_cola"] == "no_contesto"]
    pending = df[df["estado_cola"] == "pendiente"]

    advisors = sorted(df["asesor_sugerido"].dropna().unique().tolist())
    por_asesor: dict[str, dict[str, Any]] = {}
    for adv in advisors:
        adv_ans = int((answered["atendido_por"] == adv).sum())
        adv_no = int((no_answer["atendido_por"] == adv).sum())
        adv_tot = adv_ans + adv_no
        adv_pend = int((pending["asesor_sugerido"] == adv).sum())
        por_asesor[adv] = {
            "contesto": adv_ans,
            "no_contesto": adv_no,
            "total_llamadas": adv_tot,
            "tasa_contacto_pct": round((adv_ans / adv_tot * 100), 1) if adv_tot > 0 else 0.0,
            "pendientes": adv_pend,
        }

    report = {
        "fecha_corte": corte,
        "closed_at_utc": closed_utc,
        "closed_by": actor,
        "total_en_cola": int(len(df)),
        "contestaron_hoy": int(len(answered)),
        "no_contestaron_hoy": int(len(no_answer)),
        "pendientes_sin_marcar": int(len(pending)),
        "por_asesor": por_asesor,
        "snapshot_path": str(snapshot_path),
    }
    with report_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)

    sb = get_supabase_client()
    if sb.enabled:
        sb.upsert_records(
            "daily_reports",
            [
                {
                    "fecha_corte": corte,
                    "closed_at_utc": closed_utc,
                    "total_en_cola": report["total_en_cola"],
                    "contestaron_hoy": report["contestaron_hoy"],
                    "no_contestaron_hoy": report["no_contestaron_hoy"],
                    "pendientes_sin_marcar": report["pendientes_sin_marcar"],
                    "resumen_json": report,
                }
            ],
            on_conflict="fecha_corte",
        )

    return report


def start_new_day(
    settings: Settings | None = None,
    *,
    reference_time: str | pd.Timestamp | None = None,
) -> ScoreResult:
    """Start a fresh morning shift with clean 0/25 counters and latest overnight leads."""
    return run_scoring(
        settings=settings,
        reference_time=reference_time,
        include_followups=True,
        preserve_today_state=False,
    )
