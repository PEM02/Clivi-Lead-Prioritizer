"""Simulador externo de corte diario del CRM sobre el archivo maestro de leads.

Respeta estrictamente la separacion de responsabilidades: el dashboard nunca escribe al CRM.
Este script actua como un "CRM falso" para demos y pruebas reproducibles:
  1. Inyectar uno o mas CSVs nuevos (leads nocturnos o actualizaciones de estatus) al maestro.
  2. Simular cierres/perdidas del dia en el CRM (`--simular-cierres N`), marcando N leads abiertos
     como `venta`, `no_interesado` o `no_contesta` para demostrar como se drena la cola.
  3. Resetear el archivo maestro a su estado original (`leads_ficticios.csv` de la raiz).

Ejemplos:
  uv run python scripts/simular_corte_crm.py --reset
  uv run python scripts/simular_corte_crm.py --inyectar data/raw/demo_corte_nocturno_2026-11-09.csv
  uv run python scripts/simular_corte_crm.py --simular-cierres 10 --inyectar data/raw/demo_corte_nocturno_2026-11-09.csv
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from clivi_prioritizer.config import load_settings
from clivi_prioritizer.etl.cleaner import run_etl
from clivi_prioritizer.model.scorer import start_new_day

REQUIRED_COLUMNS = [
    "lead_id",
    "fecha_registro",
    "canal",
    "anuncio",
    "estado",
    "edad",
    "objetivo",
    "plan_de_interes",
    "telefono",
    "asesor",
    "primer_contacto",
    "resultado",
    "monto_venta",
]

ADVISORS = ["Asesor A", "Asesor B", "Asesor C", "Asesor D", "Asesor E"]


def _read_clean_csv(path: Path) -> pd.DataFrame:
    """Lee un CSV tolerando BOM, separador ';' de Excel, filas vacias y columnas Unnamed."""
    df: pd.DataFrame | None = None
    for enc in ("utf-8-sig", "latin-1"):
        try:
            df = pd.read_csv(path, encoding=enc)
            if len(df.columns) == 1 and ";" in str(df.columns[0]):
                df = pd.read_csv(path, encoding=enc, sep=";")
            break
        except UnicodeDecodeError:
            continue
    if df is None:
        df = pd.read_csv(path)
    df.columns = [str(c).strip().lstrip("\ufeff") for c in df.columns]
    df = df.loc[:, ~df.columns.str.match(r"^Unnamed:\s*\d+$")]
    df = df.dropna(how="all").reset_index(drop=True)
    return df


def _queue_count(queue_path: Path) -> int:
    if not queue_path.exists():
        return 0
    return int(len(pd.read_csv(queue_path)))


def reset_master(
    master_path: Path,
    backup_source: Path,
    history_dir: Path,
    audit_path: Path,
    clean_logs: bool,
) -> None:
    if not backup_source.exists():
        raise FileNotFoundError(f"No se encontro el respaldo original en: {backup_source}")
    shutil.copy2(backup_source, master_path)
    print(
        f"[RESET] Maestro restaurado desde {backup_source.name} -> {master_path} "
        f"({len(_read_clean_csv(master_path))} filas)"
    )

    if clean_logs:
        if audit_path.exists():
            audit_path.unlink()
            print(f"[RESET] Eliminado {audit_path}")
        if history_dir.exists():
            removed = 0
            for item in history_dir.iterdir():
                if item.is_file():
                    item.unlink()
                    removed += 1
            print(f"[RESET] Limpiados {removed} archivo(s) en {history_dir}")


def simulate_crm_closures(
    master_path: Path,
    count: int,
    seed: int = 42,
) -> dict[str, int]:
    """Simula que el CRM actualizo N leads abiertos a estados finales (venta / no_interesado / no_contesta)."""
    master_df = _read_clean_csv(master_path)
    open_mask = master_df["resultado"].astype(str).str.strip().isin(["sin_contactar", "en_seguimiento"])
    open_indices = master_df.index[open_mask].tolist()

    if not open_indices:
        print("[CRM CIERRES] No hay leads abiertos (sin_contactar / en_seguimiento) para cerrar.")
        return {}

    n_close = min(count, len(open_indices))
    rng = np.random.default_rng(seed)
    # Prioriza cerrar leads abiertos recientes (como en un dia real) con algo de variedad
    pool = open_indices[-min(len(open_indices), max(n_close * 4, 40)) :]
    chosen_idx = rng.choice(pool, size=n_close, replace=False)

    # Distribucion realista basada en tasas historicas de Clivi (~15% venta, ~35% no_interesado, ~50% no_contesta)
    outcomes = rng.choice(
        ["venta", "no_interesado", "no_contesta"],
        size=n_close,
        p=[0.15, 0.35, 0.50],
    )
    if n_close >= 3 and "venta" not in outcomes:
        outcomes[0] = "venta"

    # Fecha de cierre consistente con el dia mas reciente del maestro
    parsed_dates = pd.to_datetime(master_df["fecha_registro"], format="mixed", dayfirst=True, errors="coerce")
    base_day = (parsed_dates.max().normalize() if parsed_dates.notna().any() else pd.Timestamp.now().normalize())
    counts: dict[str, int] = {"venta": 0, "no_interesado": 0, "no_contesta": 0}
    closed_ids: list[str] = []

    for i, (idx, outcome) in enumerate(zip(chosen_idx, outcomes)):
        master_df.at[idx, "resultado"] = str(outcome)
        counts[str(outcome)] += 1
        closed_ids.append(str(master_df.at[idx, "lead_id"]))

        cur_adv = master_df.at[idx, "asesor"]
        if pd.isna(cur_adv) or str(cur_adv).strip() == "":
            master_df.at[idx, "asesor"] = ADVISORS[i % len(ADVISORS)]

        cur_ts = master_df.at[idx, "primer_contacto"]
        if pd.isna(cur_ts) or str(cur_ts).strip() == "":
            contact_dt = base_day + pd.Timedelta(hours=9, minutes=int(rng.integers(0, 540)))
            master_df.at[idx, "primer_contacto"] = contact_dt.strftime("%Y-%m-%d %H:%M")

        if outcome == "venta":
            plan_val = pd.to_numeric(master_df.at[idx, "plan_de_interes"], errors="coerce")
            master_df.at[idx, "monto_venta"] = float(plan_val) if pd.notna(plan_val) else 1599.0

    master_df.to_csv(master_path, index=False)
    preview = ", ".join(closed_ids[:6]) + ("..." if len(closed_ids) > 6 else "")
    print(
        f"[CRM CIERRES] Cerrados {n_close} leads en {master_path.name} "
        f"(venta={counts['venta']}, no_interesado={counts['no_interesado']}, no_contesta={counts['no_contesta']}) "
        f"| IDs: {preview}"
    )
    return counts


def inject_csvs(master_path: Path, csv_paths: list[Path]) -> tuple[int, int]:
    """Fusiona uno o mas CSVs en el archivo maestro deduplicando por lead_id (keep='last')."""
    master_df = _read_clean_csv(master_path)
    before_ids = set(master_df["lead_id"].dropna().astype(str))
    target_cols = [c for c in REQUIRED_COLUMNS if c in master_df.columns] + [
        c for c in master_df.columns if c not in REQUIRED_COLUMNS
    ]
    master_df = master_df[target_cols]
    frames = [master_df]

    for csv_path in csv_paths:
        if not csv_path.exists():
            raise FileNotFoundError(f"No se encontro el CSV a inyectar: {csv_path}")
        extra_df = _read_clean_csv(csv_path)
        missing = [c for c in REQUIRED_COLUMNS if c not in extra_df.columns]
        if missing:
            raise ValueError(f"A {csv_path.name} le faltan columnas requeridas: {', '.join(missing)}")
        frames.append(extra_df.reindex(columns=target_cols))
        print(f"[INYECTAR] Leido {csv_path} ({len(extra_df)} filas)")

    merged = (
        pd.concat(frames, ignore_index=True)
        .drop_duplicates(subset=["lead_id"], keep="last")
        .reset_index(drop=True)
    )
    after_ids = set(merged["lead_id"].dropna().astype(str))
    added_count = len(after_ids - before_ids)
    updated_count = sum(len(f) for f in frames[1:]) - added_count

    merged.to_csv(master_path, index=False)
    print(
        f"[INYECTAR] Maestro actualizado: {len(merged)} filas totales "
        f"(+{added_count} nuevos, ~{max(updated_count, 0)} actualizados por lead_id)."
    )
    return added_count, max(updated_count, 0)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Simula el corte diario del CRM actualizando el archivo maestro de leads (sin leer del dashboard)."
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Restaura data/raw/leads_ficticios.csv desde la copia original de la raiz.",
    )
    parser.add_argument(
        "--limpiar-logs",
        action="store_true",
        help="Usado con --reset: elimina tambien audit_log.csv y data/outputs/historico/*.",
    )
    parser.add_argument(
        "--simular-cierres",
        type=int,
        default=0,
        metavar="N",
        help="Simula que el CRM cerro N leads abiertos del dia (venta / no_interesado / no_contesta) para drenar la cola.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Semilla aleatoria para --simular-cierres (default: 42).",
    )
    parser.add_argument(
        "--inyectar",
        "-i",
        nargs="+",
        type=Path,
        default=[],
        help="Uno o mas CSVs de nuevos leads o actualizaciones de estatus para fusionar al maestro.",
    )
    parser.add_argument(
        "--sin-recalcular",
        action="store_true",
        help="Solo actualiza el CSV maestro sin ejecutar ETL ni regenerar la cola.",
    )
    args = parser.parse_args()

    if not (args.reset or args.simular_cierres > 0 or args.inyectar):
        parser.print_help()
        return 1

    cfg = load_settings()
    master_path = cfg.resolve_path(cfg.paths.raw_leads)
    queue_path = cfg.resolve_path(cfg.paths.morning_queue)
    history_dir = cfg.resolve_path(cfg.paths.history_dir)
    audit_path = cfg.resolve_path(cfg.paths.audit_log)
    backup_source = cfg.root_dir / "leads_ficticios.csv"

    before_queue = _queue_count(queue_path)

    if args.reset:
        reset_master(master_path, backup_source, history_dir, audit_path, clean_logs=args.limpiar_logs)

    if args.simular_cierres > 0:
        simulate_crm_closures(master_path, count=args.simular_cierres, seed=args.seed)

    if args.inyectar:
        inject_csvs(master_path, args.inyectar)

    if not args.sin_recalcular:
        etl_res = run_etl(cfg)
        score_res = start_new_day(cfg)
        delta = score_res.queue_size - before_queue
        sign = "+" if delta >= 0 else ""
        q_df = pd.read_csv(score_res.queue_path)
        ref_str = str(q_df["fecha_cola_8am"].iloc[0]) if not q_df.empty and "fecha_cola_8am" in q_df.columns else "N/A"
        tiers = q_df["prioridad_tier"].value_counts().to_dict() if not q_df.empty and "prioridad_tier" in q_df.columns else {}
        print(
            f"[COLA] ETL OK ({etl_res.total_rows} filas limpias, {etl_res.anomaly_rows} anomalias) | "
            f"Cola 8:00 AM ({ref_str}): {score_res.queue_size} leads accionables "
            f"({sign}{delta} vs anterior) | Prioridades: {tiers}"
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
