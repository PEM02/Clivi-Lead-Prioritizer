"""End-to-end and unit tests for the Clivi Lead Prioritizer pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from clivi_prioritizer.config import load_settings
from clivi_prioritizer.etl.cleaner import clean_leads_dataframe, parse_mixed_datetime, run_etl
from clivi_prioritizer.model.features import ALL_MODEL_FEATURES, build_feature_frame
from clivi_prioritizer.model.scorer import (
    close_day,
    reassign_advisor_pending_calls,
    reassign_lead_advisor,
    run_scoring,
    score_incoming_lead,
    start_new_day,
    update_lead_call_status,
)
from clivi_prioritizer.model.trainer import (
    evaluate_promotion_gate,
    promote_candidate,
    train_pipeline,
)
from clivi_prioritizer.monitoring.drift_detector import calculate_psi, run_drift_detection


def test_parse_mixed_datetime_handles_iso_and_dmy() -> None:
    s = pd.Series(["2026-09-28 03:59", "28/09/2026 08:28", None])
    parsed = parse_mixed_datetime(s)
    assert parsed.iloc[0] == pd.Timestamp("2026-09-28 03:59")
    assert parsed.iloc[1] == pd.Timestamp("2026-09-28 08:28")
    assert pd.isna(parsed.iloc[2])


def test_clean_leads_flags_expected_anomalies() -> None:
    settings = load_settings()
    sample = pd.DataFrame(
        [
            {
                "lead_id": "L1",
                "fecha_registro": "2026-10-01 08:00",
                "canal": "Meta",
                "anuncio": "Imagen plan mensual",
                "estado": "CDMX",
                "edad": 0,
                "objetivo": "control de peso",
                "plan_de_interes": 1599,
                "telefono": "55-11112222",
                "asesor": "Asesor A",
                "primer_contacto": "2026-10-01 08:20",
                "resultado": "venta",
                "monto_venta": 0.0,
            },
            {
                "lead_id": "L2",
                "fecha_registro": "02/10/2026 09:00",
                "canal": "Referido",
                "anuncio": None,
                "estado": "CDMX",
                "edad": 35,
                "objetivo": "diabetes tipo 2",
                "plan_de_interes": 2499,
                "telefono": "55-11112222",
                "asesor": None,
                "primer_contacto": None,
                "resultado": "sin_contactar",
                "monto_venta": None,
            },
        ]
    )
    clean_df, anom_df, summary = clean_leads_dataframe(sample, None, settings)
    assert len(clean_df) == 2
    assert summary["invalid_age_rows"] == 1
    assert summary["zero_revenue_sales"] == 1
    assert summary["duplicate_phone_rows"] == 1
    assert summary["dmy_date_rows_standardized"] == 1
    assert len(anom_df) == 2
    assert pd.isna(clean_df.loc[clean_df["lead_id"] == "L1", "edad_limpia"].iloc[0])
    assert clean_df.loc[clean_df["lead_id"] == "L1", "monto_venta_limpio"].iloc[0] == 1599.0
    assert clean_df.loc[clean_df["lead_id"] == "L2", "num_registros_previos"].iloc[0] == 1


def test_features_have_no_target_or_post_contact_leakage() -> None:
    forbidden = {"asesor", "primer_contacto", "resultado", "monto_venta", "es_venta", "target"}
    assert forbidden.isdisjoint(set(ALL_MODEL_FEATURES))

    sample = pd.DataFrame(
        [
            {
                "fecha_registro_dt": pd.Timestamp("2026-10-10 21:30"),
                "canal": "Google",
                "anuncio_limpio": "Busqueda marca",
                "estado": "CDMX",
                "objetivo": "control de peso",
                "edad_limpia": 40.0,
                "anom_edad": False,
                "plan_de_interes": 1299.0,
                "num_registros_previos": 0,
                "gasto_canal_dia": 900.0,
                "gasto_canal_7d": 850.0,
            }
        ]
    )
    feats = build_feature_frame(sample, reference_time=pd.Timestamp("2026-10-11 08:00"))
    assert list(feats.columns) == ALL_MODEL_FEATURES
    assert feats["es_fuera_horario"].iloc[0] == 1
    assert feats["log_horas_espera"].iloc[0] == pytest.approx(float(np.log1p(10.5)))
    assert int(feats["espera_le_30m"].iloc[0]) == 0
    assert int(feats["espera_gt_8h"].iloc[0]) == 1


def test_psi_is_zero_for_identical_distributions() -> None:
    p = np.array([0.2, 0.3, 0.5])
    assert calculate_psi(p, p) == pytest.approx(0.0, abs=1e-7)
    shifted = np.array([0.7, 0.2, 0.1])
    assert calculate_psi(p, shifted) > 0.25


def test_end_to_end_pipeline_in_isolated_temp_workspace(tmp_path: Path) -> None:
    """Run ETL -> Train -> HITL Promote -> Score -> Drift in an isolated temp workspace."""
    prod_settings = load_settings()
    raw_leads = prod_settings.resolve_path(prod_settings.paths.raw_leads)
    raw_spend = prod_settings.resolve_path(prod_settings.paths.raw_spend)
    if not raw_leads.exists():
        pytest.skip("Raw leads CSV not available")

    # Configure isolated workspace pointing to real raw CSVs
    cfg = prod_settings.model_copy(deep=True)
    cfg.root_dir = tmp_path
    cfg.paths.raw_leads = str(raw_leads)
    cfg.paths.raw_spend = str(raw_spend)

    # 1. ETL
    raw_df = pd.read_csv(raw_leads).dropna(how="all")
    etl_res = run_etl(cfg)
    assert etl_res.clean_path.exists()
    assert etl_res.anomalies_path.exists()
    assert etl_res.total_rows == len(raw_df)
    assert etl_res.total_rows >= 1811
    assert etl_res.unique_phones == raw_df["telefono"].dropna().astype(str).str.replace(r"\D+", "", regex=True).nunique()
    assert etl_res.summary["invalid_age_rows"] >= 14
    assert etl_res.summary["zero_revenue_sales"] >= 5

    # 2. Train + HITL candidate promotion
    train_res = train_pipeline(cfg, model_choice="auto", auto_promote=False)
    assert train_res.candidate_path.exists()
    assert train_res.bundle_path.exists()  # Initial bootstrap promotes automatically
    assert train_res.reference_profile_path.exists()

    gate = evaluate_promotion_gate(cfg)
    assert gate["passes_gate"] is True
    prom = promote_candidate(cfg)
    assert prom["promoted"] is True

    bundle = joblib.load(train_res.bundle_path)
    assert "explainer" in bundle
    assert "calibrated_model" in bundle
    assert 0.5 <= bundle["oot_metrics"]["roc_auc"] <= 1.0

    # 3. Morning 8:00 AM Scoring
    score_res = run_scoring(cfg)
    assert score_res.queue_path.exists()
    assert score_res.simulation_path.exists()
    queue_df = pd.read_csv(score_res.queue_path)
    assert len(queue_df) > 0
    assert queue_df["telefono"].is_unique  # Deduplicated to avoid double-calling
    assert queue_df["prob_conversion"].between(0.0, 1.0).all()
    assert queue_df["priority_score"].is_monotonic_decreasing
    assert queue_df["razones_shap"].notna().all()

    with score_res.simulation_path.open("r", encoding="utf-8") as fh:
        sim = json.load(fh)
    assert "primary_capacity_comparison" in sim
    assert sim["primary_capacity_comparison"]["ai_ingreso_esperado_mxn"] >= sim["primary_capacity_comparison"]["fifo_ingreso_esperado_mxn"]

    # 4. Real-time single incoming lead scoring & queue upsert
    live_res = score_incoming_lead(
        {
            "lead_id": "LIVE-TEST-1",
            "canal": "Google",
            "anuncio": "Busqueda marca",
            "objetivo": "control de peso",
            "estado": "CDMX",
            "edad": 41,
            "plan_de_interes": 2499.0,
            "telefono": "55-99998888",
            "horas_espera": 0.0,
        },
        cfg,
        append_to_queue=True,
    )
    assert live_res["lead_id"] == "LIVE-TEST-1"
    assert live_res["ranking"] <= 10  # Fresh Google $2,499 lead should jump near top of queue
    updated_queue = pd.read_csv(score_res.queue_path)
    assert len(updated_queue) == len(queue_df) + 1
    assert updated_queue["telefono"].is_unique
    assert updated_queue["priority_score"].is_monotonic_decreasing

    # 4b. 1-click call status update with advisor attribution (contesto / no_contesto)
    done_row = update_lead_call_status("LIVE-TEST-1", "contesto", "Asesor B", cfg)
    assert done_row["estado_cola"] == "contesto"
    assert done_row["atendido_por"] == "Asesor B"
    after_done = pd.read_csv(score_res.queue_path)
    assert after_done.iloc[0]["lead_id"] != "LIVE-TEST-1"  # Moved out of #1 pending spot
    # No advisor should ever exceed calls_per_advisor_per_day in en_capacidad_hoy
    per_adv_in_cap = (
        after_done[after_done["en_capacidad_hoy"] == True]  # noqa: E712
        .groupby("asesor_sugerido")["lead_id"]
        .count()
    )
    assert (per_adv_in_cap <= cfg.scoring.calls_per_advisor_per_day).all()
    assert per_adv_in_cap.get("Asesor B", 0) <= cfg.scoring.calls_per_advisor_per_day - 1

    undo_row = update_lead_call_status("LIVE-TEST-1", "pendiente", "Asesor B", cfg)
    assert undo_row["estado_cola"] == "pendiente"

    # 4c. Mid-day re-scoring with preserve_today_state=True keeps call progress intact
    first_lead = str(queue_df.iloc[0]["lead_id"])
    second_lead = str(queue_df.iloc[1]["lead_id"])
    update_lead_call_status(first_lead, "contesto", "Asesor A", cfg)
    update_lead_call_status(second_lead, "no_contesto", "Asesor A", cfg)

    run_scoring(cfg, preserve_today_state=True)
    preserved_q = pd.read_csv(score_res.queue_path)
    assert preserved_q.loc[preserved_q["lead_id"] == first_lead, "estado_cola"].iloc[0] == "contesto"
    assert preserved_q.loc[preserved_q["lead_id"] == second_lead, "estado_cola"].iloc[0] == "no_contesto"

    # 4c-bis. Coordinator reassignment (single lead & bulk advisor transfer) persists across mid-day re-scoring
    third_lead = str(queue_df.iloc[2]["lead_id"])
    orig_third_adv = str(queue_df.iloc[2]["asesor_sugerido"])
    alt_adv = "Asesor E" if orig_third_adv != "Asesor E" else "Asesor D"
    r_single = reassign_lead_advisor(third_lead, alt_adv, cfg)
    assert r_single["new_advisor"] == alt_adv
    run_scoring(cfg, preserve_today_state=True)
    after_sync_q = pd.read_csv(score_res.queue_path)
    assert after_sync_q.loc[after_sync_q["lead_id"] == third_lead, "asesor_sugerido"].iloc[0] == alt_adv

    r_bulk = reassign_advisor_pending_calls(alt_adv, None, cfg, only_today_capacity=True)
    assert r_bulk["moved_count"] > 0
    assert sum(r_bulk["distribution"].values()) == r_bulk["moved_count"]

    # 4d. Daily close archives real call counts (no estimated revenue); start_new_day resets cleanly
    rep = close_day(cfg, fecha_corte="2026-11-09", actor="TestCoord")
    assert rep["contestaron_hoy"] == 1
    assert rep["no_contestaron_hoy"] == 1
    assert Path(rep["snapshot_path"]).exists()

    next_day = start_new_day(cfg)
    next_q = pd.read_csv(next_day.queue_path)
    assert (next_q["estado_cola"] == "pendiente").all()

    # 5. Data Drift Monitoring
    drift_res = run_drift_detection(cfg)
    assert drift_res.report_path.exists()
    assert drift_res.overall_status in {"OK", "WARNING", "CRITICAL"}
    assert "numeric_features" in drift_res.report
    assert "categorical_features" in drift_res.report


def test_clean_leads_handles_human_excel_edits() -> None:
    """ETL must survive blank Excel rows, Unnamed cols, currency strings, typos, and broken rows."""
    settings = load_settings()
    messy = pd.DataFrame(
        {
            "lead_id": ["L9001", None, "L9003", None],
            "fecha_registro": ["10/11/2026 07:15", "2026-11-10", "fecha_rota", None],
            "canal": ["meta", "Orgánico", "Google", None],
            "anuncio": ["Imagen plan mensual", None, "Busqueda marca", None],
            "estado": ["CDMX", "Jalisco", "CDMX", None],
            "edad": [39, 45, 30, None],
            "objetivo": ["Control de Peso", "Diabetes", "control de peso", None],
            "plan_de_interes": ["$2,499 MXN", "1,599", "1299", None],
            "telefono": ["5.5989E+09", "33-11223344", "55-00001111", None],
            "asesor": [None, None, None, None],
            "primer_contacto": [None, None, None, None],
            "resultado": ["Sin Contactar", "En Seguimiento", "estatus_invalido", None],
            "monto_venta": [None, None, None, None],
            "Unnamed: 13": [None, None, None, None],
        }
    )

    clean_df, anomalies_df, _ = clean_leads_dataframe(messy, None, settings)
    assert "Unnamed: 13" not in clean_df.columns
    assert len(clean_df) == 2
    assert set(clean_df["canal"]) == {"Meta", "Organico"}
    assert set(clean_df["resultado"]) == {"sin_contactar", "en_seguimiento"}
    assert set(clean_df["objetivo"]) == {"control de peso", "diabetes tipo 2"}
    assert float(clean_df.loc[clean_df["lead_id"] == "L9001", "plan_de_interes"].iloc[0]) == 2499.0
    assert clean_df.loc[clean_df["lead_id"] == "L9001", "telefono_norm"].iloc[0] == "5598900000"
    assert clean_df["lead_id"].str.startswith("AUTO_").any()
    # Broken row isolated in anomalies without crashing clean_df
    assert "L9003" in set(anomalies_df["lead_id"])
    assert "L9003" not in set(clean_df["lead_id"])
