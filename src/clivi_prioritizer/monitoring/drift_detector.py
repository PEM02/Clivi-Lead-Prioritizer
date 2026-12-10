"""Independent Data Drift detector (PSI, KS-test, and prediction score drift)."""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from clivi_prioritizer.config import Settings, load_settings
from clivi_prioritizer.model.features import build_feature_frame


@dataclass(frozen=True)
class DriftResult:
    report_path: Path
    overall_status: str
    report: dict[str, Any]


def calculate_psi(expected_props: np.ndarray, actual_props: np.ndarray, eps: float = 1e-6) -> float:
    """Compute Population Stability Index (PSI) with epsilon smoothing."""
    exp = np.clip(np.asarray(expected_props, dtype=float), eps, None)
    act = np.clip(np.asarray(actual_props, dtype=float), eps, None)
    exp = exp / exp.sum()
    act = act / act.sum()
    return float(np.sum((act - exp) * np.log(act / exp)))


def _status_from_psi(psi: float, warning: float, critical: float) -> str:
    if psi >= critical:
        return "CRITICAL"
    if psi >= warning:
        return "WARNING"
    return "OK"


def run_drift_detection(
    settings: Settings | None = None,
    *,
    recent_window_days: int | None = None,
) -> DriftResult:
    """Compare recent incoming data against training reference_profile.json and write drift_report.json."""
    cfg = settings or load_settings()
    clean_path = cfg.resolve_path(cfg.paths.clean_leads)
    ref_path = cfg.resolve_path(cfg.paths.reference_profile)
    model_path = cfg.resolve_path(cfg.paths.model_bundle)
    report_path = cfg.resolve_path(cfg.paths.drift_report)

    if not clean_path.exists():
        raise FileNotFoundError(f"Cleaned leads parquet not found at {clean_path}.")
    if not ref_path.exists():
        raise FileNotFoundError(f"Reference profile not found at {ref_path}. Run training first.")

    df = pd.read_parquet(clean_path)
    df["fecha_registro_dt"] = pd.to_datetime(df["fecha_registro_dt"])
    with ref_path.open("r", encoding="utf-8") as fh:
        ref = json.load(fh)

    window_days = recent_window_days or cfg.monitoring.recent_window_days
    max_dt = df["fecha_registro_dt"].max()
    window_start = max_dt - pd.Timedelta(days=window_days)
    recent_df = df[df["fecha_registro_dt"] > window_start].copy()
    if recent_df.empty:
        recent_df = df.tail(min(200, len(df))).copy()

    # Build apples-to-apples features: keep actual wait hours for contacted leads,
    # and use elapsed wait until next 8:00 AM cutoff only for uncontacted leads.
    ref_time = max_dt.normalize() + pd.Timedelta(days=1, hours=cfg.project.queue_cutoff_hour)
    elapsed_wait = (ref_time - recent_df["fecha_registro_dt"]).dt.total_seconds() / 3600.0
    actual_wait = pd.to_numeric(recent_df["horas_primer_contacto"], errors="coerce")
    comparable_wait = actual_wait.fillna(elapsed_wait)
    recent_features = build_feature_frame(recent_df, wait_hours_override=comparable_wait)

    psi_warn = cfg.monitoring.psi_warning
    psi_crit = cfg.monitoring.psi_critical
    ks_alpha = cfg.monitoring.ks_pvalue_threshold

    distributions = ref.get("distributions", {})
    numeric_results: dict[str, Any] = {}
    categorical_results: dict[str, Any] = {}

    for col, prof in distributions.get("numeric", {}).items():
        if col not in recent_features.columns:
            continue
        actual_vals = pd.to_numeric(recent_features[col], errors="coerce").dropna().to_numpy(dtype=float)
        if len(actual_vals) == 0:
            continue

        edges = [float("-inf") if e == float("-inf") else float("inf") if e == float("inf") else float(e) for e in prof["bin_edges"]]
        counts, _ = np.histogram(actual_vals, bins=edges)
        actual_props = counts / max(1, counts.sum())
        psi = calculate_psi(np.array(prof["expected_proportions"]), actual_props)

        ref_sample = np.asarray(prof.get("sample_values", []), dtype=float)
        if len(ref_sample) >= 10 and len(actual_vals) >= 10:
            ks_stat, ks_p = ks_2samp(ref_sample, actual_vals)
            ks_stat_val = round(float(ks_stat), 4)
            ks_p_val = round(float(ks_p), 5)
            ks_flag = bool(ks_p < ks_alpha)
        else:
            ks_stat_val, ks_p_val, ks_flag = None, None, False

        status = _status_from_psi(psi, psi_warn, psi_crit)
        if status == "OK" and ks_flag and psi >= psi_warn * 0.6:
            status = "WARNING"

        numeric_results[col] = {
            "psi": round(psi, 4),
            "ks_statistic": ks_stat_val,
            "ks_pvalue": ks_p_val,
            "ks_significant": ks_flag,
            "ref_mean": prof.get("mean"),
            "recent_mean": round(float(np.mean(actual_vals)), 4),
            "status": status,
        }

    for col, exp_map in distributions.get("categorical", {}).items():
        if col not in recent_features.columns:
            continue
        act_vc = recent_features[col].fillna("desconocido").astype(str).value_counts(normalize=True).to_dict()
        all_cats = sorted(set(exp_map.keys()) | set(act_vc.keys()))
        exp_props = np.array([float(exp_map.get(c, 0.0)) for c in all_cats])
        act_props = np.array([float(act_vc.get(c, 0.0)) for c in all_cats])
        psi = calculate_psi(exp_props, act_props)
        unseen = sorted(set(act_vc.keys()) - set(exp_map.keys()))

        status = _status_from_psi(psi, psi_warn, psi_crit)
        categorical_results[col] = {
            "psi": round(psi, 4),
            "unseen_categories": unseen,
            "reference_top": max(exp_map.items(), key=lambda kv: kv[1])[0] if exp_map else None,
            "recent_top": max(act_vc.items(), key=lambda kv: kv[1])[0] if act_vc else None,
            "status": status,
        }

    # Prediction score drift (when production model bundle exists)
    score_drift: dict[str, Any] = {}
    if model_path.exists() and "prediction_score" in distributions:
        bundle = joblib.load(model_path)
        X_rec_t = bundle["preprocessor"].transform(recent_features)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rec_scores = bundle["calibrated_model"].predict_proba(X_rec_t)[:, 1]
        s_prof = distributions["prediction_score"]
        s_edges = [
            float("-inf") if e == float("-inf") else float("inf") if e == float("inf") else float(e)
            for e in s_prof["bin_edges"]
        ]
        s_counts, _ = np.histogram(rec_scores, bins=s_edges)
        s_psi = calculate_psi(
            np.array(s_prof["expected_proportions"]),
            s_counts / max(1, s_counts.sum()),
        )
        score_drift = {
            "psi": round(s_psi, 4),
            "ref_mean_score": s_prof.get("mean"),
            "recent_mean_score": round(float(np.mean(rec_scores)), 5),
            "status": _status_from_psi(s_psi, psi_warn, psi_crit),
        }

    all_statuses = (
        [v["status"] for v in numeric_results.values()]
        + [v["status"] for v in categorical_results.values()]
        + ([score_drift["status"]] if score_drift else [])
    )
    if "CRITICAL" in all_statuses:
        overall = "CRITICAL"
    elif "WARNING" in all_statuses:
        overall = "WARNING"
    else:
        overall = "OK"

    flagged_features = [
        name
        for name, val in {**numeric_results, **categorical_results}.items()
        if val["status"] != "OK"
    ]

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "recent_window_days": int(window_days),
        "recent_window_start": str(window_start),
        "recent_window_end": str(max_dt),
        "recent_rows": int(len(recent_df)),
        "thresholds": {
            "psi_warning": psi_warn,
            "psi_critical": psi_crit,
            "ks_pvalue_threshold": ks_alpha,
        },
        "overall_status": overall,
        "flagged_features": flagged_features,
        "numeric_features": numeric_results,
        "categorical_features": categorical_results,
        "prediction_score_drift": score_drift,
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)

    return DriftResult(report_path=report_path, overall_status=overall, report=report)
