"""Out-of-time model training, Platt calibration, SHAP packaging, and HITL promotion."""

from __future__ import annotations

import json
import shutil
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from clivi_prioritizer.config import Settings, load_settings
from clivi_prioritizer.model.features import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    build_feature_frame,
    build_preprocessor,
)


@dataclass(frozen=True)
class TrainResult:
    winner_name: str
    bundle_path: Path
    candidate_path: Path
    reference_profile_path: Path
    promoted: bool
    metrics: dict[str, Any]


def prepare_training_dataset(
    clean_df: pd.DataFrame,
    settings: Settings,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Filter out uncontacted and right-censored open leads before supervised training."""
    df = clean_df.copy()
    df["fecha_registro_dt"] = pd.to_datetime(df["fecha_registro_dt"])
    max_dt = df["fecha_registro_dt"].max()
    censored_cutoff = max_dt - pd.Timedelta(days=settings.training.recent_open_censored_days)

    is_uncontacted = df["resultado"] == "sin_contactar"
    is_recent_open = (df["resultado"] == "en_seguimiento") & (df["fecha_registro_dt"] > censored_cutoff)

    trainable = df[~is_uncontacted & ~is_recent_open].copy()
    trainable["target"] = (trainable["resultado"] == "venta").astype(int)
    trainable = trainable.sort_values(["fecha_registro_dt", "lead_id"]).reset_index(drop=True)

    stats = {
        "total_clean_rows": int(len(df)),
        "excluded_sin_contactar": int(is_uncontacted.sum()),
        "excluded_recent_en_seguimiento": int(is_recent_open.sum()),
        "trainable_rows": int(len(trainable)),
        "trainable_positives": int(trainable["target"].sum()),
    }
    return trainable, stats


def split_out_of_time(
    trainable_df: pd.DataFrame,
    test_size_days: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    """Chronological out-of-time split preventing temporal leakage."""
    max_dt = trainable_df["fecha_registro_dt"].max()
    split_dt = max_dt - pd.Timedelta(days=test_size_days)

    train_df = trainable_df[trainable_df["fecha_registro_dt"] <= split_dt].copy()
    test_df = trainable_df[trainable_df["fecha_registro_dt"] > split_dt].copy()

    # Fallback to 80/20 chronological split if test window has too few positives
    if len(test_df) < 50 or test_df["target"].sum() < 5 or train_df["target"].sum() < 15:
        idx = int(len(trainable_df) * 0.8)
        train_df = trainable_df.iloc[:idx].copy()
        test_df = trainable_df.iloc[idx:].copy()
        split_dt = train_df["fecha_registro_dt"].max()

    return train_df, test_df, split_dt


def _expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1] if i < n_bins - 1 else y_prob <= bins[i + 1])
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(y_true[mask])) - float(np.mean(y_prob[mask])))
    return round(float(ece), 5)


def evaluate_predictions(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    """Compute discrimination, calibration, and top-bucket capture metrics."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)

    base_rate = float(np.mean(y_true)) if len(y_true) else 0.0
    roc_auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.5
    pr_auc = float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else base_rate
    brier = float(brier_score_loss(y_true, y_prob))
    ece = _expected_calibration_error(y_true, y_prob)

    order = np.argsort(-y_prob)
    y_sorted = y_true[order]
    n_total = len(y_sorted)
    top_20_n = max(1, int(round(n_total * 0.20)))
    top_30_n = max(1, int(round(n_total * 0.30)))
    total_pos = max(1, int(np.sum(y_true)))

    top_20_capture = float(np.sum(y_sorted[:top_20_n]) / total_pos)
    top_30_capture = float(np.sum(y_sorted[:top_30_n]) / total_pos)
    top_20_lift = float((np.mean(y_sorted[:top_20_n]) / base_rate) if base_rate > 0 else 1.0)

    return {
        "n_samples": int(n_total),
        "n_positives": int(np.sum(y_true)),
        "base_rate": round(base_rate, 5),
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "brier_score": round(brier, 5),
        "ece": round(ece, 5),
        "top_20pct_capture": round(top_20_capture, 4),
        "top_30pct_capture": round(top_30_capture, 4),
        "top_20pct_lift": round(top_20_lift, 3),
    }


def _build_reference_distributions(
    feature_df: pd.DataFrame,
    scores: np.ndarray,
) -> dict[str, Any]:
    """Compute baseline numeric histograms and categorical frequencies for PSI/KS drift checks."""
    numeric_profiles: dict[str, Any] = {}
    for col in NUMERIC_FEATURES:
        vals = pd.to_numeric(feature_df[col], errors="coerce").dropna().to_numpy(dtype=float)
        if len(vals) == 0:
            continue
        quantiles = np.unique(np.quantile(vals, np.linspace(0, 1, 11)))
        if len(quantiles) < 2:
            quantiles = np.array([vals.min() - 1e-6, vals.max() + 1e-6])
        edges = quantiles.tolist()
        edges[0] = float("-inf")
        edges[-1] = float("inf")
        counts, _ = np.histogram(vals, bins=edges)
        props = (counts / max(1, counts.sum())).tolist()
        numeric_profiles[col] = {
            "bin_edges": edges,
            "expected_proportions": [round(float(p), 6) for p in props],
            "mean": round(float(np.mean(vals)), 4),
            "std": round(float(np.std(vals)), 4),
            "median": round(float(np.median(vals)), 4),
            "sample_values": [round(float(v), 4) for v in vals[:500]],
        }

    categorical_profiles: dict[str, dict[str, float]] = {}
    for col in CATEGORICAL_FEATURES:
        vc = feature_df[col].fillna("desconocido").astype(str).value_counts(normalize=True)
        categorical_profiles[col] = {str(k): round(float(v), 6) for k, v in vc.items()}

    score_quantiles = np.unique(np.quantile(scores, np.linspace(0, 1, 11)))
    if len(score_quantiles) < 2:
        score_quantiles = np.array([0.0, 1.0])
    score_edges = score_quantiles.tolist()
    score_edges[0] = float("-inf")
    score_edges[-1] = float("inf")
    s_counts, _ = np.histogram(scores, bins=score_edges)
    score_profile = {
        "bin_edges": score_edges,
        "expected_proportions": [round(float(p), 6) for p in (s_counts / max(1, s_counts.sum()))],
        "mean": round(float(np.mean(scores)), 5),
        "std": round(float(np.std(scores)), 5),
    }

    return {
        "numeric": numeric_profiles,
        "categorical": categorical_profiles,
        "prediction_score": score_profile,
    }


def _fit_calibrated_candidate(
    model_name: str,
    X_train_t: np.ndarray,
    y_train: np.ndarray,
    settings: Settings,
) -> tuple[CalibratedClassifierCV, Any]:
    """Fit both a calibrated classifier (for probabilities) and a base estimator (for SHAP)."""
    cv_splits = min(settings.training.calibration_cv, max(2, int(np.sum(y_train))))
    cv = StratifiedKFold(
        n_splits=cv_splits,
        shuffle=True,
        random_state=settings.training.random_state,
    )

    if model_name == "lightgbm":
        params = dict(settings.training.lgbm_params)
        params.setdefault("random_state", settings.training.random_state)
        params.setdefault("verbose", -1)
        base_for_cal = LGBMClassifier(**params)
        shap_base = LGBMClassifier(**params)
    elif model_name == "logistic_regression":
        base_for_cal = LogisticRegression(
            C=0.5,
            max_iter=1000,
            random_state=settings.training.random_state,
        )
        shap_base = LogisticRegression(
            C=0.5,
            max_iter=1000,
            random_state=settings.training.random_state,
        )
    else:
        raise ValueError(f"Unsupported model_name: {model_name}")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        calibrated = CalibratedClassifierCV(
            estimator=base_for_cal,
            method=settings.training.calibration_method,
            cv=cv,
        )
        calibrated.fit(X_train_t, y_train)
        shap_base.fit(X_train_t, y_train)

    return calibrated, shap_base


def _build_shap_explainer(model_name: str, shap_base: Any, X_background: np.ndarray) -> Any:
    if model_name == "lightgbm":
        return shap.TreeExplainer(shap_base)
    return shap.LinearExplainer(shap_base, X_background)


def train_pipeline(
    settings: Settings | None = None,
    *,
    model_choice: str = "auto",
    auto_promote: bool = False,
) -> TrainResult:
    """Train calibrated candidate models on OOT split, package SHAP explainer, and save candidate bundle."""
    cfg = settings or load_settings()
    clean_path = cfg.resolve_path(cfg.paths.clean_leads)
    if not clean_path.exists():
        raise FileNotFoundError(
            f"Cleaned leads parquet not found at {clean_path}. Run ETL first."
        )

    clean_df = pd.read_parquet(clean_path)
    trainable_df, data_stats = prepare_training_dataset(clean_df, cfg)
    train_df, test_df, split_dt = split_out_of_time(trainable_df, cfg.training.test_size_days)

    X_train_raw = build_feature_frame(train_df)
    y_train = train_df["target"].to_numpy(dtype=int)
    X_test_raw = build_feature_frame(test_df)
    y_test = test_df["target"].to_numpy(dtype=int)

    preprocessor = build_preprocessor()
    X_train_t = preprocessor.fit_transform(X_train_raw)
    X_test_t = preprocessor.transform(X_test_raw)
    feature_names = list(preprocessor.get_feature_names_out())

    candidates_to_run = (
        ["lightgbm", "logistic_regression"]
        if model_choice == "auto"
        else [model_choice]
    )

    fitted: dict[str, dict[str, Any]] = {}
    for name in candidates_to_run:
        cal_model, shap_base = _fit_calibrated_candidate(name, X_train_t, y_train, cfg)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            test_probs = cal_model.predict_proba(X_test_t)[:, 1]
            train_probs = cal_model.predict_proba(X_train_t)[:, 1]
        fitted[name] = {
            "calibrated_model": cal_model,
            "shap_base_model": shap_base,
            "oot_metrics": evaluate_predictions(y_test, test_probs),
            "train_metrics": evaluate_predictions(y_train, train_probs),
            "test_probs": test_probs,
            "train_probs": train_probs,
        }

    # Winner selection: highest OOT PR-AUC, tie-break by lowest Brier score
    winner_name = max(
        fitted.keys(),
        key=lambda k: (fitted[k]["oot_metrics"]["pr_auc"], -fitted[k]["oot_metrics"]["brier_score"]),
    )
    winner = fitted[winner_name]

    # Refit final production/candidate model on all trainable rows while preserving honest OOT metrics
    X_all_raw = build_feature_frame(trainable_df)
    y_all = trainable_df["target"].to_numpy(dtype=int)
    final_preprocessor = build_preprocessor()
    X_all_t = final_preprocessor.fit_transform(X_all_raw)
    final_feature_names = list(final_preprocessor.get_feature_names_out())

    final_calibrated, final_shap_base = _fit_calibrated_candidate(winner_name, X_all_t, y_all, cfg)
    explainer = _build_shap_explainer(winner_name, final_shap_base, X_all_t)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        all_probs = final_calibrated.predict_proba(X_all_t)[:, 1]

    trained_at = datetime.now(timezone.utc).isoformat()
    oot_comparison = {k: v["oot_metrics"] for k, v in fitted.items()}

    bundle = {
        "model_name": winner_name,
        "trained_at_utc": trained_at,
        "preprocessor": final_preprocessor,
        "calibrated_model": final_calibrated,
        "shap_base_model": final_shap_base,
        "explainer": explainer,
        "feature_names": final_feature_names,
        "oot_metrics": winner["oot_metrics"],
        "oot_comparison": oot_comparison,
        "split_cutoff": str(split_dt),
        "data_stats": data_stats,
        "config_snapshot": cfg.model_dump(),
        "oot_holdout_eval": {
            "lead_ids": test_df["lead_id"].tolist(),
            "fecha_registro_dt": test_df["fecha_registro_dt"].astype(str).tolist(),
            "y_true": y_test.tolist(),
            "y_prob": [round(float(p), 6) for p in winner["test_probs"]],
            "plan_de_interes": test_df["plan_de_interes"].astype(float).tolist(),
        },
    }

    candidate_path = cfg.resolve_path(cfg.paths.candidate_bundle)
    model_path = cfg.resolve_path(cfg.paths.model_bundle)
    ref_path = cfg.resolve_path(cfg.paths.reference_profile)

    candidate_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, candidate_path)

    reference_profile = {
        "generated_at_utc": trained_at,
        "winner_model": winner_name,
        "split_cutoff": str(split_dt),
        "data_stats": data_stats,
        "oot_metrics_by_model": oot_comparison,
        "winner_oot_metrics": winner["oot_metrics"],
        "train_metrics": winner["train_metrics"],
        "feature_names": final_feature_names,
        "distributions": _build_reference_distributions(X_train_raw, winner["train_probs"]),
        "all_trainable_score_mean": round(float(np.mean(all_probs)), 5),
    }

    should_promote = auto_promote or (not model_path.exists())
    if should_promote:
        shutil.copy2(candidate_path, model_path)
        with ref_path.open("w", encoding="utf-8") as fh:
            json.dump(reference_profile, fh, indent=2, ensure_ascii=False)
    else:
        # Still persist candidate profile metadata alongside reference if reference doesn't exist
        if not ref_path.exists():
            with ref_path.open("w", encoding="utf-8") as fh:
                json.dump(reference_profile, fh, indent=2, ensure_ascii=False)

    return TrainResult(
        winner_name=winner_name,
        bundle_path=model_path,
        candidate_path=candidate_path,
        reference_profile_path=ref_path,
        promoted=should_promote,
        metrics={
            "winner": winner_name,
            "oot_comparison": oot_comparison,
            "data_stats": data_stats,
            "split_cutoff": str(split_dt),
        },
    )


def evaluate_promotion_gate(settings: Settings | None = None) -> dict[str, Any]:
    """Compare candidate_bundle.joblib against active model_bundle.joblib for HITL approval."""
    cfg = settings or load_settings()
    candidate_path = cfg.resolve_path(cfg.paths.candidate_bundle)
    model_path = cfg.resolve_path(cfg.paths.model_bundle)

    if not candidate_path.exists():
        raise FileNotFoundError(f"Candidate bundle not found at {candidate_path}")

    cand = joblib.load(candidate_path)
    cand_m = cand["oot_metrics"]

    if not model_path.exists():
        return {
            "has_production_model": False,
            "candidate_model": cand["model_name"],
            "candidate_metrics": cand_m,
            "production_metrics": None,
            "passes_gate": True,
            "reason": "No existe modelo en producción todavía; candidato listo para promoción inicial.",
        }

    prod = joblib.load(model_path)
    prod_m = prod["oot_metrics"]
    pr_delta = round(cand_m["pr_auc"] - prod_m["pr_auc"], 4)
    brier_delta = round(cand_m["brier_score"] - prod_m["brier_score"], 5)

    passes = (
        pr_delta >= cfg.training.promotion_rules.min_pr_auc_delta
        and brier_delta <= cfg.training.promotion_rules.max_brier_delta
    )
    reason = (
        f"Cumple compuertas OOT (ΔPR-AUC={pr_delta:+.4f}, ΔBrier={brier_delta:+.5f})."
        if passes
        else f"No supera compuertas OOT (ΔPR-AUC={pr_delta:+.4f}, ΔBrier={brier_delta:+.5f})."
    )
    return {
        "has_production_model": True,
        "candidate_model": cand["model_name"],
        "production_model": prod["model_name"],
        "candidate_metrics": cand_m,
        "production_metrics": prod_m,
        "pr_auc_delta": pr_delta,
        "brier_delta": brier_delta,
        "passes_gate": passes,
        "reason": reason,
    }


def promote_candidate(
    settings: Settings | None = None,
    *,
    force: bool = False,
) -> dict[str, Any]:
    """Promote candidate_bundle.joblib to model_bundle.joblib after Human-in-the-Loop approval."""
    cfg = settings or load_settings()
    gate = evaluate_promotion_gate(cfg)
    if not gate["passes_gate"] and not force:
        raise ValueError(f"Promotion blocked by gate: {gate['reason']}")

    candidate_path = cfg.resolve_path(cfg.paths.candidate_bundle)
    model_path = cfg.resolve_path(cfg.paths.model_bundle)
    ref_path = cfg.resolve_path(cfg.paths.reference_profile)

    cand = joblib.load(candidate_path)
    shutil.copy2(candidate_path, model_path)

    # Refresh reference profile metrics on promotion
    if ref_path.exists():
        with ref_path.open("r", encoding="utf-8") as fh:
            ref = json.load(fh)
    else:
        ref = {}

    ref["promoted_at_utc"] = datetime.now(timezone.utc).isoformat()
    ref["winner_model"] = cand["model_name"]
    ref["winner_oot_metrics"] = cand["oot_metrics"]
    ref["oot_metrics_by_model"] = cand.get("oot_comparison", {})
    with ref_path.open("w", encoding="utf-8") as fh:
        json.dump(ref, fh, indent=2, ensure_ascii=False)

    return {
        "promoted": True,
        "forced": force,
        "model_name": cand["model_name"],
        "model_path": str(model_path),
        "gate": gate,
    }
