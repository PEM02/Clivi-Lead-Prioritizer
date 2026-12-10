"""Pydantic configuration loader for Clivi Lead Prioritizer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class ProjectConfig(BaseModel):
    name: str = "clivi-lead-prioritizer"
    timezone: str = "America/Mexico_City"
    queue_cutoff_hour: int = Field(default=8, ge=0, le=23)


class PathsConfig(BaseModel):
    raw_leads: str = "data/raw/leads_ficticios.csv"
    raw_spend: str = "data/raw/gasto_por_canal.csv"
    clean_leads: str = "data/processed/leads_clean.parquet"
    anomalies_leads: str = "data/processed/leads_anomalies.parquet"
    morning_queue: str = "data/outputs/cola_matutina.csv"
    impact_simulation: str = "data/outputs/simulacion_impacto.json"
    audit_log: str = "data/outputs/audit_log.csv"
    history_dir: str = "data/outputs/historico"
    model_bundle: str = "artifacts/model_bundle.joblib"
    candidate_bundle: str = "artifacts/candidate_bundle.joblib"
    reference_profile: str = "artifacts/reference_profile.json"
    drift_report: str = "artifacts/drift_report.json"


class ETLConfig(BaseModel):
    min_valid_age: int = Field(default=18, ge=0)
    max_valid_age: int = Field(default=100, le=130)
    valid_results: list[str] = Field(
        default_factory=lambda: [
            "venta",
            "en_seguimiento",
            "no_contesta",
            "no_interesado",
            "sin_contactar",
        ]
    )


class PromotionRulesConfig(BaseModel):
    min_pr_auc_delta: float = -0.01
    max_brier_delta: float = 0.01


class TrainingConfig(BaseModel):
    test_size_days: int = Field(default=10, ge=3)
    recent_open_censored_days: int = Field(default=5, ge=0)
    random_state: int = 42
    calibration_method: str = "sigmoid"
    calibration_cv: int = Field(default=5, ge=2)
    lgbm_params: dict[str, Any] = Field(default_factory=dict)
    promotion_rules: PromotionRulesConfig = Field(default_factory=PromotionRulesConfig)


class TierThresholdsConfig(BaseModel):
    p1_hot_min_expected_revenue: float = 160.0
    p2_warm_min_expected_revenue: float = 80.0


class ScoringConfig(BaseModel):
    advisors_count: int = Field(default=5, ge=1)
    calls_per_advisor_per_day: int = Field(default=25, ge=1)
    avg_call_minutes: float = Field(default=10.0, gt=0)
    fast_contact_threshold_minutes: float = Field(default=30.0, gt=0)
    urgent_wait_hours: float = Field(default=12.0, gt=0)
    decay_half_life_hours: float = Field(default=18.0, gt=0)
    tier_thresholds: TierThresholdsConfig = Field(default_factory=TierThresholdsConfig)


class MonitoringConfig(BaseModel):
    psi_warning: float = 0.10
    psi_critical: float = 0.25
    ks_pvalue_threshold: float = 0.05
    recent_window_days: int = Field(default=10, ge=3)


class Settings(BaseModel):
    project: ProjectConfig = Field(default_factory=ProjectConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    etl: ETLConfig = Field(default_factory=ETLConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    scoring: ScoringConfig = Field(default_factory=ScoringConfig)
    monitoring: MonitoringConfig = Field(default_factory=MonitoringConfig)
    root_dir: Path = Field(default_factory=Path.cwd, exclude=True)

    def resolve_path(self, rel_or_abs: str | Path) -> Path:
        path = Path(rel_or_abs)
        return path if path.is_absolute() else (self.root_dir / path).resolve()


def _find_project_root(start: Path | None = None) -> Path:
    current = (start or Path.cwd()).resolve()
    for candidate in [current, *current.parents]:
        if (candidate / "config" / "settings.yaml").exists():
            return candidate
    return current


def load_settings(config_path: str | Path | None = None) -> Settings:
    """Load and validate YAML configuration into a Settings object."""
    if config_path is not None:
        cfg_file = Path(config_path).resolve()
        root_dir = cfg_file.parent.parent if cfg_file.parent.name == "config" else cfg_file.parent
    else:
        root_dir = _find_project_root()
        cfg_file = root_dir / "config" / "settings.yaml"

    if cfg_file.exists():
        with cfg_file.open("r", encoding="utf-8") as fh:
            raw_cfg = yaml.safe_load(fh) or {}
    else:
        raw_cfg = {}

    return Settings(**raw_cfg, root_dir=root_dir)
