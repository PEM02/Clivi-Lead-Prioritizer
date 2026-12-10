"""Leakage-free feature engineering and preprocessing pipeline for Clivi leads."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CATEGORICAL_FEATURES: list[str] = [
    "canal",
    "anuncio_limpio",
    "estado",
    "objetivo",
]

NUMERIC_FEATURES: list[str] = [
    "edad_limpia",
    "edad_anomala",
    "plan_de_interes",
    "hora_registro",
    "es_fuera_horario",
    "dia_semana",
    "es_fin_de_semana",
    "num_registros_previos",
    "log_horas_espera",
    "espera_le_30m",
    "espera_gt_8h",
]

ALL_MODEL_FEATURES: list[str] = CATEGORICAL_FEATURES + NUMERIC_FEATURES

FEATURE_DISPLAY_LABELS: dict[str, str] = {
    "canal": "Canal",
    "anuncio_limpio": "Anuncio",
    "estado": "Estado",
    "objetivo": "Objetivo clínico",
    "edad_limpia": "Edad",
    "edad_anomala": "Edad anómala",
    "plan_de_interes": "Plan de interés",
    "hora_registro": "Hora de registro",
    "es_fuera_horario": "Registro fuera de horario",
    "dia_semana": "Día de la semana",
    "es_fin_de_semana": "Fin de semana",
    "num_registros_previos": "Reincidencia (registros previos)",
    "log_horas_espera": "Tiempo de espera (log h)",
    "espera_le_30m": "Dentro de SLA (<=30 min)",
    "espera_gt_8h": "Espera prolongada (>8 h)",
}


def build_feature_frame(
    df: pd.DataFrame,
    *,
    reference_time: pd.Timestamp | None = None,
    wait_hours_override: float | pd.Series | None = None,
) -> pd.DataFrame:
    """Build strictly 8:00 AM-available features without target leakage.

    - During training (`reference_time=None`, `wait_hours_override=None`), `horas_espera`
      uses historical `horas_primer_contacto` (clipped to [0, 72]) so the model learns
      the speed-to-lead decay effect.
    - During morning scoring (`reference_time` provided), `horas_espera` is computed as
      elapsed hours from `fecha_registro_dt` until `reference_time` (clipped to [0, 72]).
    """
    out = pd.DataFrame(index=df.index)

    reg_dt = pd.to_datetime(df["fecha_registro_dt"])
    out["canal"] = df["canal"].fillna("desconocido").astype(str)
    out["anuncio_limpio"] = (
        df["anuncio_limpio"] if "anuncio_limpio" in df.columns else df["anuncio"].fillna("sin_anuncio")
    ).astype(str)
    out["estado"] = df["estado"].fillna("desconocido").astype(str)
    out["objetivo"] = df["objetivo"].fillna("desconocido").astype(str)

    out["edad_limpia"] = pd.to_numeric(
        df["edad_limpia"] if "edad_limpia" in df.columns else df["edad"],
        errors="coerce",
    )
    out["edad_anomala"] = (
        df["anom_edad"].astype(int)
        if "anom_edad" in df.columns
        else out["edad_limpia"].isna().astype(int)
    )
    out["plan_de_interes"] = pd.to_numeric(df["plan_de_interes"], errors="coerce")
    out["hora_registro"] = reg_dt.dt.hour.astype(float)
    out["es_fuera_horario"] = ((reg_dt.dt.hour < 8) | (reg_dt.dt.hour >= 20)).astype(int)
    out["dia_semana"] = reg_dt.dt.dayofweek.astype(float)
    out["es_fin_de_semana"] = (reg_dt.dt.dayofweek >= 5).astype(int)
    out["num_registros_previos"] = (
        pd.to_numeric(df["num_registros_previos"], errors="coerce").fillna(0).astype(float)
        if "num_registros_previos" in df.columns
        else 0.0
    )

    if wait_hours_override is not None:
        wait_hours = pd.Series(wait_hours_override, index=df.index, dtype=float)
    elif reference_time is not None:
        wait_hours = (pd.Timestamp(reference_time) - reg_dt).dt.total_seconds() / 3600.0
    elif "horas_primer_contacto" in df.columns:
        wait_hours = pd.to_numeric(df["horas_primer_contacto"], errors="coerce")
    else:
        wait_hours = pd.Series(np.nan, index=df.index, dtype=float)

    wait_clipped = wait_hours.clip(lower=0.0, upper=72.0)
    out["log_horas_espera"] = np.log1p(wait_clipped)
    out["espera_le_30m"] = (wait_clipped <= 0.5).astype(int)
    out["espera_gt_8h"] = (wait_clipped > 8.0).astype(int)
    return out[ALL_MODEL_FEATURES]


def build_preprocessor() -> ColumnTransformer:
    """Create a scikit-learn preprocessing pipeline emitting dense named features."""
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="desconocido")),
            (
                "ohe",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                    min_frequency=10,
                ),
            ),
        ]
    )
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
            ("num", num_pipe, NUMERIC_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def format_shap_feature_name(transformed_name: str) -> str:
    """Convert ColumnTransformer feature names into human-readable Spanish labels."""
    if transformed_name.startswith("cat__"):
        raw = transformed_name[len("cat__") :]
        for col in CATEGORICAL_FEATURES:
            prefix = f"{col}_"
            if raw.startswith(prefix):
                val = raw[len(prefix) :]
                return f"{FEATURE_DISPLAY_LABELS.get(col, col)}: {val}"
        return raw
    if transformed_name.startswith("num__"):
        col = transformed_name[len("num__") :]
        return FEATURE_DISPLAY_LABELS.get(col, col)
    return transformed_name
