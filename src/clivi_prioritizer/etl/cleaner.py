"""ETL cleaner: mixed-date normalization, anomaly auditing, and spend enrichment."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import unicodedata

import numpy as np
import pandas as pd

from clivi_prioritizer.config import Settings, load_settings


@dataclass(frozen=True)
class ETLResult:
    clean_path: Path
    anomalies_path: Path
    total_rows: int
    unique_phones: int
    anomaly_rows: int
    summary: dict[str, Any]


def parse_mixed_datetime(series: pd.Series) -> pd.Series:
    """Deterministically parse ISO (`YYYY-MM-DD HH:MM`) and DMY (`DD/MM/YYYY HH:MM`) timestamps."""
    text = series.astype("string").str.strip()
    iso_hm = pd.to_datetime(
        text.where(text.str.contains("-", na=False)),
        format="%Y-%m-%d %H:%M",
        errors="coerce",
    )
    iso_hms = pd.to_datetime(
        text.where(text.str.contains("-", na=False) & iso_hm.isna()),
        format="%Y-%m-%d %H:%M:%S",
        errors="coerce",
    )
    dmy_hm = pd.to_datetime(
        text.where(text.str.contains("/", na=False)),
        format="%d/%m/%Y %H:%M",
        errors="coerce",
    )
    dmy_hms = pd.to_datetime(
        text.where(text.str.contains("/", na=False) & dmy_hm.isna()),
        format="%d/%m/%Y %H:%M:%S",
        errors="coerce",
    )
    iso_d = pd.to_datetime(
        text.where(text.str.contains("-", na=False) & iso_hm.isna() & iso_hms.isna()),
        format="%Y-%m-%d",
        errors="coerce",
    )
    dmy_d = pd.to_datetime(
        text.where(text.str.contains("/", na=False) & dmy_hm.isna() & dmy_hms.isna()),
        format="%d/%m/%Y",
        errors="coerce",
    )
    return iso_hm.fillna(iso_hms).fillna(dmy_hm).fillna(dmy_hms).fillna(iso_d).fillna(dmy_d)


def _prepare_daily_spend(spend_df: pd.DataFrame) -> pd.DataFrame:
    """Compute leakage-free daily and trailing 7-day spend per channel."""
    spend = spend_df.copy()
    spend["fecha_dt"] = pd.to_datetime(spend["fecha"], format="%Y-%m-%d", errors="coerce")
    spend["gasto_mxn"] = pd.to_numeric(spend["gasto_mxn"], errors="coerce").fillna(0.0)
    spend = (
        spend.groupby(["canal", "fecha_dt"], as_index=False)["gasto_mxn"]
        .sum()
        .sort_values(["canal", "fecha_dt"])
    )
    spend["gasto_canal_7d"] = (
        spend.groupby("canal")["gasto_mxn"]
        .transform(lambda s: s.rolling(window=7, min_periods=1).mean())
        .round(2)
    )
    return spend.rename(columns={"gasto_mxn": "gasto_canal_dia"})


_CANAL_MAP = {
    "google": "Google",
    "meta": "Meta",
    "facebook": "Meta",
    "instagram": "Meta",
    "tiktok": "TikTok",
    "tik tok": "TikTok",
    "referido": "Referido",
    "organico": "Organico",
}

_RESULTADO_MAP = {
    "venta": "venta",
    "en_seguimiento": "en_seguimiento",
    "en seguimiento": "en_seguimiento",
    "seguimiento": "en_seguimiento",
    "no_contesta": "no_contesta",
    "no contesta": "no_contesta",
    "no_interesado": "no_interesado",
    "no interesado": "no_interesado",
    "sin_contactar": "sin_contactar",
    "sin contactar": "sin_contactar",
}

_OBJETIVO_MAP = {
    "control de peso": "control de peso",
    "control_de_peso": "control de peso",
    "bajar de peso": "control de peso",
    "sobrepeso": "control de peso",
    "obesidad": "control de peso",
    "diabetes tipo 2": "diabetes tipo 2",
    "diabetes_tipo_2": "diabetes tipo 2",
    "diabetes": "diabetes tipo 2",
}


def _norm_key(val: Any) -> str:
    text = unicodedata.normalize("NFKD", str(val).strip().lower())
    return "".join(ch for ch in text if not unicodedata.combining(ch))


def _canonicalize_series(series: pd.Series, mapping: dict[str, str]) -> pd.Series:
    def _convert(v: Any) -> Any:
        if pd.isna(v):
            return pd.NA
        key = _norm_key(v)
        return mapping.get(key, str(v).strip())

    return series.map(_convert).astype("string")


def _parse_currency_numeric(series: pd.Series) -> pd.Series:
    cleaned = (
        series.astype("string")
        .str.replace(r"(?i)mxn|\$|,", "", regex=True)
        .str.strip()
        .replace("", pd.NA)
    )
    return pd.to_numeric(cleaned, errors="coerce").astype("Float64")


def _normalize_phone_series(series: pd.Series) -> pd.Series:
    """Extract digits from phones, also recovering Excel scientific notation like 5.5989E+09."""
    def _clean_one(v: Any) -> Any:
        if pd.isna(v):
            return pd.NA
        s = str(v).strip()
        if not s:
            return pd.NA
        if "e+" in s.lower() or "e-" in s.lower():
            try:
                s = f"{int(round(float(s)))}"
            except ValueError:
                pass
        digits = "".join(ch for ch in s if ch.isdigit())
        return digits if digits else pd.NA

    return series.map(_clean_one).astype("string")


def clean_leads_dataframe(
    leads_df: pd.DataFrame,
    spend_df: pd.DataFrame | None,
    settings: Settings,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Clean raw leads, compute audit flags, and separate anomalies for review."""
    df = leads_df.copy()
    # Drop completely empty rows/columns (commonly added when saving CSVs from Excel)
    df.columns = [str(c).strip().lstrip("\ufeff") for c in df.columns]
    df = df.loc[:, ~df.columns.str.match(r"^Unnamed:\s*\d+$")]
    df = df.dropna(how="all").reset_index(drop=True)

    # Ensure expected optional columns exist even on minimal manual exports
    for col in [
        "lead_id", "fecha_registro", "canal", "anuncio", "estado", "edad",
        "objetivo", "plan_de_interes", "telefono", "asesor", "primer_contacto",
        "resultado", "monto_venta",
    ]:
        if col not in df.columns:
            df[col] = pd.NA

    # Standardize string whitespace
    for col in ["lead_id", "canal", "anuncio", "estado", "objetivo", "telefono", "asesor", "resultado"]:
        df[col] = df[col].astype("string").str.strip().replace("", pd.NA)

    # Drop ghost rows that have neither lead_id nor telefono nor fecha_registro
    df = df.dropna(subset=["lead_id", "telefono", "fecha_registro"], how="all").reset_index(drop=True)

    # Canonicalize human-entered typos (case, accents, spaces) in key categorical fields
    df["canal"] = _canonicalize_series(df["canal"], _CANAL_MAP)
    df["resultado"] = _canonicalize_series(df["resultado"], _RESULTADO_MAP)
    df["objetivo"] = _canonicalize_series(df["objetivo"], _OBJETIVO_MAP)

    # Assign fallback ID if a manual row omitted lead_id, and deduplicate exact lead_id collisions
    missing_id = df["lead_id"].isna()
    if missing_id.any():
        df.loc[missing_id, "lead_id"] = [f"AUTO_{i + 1:05d}" for i in df.index[missing_id]]
    df = df.drop_duplicates(subset=["lead_id"], keep="last").reset_index(drop=True)

    # Parse mixed datetime columns
    df["anom_fecha_formato_dmy"] = df["fecha_registro"].astype("string").str.contains("/", na=False)
    df["fecha_registro_dt"] = parse_mixed_datetime(df["fecha_registro"])
    df["primer_contacto_dt"] = parse_mixed_datetime(df["primer_contacto"])
    df["anom_fecha_invalida"] = df["fecha_registro_dt"].isna()

    # Chronological ordering before computing repeat-phone history (prevents future leakage)
    df = df.sort_values(["fecha_registro_dt", "lead_id"], kind="mergesort").reset_index(drop=True)

    # Phone normalization and historical repeat tracking (safe when telefono is missing or scientific notation)
    df["telefono_norm"] = _normalize_phone_series(df["telefono"])
    valid_phone = df["telefono_norm"].notna()
    df["num_registros_previos"] = 0
    if valid_phone.any():
        df.loc[valid_phone, "num_registros_previos"] = (
            df.loc[valid_phone].groupby("telefono_norm").cumcount().astype(int)
        )
    df["anom_telefono_duplicado"] = df["num_registros_previos"] > 0

    df["dias_desde_registro_previo"] = np.nan
    if valid_phone.any():
        prev_reg = df.loc[valid_phone].groupby("telefono_norm")["fecha_registro_dt"].shift(1)
        df.loc[valid_phone, "dias_desde_registro_previo"] = (
            (df.loc[valid_phone, "fecha_registro_dt"] - prev_reg).dt.total_seconds() / 86400.0
        ).round(2)

    # Contact wait duration (used for historical analysis/training, never leaked at 8 AM inference)
    df["mins_primer_contacto"] = (
        (df["primer_contacto_dt"] - df["fecha_registro_dt"]).dt.total_seconds() / 60.0
    )
    df["horas_primer_contacto"] = (df["mins_primer_contacto"] / 60.0).round(3)
    df["anom_contacto_negativo"] = df["mins_primer_contacto"].lt(0).fillna(False)

    # Age validation & clean column
    df["edad_raw"] = pd.to_numeric(df["edad"], errors="coerce")
    df["anom_edad"] = (
        df["edad_raw"].isna()
        | (df["edad_raw"] < settings.etl.min_valid_age)
        | (df["edad_raw"] > settings.etl.max_valid_age)
    )
    df["edad_limpia"] = df["edad_raw"].where(~df["anom_edad"], np.nan)

    # Plan & revenue validation (strips '$', commas, 'MXN' from human-entered values)
    df["plan_de_interes"] = _parse_currency_numeric(df["plan_de_interes"])
    df["monto_venta"] = _parse_currency_numeric(df["monto_venta"])
    df["anom_resultado_invalido"] = ~df["resultado"].isin(settings.etl.valid_results).fillna(False)
    df["anom_venta_cero"] = (df["resultado"] == "venta").fillna(False) & (
        df["monto_venta"].isna() | (df["monto_venta"] <= 0)
    )

    # Imputed revenue for reporting/expected value (uses plan_de_interes when sale has $0 capture bug)
    df["monto_venta_limpio"] = np.where(
        df["anom_venta_cero"],
        df["plan_de_interes"].astype(float),
        df["monto_venta"].astype(float),
    )
    df["es_venta"] = (df["resultado"] == "venta").astype(int)
    df["anuncio_limpio"] = df["anuncio"].fillna("sin_anuncio").astype(str)
    df["asesor_limpio"] = df["asesor"].fillna("sin_asignar").astype(str)

    # Calendar date for daily spend join
    df["fecha_dt"] = df["fecha_registro_dt"].dt.floor("D")
    if spend_df is not None and not spend_df.empty:
        spend_daily = _prepare_daily_spend(spend_df)
        df = df.merge(spend_daily, on=["canal", "fecha_dt"], how="left")
        df["gasto_canal_dia"] = df["gasto_canal_dia"].fillna(0.0)
        df["gasto_canal_7d"] = df["gasto_canal_7d"].fillna(0.0)
    else:
        df["gasto_canal_dia"] = 0.0
        df["gasto_canal_7d"] = 0.0

    # Assemble human-readable anomaly reasons
    anomaly_checks = [
        ("edad_fuera_de_rango", df["anom_edad"]),
        ("venta_monto_cero", df["anom_venta_cero"]),
        ("telefono_duplicado", df["anom_telefono_duplicado"]),
        ("fecha_invalida", df["anom_fecha_invalida"]),
        ("contacto_negativo", df["anom_contacto_negativo"]),
        ("resultado_invalido", df["anom_resultado_invalido"]),
    ]

    reasons = pd.Series("", index=df.index, dtype="object")
    for label, mask in anomaly_checks:
        reasons = np.where(
            mask,
            np.where(reasons == "", label, reasons + ";" + label),
            reasons,
        )
    df["anomaly_reasons"] = pd.Series(reasons, index=df.index)
    df["has_anomaly"] = df["anomaly_reasons"] != ""

    # Separate anomalies table for auditing while keeping full clean dataset with safe flags/imputations
    anomalies_df = df[df["has_anomaly"]].copy()
    clean_df = df[~df["anom_fecha_invalida"] & ~df["anom_resultado_invalido"]].copy()

    # Convert pandas string extension dtypes to standard str/object for broad parquet/sklearn compatibility
    for col in clean_df.select_dtypes(include=["string"]).columns:
        clean_df[col] = clean_df[col].astype(object)
    for col in anomalies_df.select_dtypes(include=["string"]).columns:
        anomalies_df[col] = anomalies_df[col].astype(object)

    summary = {
        "total_raw_rows": int(len(leads_df)),
        "clean_rows": int(len(clean_df)),
        "unique_phones": int(clean_df["telefono_norm"].nunique()),
        "anomaly_rows": int(len(anomalies_df)),
        "dmy_date_rows_standardized": int(df["anom_fecha_formato_dmy"].sum()),
        "invalid_age_rows": int(df["anom_edad"].sum()),
        "zero_revenue_sales": int(df["anom_venta_cero"].sum()),
        "duplicate_phone_rows": int(df["anom_telefono_duplicado"].sum()),
        "uncontacted_leads": int((clean_df["resultado"] == "sin_contactar").sum()),
        "date_min": str(clean_df["fecha_registro_dt"].min()),
        "date_max": str(clean_df["fecha_registro_dt"].max()),
    }
    return clean_df, anomalies_df, summary


def _read_csv_resilient(path: Path) -> pd.DataFrame:
    """Read CSV tolerating Excel UTF-8 BOM, Latin-1 encoding, and semicolon delimiters."""
    for enc in ("utf-8-sig", "latin-1"):
        try:
            df = pd.read_csv(path, encoding=enc)
            if len(df.columns) == 1 and ";" in str(df.columns[0]):
                df = pd.read_csv(path, encoding=enc, sep=";")
            return df
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path)


def run_etl(settings: Settings | None = None) -> ETLResult:
    """Run the ETL pipeline from raw CSVs to cleaned and anomaly Parquet files."""
    cfg = settings or load_settings()
    raw_leads_path = cfg.resolve_path(cfg.paths.raw_leads)
    raw_spend_path = cfg.resolve_path(cfg.paths.raw_spend)
    clean_path = cfg.resolve_path(cfg.paths.clean_leads)
    anomalies_path = cfg.resolve_path(cfg.paths.anomalies_leads)

    leads_df = _read_csv_resilient(raw_leads_path)
    spend_df = _read_csv_resilient(raw_spend_path) if raw_spend_path.exists() else None

    clean_df, anomalies_df, summary = clean_leads_dataframe(leads_df, spend_df, cfg)

    clean_path.parent.mkdir(parents=True, exist_ok=True)
    anomalies_path.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_parquet(clean_path, index=False)
    anomalies_df.to_parquet(anomalies_path, index=False)

    return ETLResult(
        clean_path=clean_path,
        anomalies_path=anomalies_path,
        total_rows=summary["clean_rows"],
        unique_phones=summary["unique_phones"],
        anomaly_rows=summary["anomaly_rows"],
        summary=summary,
    )
