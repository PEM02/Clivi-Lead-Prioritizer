# Clivi Lead Prioritizer — Mission A ("Leave No One Waiting")

*[Leer esta documentación en Español](README.md)*

Modular ML and MLOps system designed to prioritize and assign incoming leads for **Clivi's** clinical/commercial advisor team, maximizing conversions and expected revenue per advisor-hour through a hybrid workflow (8:00 AM morning queue + real-time scoring) **without replacing the existing CRM**.

## Project Architecture

```text
CLIVI_prod/
├── pyproject.toml
├── requirements.txt             # Runtime dependencies for Streamlit Community Cloud
├── packages.txt                 # System dependency (libgomp1 for LightGBM on Linux)
├── README.md                    # Spanish documentation
├── README.en.md                 # English documentation
├── config/
│   └── settings.yaml
├── data/
│   ├── raw/                     # leads_ficticios.csv, gasto_por_canal.csv, demo CSVs
│   ├── processed/               # leads_clean.parquet, leads_anomalies.parquet
│   └── outputs/                 # cola_matutina.csv, simulacion_impacto.json, audit_log.csv, historico/
├── artifacts/
│   ├── model_bundle.joblib      # Calibrated model + preprocessor + SHAP explainer
│   ├── candidate_bundle.joblib  # Candidate model for Human-in-the-Loop promotion
│   ├── reference_profile.json   # OOT metrics (ROC/PR/Brier) & baseline drift distributions
│   └── drift_report.json        # Independent Data Drift report (PSI / KS-test)
├── src/
│   └── clivi_prioritizer/
│       ├── __init__.py
│       ├── config.py
│       ├── storage.py           # Optional Supabase sync client
│       ├── etl/
│       │   └── cleaner.py       # Defensive ETL resilient to manual Excel edits
│       ├── model/
│       │   ├── features.py
│       │   ├── trainer.py
│       │   └── scorer.py
│       ├── monitoring/
│       │   └── drift_detector.py
│       └── cli.py
├── app/
│   └── dashboard.py             # Lean operational monitor (Advisor / Coordinator) with auto-sync & auto-bootstrap
├── EDA/
│   ├── EDA.ipynb                # Exploratory analysis of leads and channel spend
│   └── evaluacion_modelo.ipynb  # Technical evaluation: OOT curves, calibration, AI vs FIFO simulation & Drift
├── scripts/
│   ├── simular_corte_crm.py     # External CRM cut simulator (overnight arrivals & closures)
│   └── reset_sistema.py         # Clean factory reset for repeatable demos
├── sql/
│   └── supabase_schema.sql      # SQL schema for cloud persistence (Phase 2)
└── tests/
    └── test_pipeline.py         # Isolated automated test suite (pytest)
```

## Key Data Engineering, ML & Operational Decisions

1. **Strict Zero Target Leakage:** Features strictly use information available prior to first contact (`canal`, `anuncio`, `estado`, `objetivo`, `edad_limpia`, `plan_de_interes`, registration hour/weekday, historical phone repeat count, `log1p(horas_espera)`, and SLA flags `<= 30 min` / `> 8 h`). Daily channel-spend features were intentionally removed after drift monitoring flagged them `CRITICAL` and experiments in `EDA/experimento_mejora_ranking.ipynb` confirmed better temporal generalization and calibration without them.
2. **Defensive ETL & Anomaly Quarantine:**
   - Deterministic mixed-date parsing (`YYYY-MM-DD HH:MM` and `DD/MM/YYYY HH:MM`), resilient to blank Excel rows, `Unnamed:*` columns, UTF-8 BOM, `;` delimiters, scientific-notation phones, currency symbols (`$2,499`), and accent/casing variations.
   - Audits and quarantines out-of-range ages (`[18, 100]`), `$0` revenue sales, duplicate phone entries (tracked chronologically via `num_registros_previos`), and malformed rows in `data/processed/leads_anomalies.parquet` without disrupting the live queue.
   - Excludes `sin_contactar` and recent `en_seguimiento` leads from supervised training to prevent right-censoring bias.
3. **Out-Of-Time (OOT) Training, Calibration & SHAP:**
   - Benchmarks regularized **LightGBM** against **Logistic Regression** on a chronological OOT holdout with Platt (`sigmoid`) calibration. With 102 historical sales, calibrated Logistic Regression generalizes better (`ROC-AUC = 0.740`, `PR-AUC = 0.182`, `ECE = 0.008`, `Top-20% Capture = 47.6%`, `Lift = 2.37x`).
   - Bundles the calibrated estimator alongside the base model (`LinearExplainer` / `TreeExplainer`) to attach the top-3 aggregated business-level SHAP reasons to every prioritized lead.
4. **Lightweight CRM Overlay (Zero Double-Entry):**
   - Clivi's CRM remains the single source of truth (read-only for this system).
   - Combines **expected value**, **+8-hour conversion decay risk**, and `sin_contactar` priority while respecting per-advisor daily capacity (`25` calls/advisor/day).
   - Advisors advance their queue with **1 click** (`Answered` / `No Answer`) solely for real shift call counts, with an open team view so teammates can cover absences while preserving IP-level attribution.
5. **Clear Separation Between Operations and Technical Analytics:**
   - **Web Monitor (`app/dashboard.py`):** Two focused operational views (**Advisor** and **Coordinator**)—no estimated revenue per lead and no browser-exposed MLOps controls. Includes automatic master-CSV change detection and an IP access/action audit trail visible exclusively to Coordination.
   - **Technical Evaluation (`EDA/evaluacion_modelo.ipynb` + CLI):** OOT metrics, probability calibration, AI vs. FIFO financial simulation, **Human-in-the-Loop** promotion gate (`candidate_bundle.joblib` → `model_bundle.joblib`), and independent **Data Drift** monitoring (PSI + KS-test).

## Quick Start with `uv`

```powershell
# 1. Sync environment
uv sync

# 2. Run the full pipeline (ETL -> Train -> 8:00 AM Score -> Drift)
uv run clivi-prioritizer run-all

# 3. Individual CLI stages
uv run clivi-prioritizer etl
uv run clivi-prioritizer train --no-auto-promote
uv run clivi-prioritizer promote --dry-run
uv run clivi-prioritizer promote
uv run clivi-prioritizer score
uv run clivi-prioritizer score-live --canal Google --plan 2499 --objetivo "diabetes tipo 2" --telefono 55-99990001
uv run clivi-prioritizer drift

# 4. Run automated tests
uv run pytest -v

# 5. Daily shift cycle & external CRM demo scripts
uv run clivi-prioritizer close-day --actor "Coordinator"
uv run clivi-prioritizer start-day
uv run python scripts/simular_corte_crm.py --simular-cierres 10 --inyectar data/raw/demo_corte_nocturno_2026-11-09.csv
uv run python scripts/reset_sistema.py --run-all

# 6. Launch the monitor on local network
uv run streamlit run app/dashboard.py --server.address 0.0.0.0 --server.port 8501
```

## Deploying to Streamlit Community Cloud (HTTPS)

The repository includes `requirements.txt`, `packages.txt`, and automatic first-boot initialization in `app/dashboard.py` (if gitignored `model_bundle.joblib` or `cola_matutina.csv` are not present on a fresh cloud clone, the app bootstraps them automatically).

1. Push the repository to GitHub.
2. In **Streamlit Community Cloud** (`share.streamlit.io`), create a new app pointing to `app/dashboard.py` using **Python 3.11**.
3. *(Optional — Live Google Sheets Sync):* Set `LEADS_SHEET_CSV_URL = "https://docs.google.com/spreadsheets/d/<ID>/edit#gid=0"` in **App Settings → Secrets** (with the sheet shared as read-only or published as CSV). The monitor automatically pulls updates every 30 s while preserving today's call progress.
4. *(Optional — Phase 2 shared cloud persistence):* [sql/supabase_schema.sql](sql/supabase_schema.sql) (`queue_state`, `daily_reports`, `audit_log`), `storage.py`, and [.github/workflows/daily_cycle.yml](.github/workflows/daily_cycle.yml) provide the foundation for **Supabase** synchronization (live write-through implemented; bidirectional cloud reads scoped for 24/7 production rollout).

> **Access Security Note:** Role- and advisor-specific links are managed internally and intentionally omitted from this repository. For public internet exposure, run behind HTTPS with signed access tokens or lightweight authentication.
