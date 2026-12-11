# Clivi Lead Prioritizer — Misión A ("Que nadie se quede esperando")

*[Read this documentation in English](README.en.md)*

Sistema modular de ML y MLOps para priorizar y asignar leads al equipo comercial/clínico de **Clivi**, maximizando conversiones e ingreso esperado por hora-asesor mediante un esquema híbrido (cola matutina 8:00 AM + actualización en tiempo real) **sin sustituir el CRM actual**.

## Arquitectura del proyecto

```text
CLIVI_prod/
├── pyproject.toml
├── requirements.txt             # Dependencias de runtime para Streamlit Community Cloud
├── packages.txt                 # Dependencia de sistema (libgomp1 para LightGBM en Linux)
├── README.md                    # Documentación en español
├── README.en.md                 # Documentation in English
├── config/
│   └── settings.yaml
├── data/
│   ├── raw/                     # leads_ficticios.csv, gasto_por_canal.csv, CSVs de demo
│   ├── processed/               # leads_clean.parquet, leads_anomalies.parquet
│   └── outputs/                 # cola_matutina.csv, simulacion_impacto.json, audit_log.csv, historico/
├── artifacts/
│   ├── model_bundle.joblib      # Modelo calibrado + preprocesador + explainer SHAP
│   ├── candidate_bundle.joblib  # Modelo candidato para validación Human-in-the-Loop
│   ├── reference_profile.json   # Métricas OOT (ROC/PR/Brier) y distribuciones base de drift
│   └── drift_report.json        # Reporte independiente de Data Drift (PSI / KS)
├── src/
│   └── clivi_prioritizer/
│       ├── __init__.py
│       ├── config.py
│       ├── storage.py           # Cliente opcional de sincronización con Supabase
│       ├── etl/
│       │   └── cleaner.py       # ETL defensivo tolerante a ediciones en Excel
│       ├── model/
│       │   ├── features.py
│       │   ├── trainer.py
│       │   └── scorer.py
│       ├── monitoring/
│       │   └── drift_detector.py
│       └── cli.py
├── app/
│   └── dashboard.py             # Monitor ligero (Asesor / Coordinador) con auto-sync y auto-arranque
├── EDA/
│   ├── EDA.ipynb                # Análisis exploratorio de leads y gasto por canal
│   └── evaluacion_modelo.ipynb  # Evaluación técnica: OOT, calibración, simulación IA vs FIFO y Drift
├── scripts/
│   ├── simular_corte_crm.py     # Simulador externo de cortes del CRM (entradas y cierres)
│   └── reset_sistema.py         # Reseteo limpio de fábrica para pruebas repetibles
├── sql/
│   └── supabase_schema.sql      # Esquema SQL para persistencia en nube (fase 2)
└── tests/
    └── test_pipeline.py         # Pruebas automatizadas aisladas con pytest
```

## Decisiones clave de Ingeniería de Datos, ML y Operación

1. **Cero *target leakage*:** Las variables del modelo solo emplean información disponible antes del primer contacto (`canal`, `anuncio`, `estado`, `objetivo`, `edad_limpia`, `plan_de_interes`, horario/día de registro, reincidencia histórica por teléfono, `log1p(horas_espera)` y banderas SLA `<= 30 min` / `> 8 h`). Se excluyeron las variables de gasto diario del canal tras detectar drift `CRITICAL` y comprobar en `EDA/experimento_mejora_ranking.ipynb` que excluirlas mejora generalización temporal y calibración.
2. **ETL defensivo y auditoría de anomalías:**
   - Normalización determinista de fechas mixtas (`YYYY-MM-DD HH:MM` y `DD/MM/YYYY HH:MM`), tolerancia a filas vacías, columnas `Unnamed:*`, BOM, separador `;`, teléfonos en notación científica, signos `$` y variaciones de acentos/mayúsculas.
   - Cuarentena en `data/processed/leads_anomalies.parquet` de edades fuera de `[18, 100]`, ventas con `monto_venta == 0`, teléfonos duplicados (convertidos a `num_registros_previos`) y filas con fecha o estatus inválido, sin interrumpir la cola operativa.
   - Exclusión de `sin_contactar` y `en_seguimiento` recientes del entrenamiento supervisado para evitar sesgo por censura a la derecha.
3. **Entrenamiento Out-Of-Time (OOT), calibración y SHAP:**
   - Compara **LightGBM regularizado** contra **Regresión Logística** en split cronológico OOT con calibración Platt (`sigmoid`). Con 102 ventas históricas, la Regresión Logística calibrada generaliza mejor (`ROC-AUC = 0.740`, `PR-AUC = 0.182`, `ECE = 0.008`, `Top-20% Capture = 47.6%`, `Lift = 2.37x`).
   - Empaqueta el estimador calibrado (probabilidades) junto al estimador base (`LinearExplainer` / `TreeExplainer`) para explicar cada lead con las 3 principales razones SHAP agregadas por variable de negocio.
4. **Capa ligera sobre el CRM (sin doble captura):**
   - El CRM sigue siendo la única fuente de verdad (solo lectura para este sistema).
   - Combina **ingreso esperado** + **riesgo de caída de conversión a +8 horas** + prioridad a `sin_contactar`, respetando la cuota diaria por asesor (`25` llamadas/día).
   - El asesor avanza su cola con **1 clic** (`Contestó` / `No contestó`) únicamente para conteos reales del turno, con vista abierta para cubrir ausencias de compañeros y trazabilidad automática por IP.
5. **Separación clara entre operación y evaluación técnica:**
   - **Dashboard web (`app/dashboard.py`):** 2 vistas operativas ligeras (**Asesor** y **Coordinador**), sin mostrar dinero estimado por lead ni exponer controles de MLOps en navegador; incluye detección automática de cambios en el CSV maestro y bitácora persistente de accesos/acciones por IP exclusiva para Coordinación.
   - **Evaluación técnica (`EDA/evaluacion_modelo.ipynb` + CLI):** métricas OOT, calibración, simulación financiera IA vs. FIFO, gobernanza **Human-in-the-Loop** (`candidate_bundle.joblib` → `model_bundle.joblib`) y detector independiente de **Data Drift** (PSI + KS-test).

## Uso rápido con `uv`

```powershell
# 1. Sincronizar dependencias
uv sync

# 2. Ejecutar el pipeline completo (ETL -> Train -> Score 8:00 AM -> Drift)
uv run clivi-prioritizer run-all

# 3. Comandos individuales
uv run clivi-prioritizer etl
uv run clivi-prioritizer train --no-auto-promote
uv run clivi-prioritizer promote --dry-run
uv run clivi-prioritizer promote
uv run clivi-prioritizer score
uv run clivi-prioritizer score-live --canal Google --plan 2499 --objetivo "diabetes tipo 2" --telefono 55-99990001
uv run clivi-prioritizer drift

# 4. Ejecutar pruebas automatizadas
uv run pytest -v

# 5. Ciclo diario y scripts de simulación para demo
uv run clivi-prioritizer close-day --actor "Coordinador"
uv run clivi-prioritizer start-day
uv run python scripts/simular_corte_crm.py --simular-cierres 10 --inyectar data/raw/demo_corte_nocturno_2026-11-09.csv
uv run python scripts/reset_sistema.py --run-all

# 6. Levantar el servidor del monitor en red local
uv run streamlit run app/dashboard.py --server.address 0.0.0.0 --server.port 8501
```

## Despliegue en Streamlit Community Cloud (HTTPS) y preparación para nube

El repositorio ya incluye `requirements.txt`, `packages.txt` y auto-arranque en `app/dashboard.py` (si al clonarse en la nube aún no existen `model_bundle.joblib` ni `cola_matutina.csv`, el monitor los inicializa automáticamente en el primer arranque).

1. Sube el repositorio a GitHub.
2. En **Streamlit Community Cloud** (`share.streamlit.io`), crea una app apuntando a `app/dashboard.py` con **Python 3.11**.
3. *(Opcional — Google Sheets en vivo):* Agrega `LEADS_SHEET_CSV_URL = "https://docs.google.com/spreadsheets/d/<ID>/edit#gid=0"` en **App Settings → Secrets** (con la hoja compartida para lectura o publicada como CSV). El monitor sincronizará cambios automáticamente cada 30 s sin perder los clics del día.
4. *(Opcional — Fase 2 de persistencia compartida):* El esquema [sql/supabase_schema.sql](sql/supabase_schema.sql) (`queue_state`, `daily_reports`, `audit_log`), el cliente `storage.py` y el workflow [.github/workflows/daily_cycle.yml](.github/workflows/daily_cycle.yml) están listos como base de sincronización con **Supabase** (escritura en vivo implementada; lectura bidireccional proyectada para despliegue 24/7 en producción).

> **Nota sobre accesos:** Los enlaces personalizados por rol/asesor son administrados internamente y no se documentan en este repositorio por seguridad operativa. Para entornos expuestos en internet público se recomienda operar detrás de HTTPS con tokens firmados o autenticación ligera.
