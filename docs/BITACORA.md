# Bitácora de Desarrollo — Clivi Lead Prioritizer (Misión A)

Registro cronológico de hipótesis, decisiones técnicas, errores encontrados en pruebas reales y ajustes realizados durante los 3 días de construcción.

---

## Fase 1 — Diagnóstico de datos y entendimiento del negocio

### Qué hice
- Realicé un EDA en `EDA/EDA.ipynb` cruzando `leads_ficticios.csv` (`1,811` filas) con `gasto_por_canal.csv` (`42` días: `2026-09-28` a `2026-11-08`).
- Verifiqué duplicados por teléfono, anomalías de captura, tiempos de primer contacto y desempeño económico por canal (CPL, CAC, ROAS y tasa de no contacto).

### Hallazgos que guiaron el diseño
- `1,811` registros corresponden a **`1,741` personas únicas** (`70` reingresos por teléfono).
- `117` leads (`6.5%`) quedaron en `sin_contactar` sin asesor asignado, y `49.1%` de los contactados (`832`) esperó más de 8 horas.
- La conversión cae drásticamente tras los primeros 30 minutos: **`11.96%` (`≤ 30 min`) vs. `4.37%` (`> 30 min`) y `3.37%` (`> 8 h`)**.
- **66.3%** de los leads llegan durante el día (`08:00–19:59`), lo que demostró que una lista estática generada solo a las 8:00 AM no basta para resolver el problema real.
- El 24 de octubre hubo una caída brusca de volumen (`20` leads) alineada con un recorte generalizado de gasto publicitario en todas las plataformas.

---

## Fase 2 — Arquitectura modular, pipeline ML y primeras pruebas en red local

### Decisiones tomadas
1. **De notebook a sistema modular con `uv`:** estructuré el proyecto como paquete Python instalable (`src/clivi_prioritizer/`) con configuración tipada en `config/settings.yaml`, CLI con Typer (`clivi-prioritizer`) y pruebas aisladas en `tests/test_pipeline.py`.
2. **Cero *target leakage* y censura a la derecha:** solo se usan variables disponibles antes del primer contacto; se excluyeron `sin_contactar` y `en_seguimiento` de los últimos 5 días al entrenar (`1,633` filas, `102` ventas).
3. **Regresión Logística calibrada (Platt) sobre LightGBM:** en split cronológico OOT (últimos 10 días), la Regresión Logística calibrada superó a LightGBM en discriminación y calibración, evitando sobreajuste sobre 81 ventas de entrenamiento.
4. **No sustituir el CRM:** en lugar de crear otro sistema que exija capacitación y doble captura, diseñé el dashboard como una capa ligera de 1 clic (`Contestó` / `No contestó`) de solo lectura respecto al CRM.
5. **Vista abierta entre asesores + trazabilidad por IP:** decidí no bloquear la vista de compañeros para permitir que el equipo cubra ausencias o picos de trabajo al instante, manteniendo la identidad fija en el enlace y guardando bitácora de accesos/acciones por IP exclusiva para Coordinación.

### Errores reales detectados y corregidos
- **Drift artificial en `horas_espera` (`PSI = 8.415`):** el detector comparaba leads ya contactados usando el corte de las 8:00 AM del día siguiente en lugar de su tiempo real de primer contacto. Al homologar la definición (`horas_primer_contacto` en contactados y espera real solo en `sin_contactar`), el *Score Drift PSI* bajó a `0.073 OK`.
- **Explicaciones SHAP confusas con One-Hot Encoding:** inicialmente aparecían contribuciones como `Canal: TikTok (+0.31)` en leads de Google (por ausencia de la categoría negativa). Agregué los valores SHAP de vuelta a la variable original de negocio (`Canal=Google (+1.07)`).
- **Desbalance de cupo al avanzar llamadas:** cuando Asesor A marcaba 2 llamadas, el corte global Top-125 empujaba leads adicionales a Asesor B (dejándolo con 26 pendientes). Se corrigió con `_recompute_per_advisor_capacity()` para que cada asesor mantenga su cuota independiente (`25 - gestionadas_hoy`).
- **Salto de +24 h en el corte 8:00 AM:** al ingresar leads de madrugada (`07:45 AM`), el cálculo `max_fecha + 1 día` envejecía artificialmente todos los leads del día anterior 24 horas extra y reducía los críticos P1 de 3 a 1. Se corrigió para usar el corte de las 8:00 AM del mismo día si `max_reg <= 08:00`.
- **Pérdida de avance al cargar CSV a mitad del día:** al subir leads nuevos durante el turno se reiniciaban los clics ya hechos. Se añadió `preserve_today_state=True` en modo *Agregar* y un flujo explícito de cierre/inicio de jornada (`close-day` / `start-day`).

### Poda consciente de sobre-ingeniería
- Al revisar la app con ojos de usuario final, detecté tres elementos que estorbaban o prometían de más:
  1. Mostrar dinero esperado por lead al asesor sin un volumen grande de ventas históricas.
  2. Reglas automáticas de "fatiga/reintentos" que decidían por el asesor cuándo pausar un lead (algo que pertenece al criterio comercial y al CRM).
  3. Exponer una pestaña de MLOps / reentrenamiento en una URL web.
- **Acción:** podé los tres del dashboard operativo y moví toda la evaluación técnica, simulación IA vs. FIFO y monitoreo de Data Drift a `EDA/evaluacion_modelo.ipynb` y al CLI.

---

## Fase 3 — Pruebas de estrés con archivos reales, mejora del modelo (V3) y nube

### Fricción real probando edición manual en Excel
Al simular la operación diaria editando `leads_ficticios.csv` directamente en Excel aparecieron **dos fallos reales que un script sintético no habría visto**:
1. Excel agregó 2 filas vacías al final (`,,,,,,,,,,,,`), provocando `IntCastingNaNError` al agrupar teléfonos vacíos.
2. Excel agregó una columna fantasma (`Unnamed: 13`) que rompió el merge de CSVs.

**Solución implementada:**
- Blindé `cleaner.py` contra edición humana/Excel: eliminación de filas vacías y columnas `Unnamed:*`, tolerancia a BOM/Latin-1 y separador `;`, limpieza de símbolos de moneda (`$2,499 MXN`), recuperación de teléfonos en notación científica (`5.5989E+09`), normalización de acentos/mayúsculas en categorías y cuarentena de filas corruptas sin tumbar la cola.
- Agregué un aviso discreto solo para Coordinador cuando se aíslan filas rotas y cubrí todos estos casos con un test automatizado nuevo (`test_clean_leads_handles_human_excel_edits`, **6/6 tests en verde**).
- Reforcé la separación de responsabilidades creando un simulador externo (`scripts/simular_corte_crm.py`) que inyecta leads nocturnos y simula cierres en el CRM (`--simular-cierres`) sin que el dashboard escriba jamás sobre la base maestra.

### Experimento y promoción del modelo V3
- Creé `EDA/experimento_mejora_ranking.ipynb` evaluando 8 variantes en **4-fold CV Temporal (`TimeSeriesSplit`) + Holdout OOT** sin tocar producción.
- Hipótesis probadas:
  1. Reemplazar `horas_espera` lineal por `log1p(horas_espera)` + indicadores de SLA (`<= 30 min` y `> 8 h`).
  2. Retirar `gasto_canal_dia` y `gasto_canal_7d` (que generaban drift `CRITICAL` y no existen a las 8:00 AM en vivo).
- **Resultado (`V3` promovido a producción):**
  - CV Temporal ROC-AUC: `0.7026` → **`0.7213`**
  - OOT ROC-AUC / PR-AUC: `0.7382 / 0.1821` → **`0.7396 / 0.1824`**
  - Error de calibración (ECE): `0.0156` → **`0.0079`** (`-49%`)
  - Captura Top-20% OOT: `42.9%` (`2.13x`) → **`47.6%`** (`2.37x`)
  - Backtest real OOT (Top 30%): **`13` ventas reales (`\$20,187`)** vs. **`4` ventas (`\$5,796`)** en FIFO
  - Data Drift global: bajó de **`CRITICAL` → `WARNING`** (Score Drift PSI `0.0408 OK`).

### Despliegue en la nube (Streamlit Community Cloud + Google Sheets)
- Agregué auto-arranque en `app/dashboard.py` (para regenerar el modelo y la cola al primer inicio en nube sin subir binarios `.joblib` a Git), `packages.txt` (`libgomp1`) y `requirements.txt`.
- Integré lectura en vivo desde Google Sheets (`LEADS_SHEET_CSV_URL` en Streamlit Secrets, auto-sync cada 30 s por hash SHA-256 + botón manual en Coordinador).
- **Bug real en despliegue:** el primer intento devolvió `HTTP 400: Bad Request` porque el endpoint `/export?format=csv` de Google rechaza parámetros extra (`&_t=`) y `gid=0` cuando la pestaña importada tiene otro ID. Se corrigió omitiendo `gid` cuando no viene en la URL, usando encabezados `Cache-Control: no-cache` y añadiendo respaldo automático `/gviz/tq?tqx=out:csv`.

---

## Fase 4 — Prueba con dos personas (registro de sesión)

> *[Llena esta tabla justo después de hacer tu prueba con las 2 personas]*

| Aspecto | Persona 1 (`[Nombre / perfil]`) | Persona 2 (`[Nombre / perfil]`) |
| :--- | :--- | :--- |
| **Dispositivo y enlace probado** | `[Ej. Celular — Asesor A]` | `[Ej. Laptop — Asesor B / Coordinador]` |
| **¿Entendió qué hacer sin ayuda?** | `[Sí / Parcial — detalle]` | `[Sí / Parcial — detalle]` |
| **Tiempo hasta su primera acción** | `[Ej. ~15 segundos]` | `[Ej. ~20 segundos]` |
| **Dudas o fricciones detectadas** | `[Qué preguntó o dónde dudó]` | `[Qué preguntó o dónde dudó]` |
| **Ajuste realizado (o backlog)** | `[Qué cambiaste o dejarías para fase 2]` | `[Qué cambiaste o dejarías para fase 2]` |

---

## Aprendizajes principales del proyecto
1. **El valor real está en la velocidad y adopción, no en un modelo complejo:** con 102 ventas históricas, una Regresión Logística bien calibrada + `log1p(horas_espera)` supera a modelos más complejos y permite explicar cada prioridad en español claro.
2. **Probar con archivos y dispositivos reales revela fallos invisibles en notebooks:** los problemas más críticos (Excel agregando filas/columnas vacías, cuotas desbalanceadas, corte de 8:00 AM en madrugada, HTTP 400 de Google Sheets) aparecieron únicamente al operar la herramienta de verdad.
3. **Saber qué quitar importa tanto como qué construir:** podar métricas financieras dudosas y controles de MLOps de la pantalla operativa hizo el producto mucho más creíble y usable para un equipo clínico/comercial real.
