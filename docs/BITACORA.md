# Bitácora de Desarrollo — Clivi Lead Prioritizer (Misión A)

Registro por día de hallazgos, decisiones de diseño, errores corregidos en pruebas reales y forma en que utilicé IA durante los 3 días de construcción.

---

## Día 1 — Diagnóstico de datos, economía por canal y definición del problema real

### Qué hice
- Realicé el análisis exploratorio en `EDA/EDA.ipynb` cruzando `leads_ficticios.csv` (`1,811` filas) con `gasto_por_canal.csv` (`42` días: `2026-09-28` a `2026-11-08`).
- Validé la diferencia entre registros y personas únicas (`1,811` IDs vs. `1,741` teléfonos únicos, `70` reincidencias).
- Audité anomalías de calidad (`109` fechas en formato `DD/MM/YYYY`, `14` edades inválidas `[0, 3, 140, 199]` y `5` ventas con monto `$0`).
- Medí el impacto real del tiempo de respuesta (*speed-to-lead*) y la rentabilidad por canal (CPL, CAC, ROAS y tasa de no contacto).

### Hallazgos clave
- `117` leads (`6.5%`) quedaron en `sin_contactar` sin asesor asignado, y `49.1%` de los contactados (`832`) esperó más de 8 horas.
- La conversión cae en picada después de 30 minutos: **`11.96%` (`≤ 30 min`) vs. `4.37%` (`> 30 min`) y `3.37%` (`> 8 h`)**.
- **66.3%** de los leads llegan durante el horario laboral (`08:00–19:59`), lo que demostró que una cola estática solo a las 8:00 AM dejaría fríos a los leads del día.
- TikTok mostró el peor desempeño económico (CAC `$7,731`, ROAS `0.23x`, `54%` sin contacto/sin respuesta); además, el 24 de octubre hubo un desplome a 20 leads alineado con una caída general de inversión en pauta.

### Cómo usé IA este día
- Delegué a Gemini (Antigravity) la generación rápida de celdas de pandas y gráficas comparativas para acelerar la exploración.
- **Dónde intervine y corregí:** cuestioné cómo se contaban personas únicas vs. `lead_id`, validé que los `sin_contactar` no se eliminaran del denominador de demanda, pedí verificar si los planes mostrados en anuncios de Meta eran mensuales (matizando la lectura del ROAS/LTV) y ajusté las gráficas para incluir canales `Organico` y `Referido`.

---

## Día 2 — Arquitectura modular, modelo calibrado y poda de sobre-ingeniería

### Qué hice
- Migré de notebooks a un paquete modular en Python con `uv` (`src/clivi_prioritizer/`), configuración validada en `config/settings.yaml`, CLI (`clivi-prioritizer`) y suite de pruebas automatizadas (`tests/test_pipeline.py`).
- Entrené y comparé LightGBM regularizado vs. Regresión Logística calibrada (Platt) en split cronológico OOT, excluyendo `sin_contactar` y `en_seguimiento` recientes (censura a la derecha) y garantizando cero *target leakage*.
- Construí el monitor web en Streamlit (`app/dashboard.py`) y realicé pruebas reales en red local desde PC y celular.

### Decisiones de diseño y correcciones reales
- **No reemplazar el CRM:** descarté un flujo que obligara a los asesores a capturar resultados en dos sistemas; la herramienta quedó como una capa ligera de priorización (solo lectura respecto al CRM) con botones de 1 clic (`Contestó` / `No contestó`).
- **Vista abierta entre asesores + trazabilidad por IP:** decidí permitir que un asesor consulte y apoye pendientes de compañeros en caso de ausencia, eliminando selectores de rol y fijando identidad por enlace + registro de IPs exclusivo para Coordinación.
- **Bugs reales detectados al probar en PC y celular:**
  - *Drift artificial en `horas_espera` (`PSI = 8.415`):* el detector comparaba leads ya contactados contra el corte de las 8:00 AM del día siguiente. Al corregir la referencia, el Score Drift bajó a `0.073 OK`.
  - *Etiquetas SHAP confusas con One-Hot Encoding:* se agregaron las contribuciones de vuelta por variable de negocio (`Canal=Google`).
  - *Desbalance de cuota (26 pendientes en Asesor B):* el corte global Top-125 empujaba leads extra al siguiente asesor al marcar llamadas. Se corrigió con cuota independiente por asesor (`25 - gestionadas_hoy`).
  - *Salto de +24 h en el corte 8:00 AM* al agregar leads de madrugada (`07:45 AM`), que bajaba críticos P1 de 3 a 1; se corrigió el cálculo de `same_day_cutoff`.
  - *Pérdida de avance al cargar CSV a mitad del día:* se agregó `preserve_today_state=True` para no borrar llamadas ya gestionadas.
- **Poda consciente de sobre-ingeniería:** tras revisar la interfaz, eliminé de la vista operativa el dinero estimado por lead (falsa precisión sobre 102 ventas), las reglas automáticas de fatiga/reintentos (decisión comercial del CRM) y la pestaña de MLOps en navegador, moviendo la evaluación técnica y Data Drift a `EDA/evaluacion_modelo.ipynb` y al CLI.

### Cómo usé IA este día
- Delegué a la IA el *scaffolding* del paquete modular, la escritura del CLI, las funciones de scoring/SHAP, los tests iniciales y las iteraciones de interfaz en Streamlit.
- **Dónde intervine y corregí:** detecté el problema de diseño de reemplazar el CRM, cuestioné la vulnerabilidad de una lista fija a las 8:00 AM, descubrí probando en vivo el bug de los 26 pendientes, el reinicio de contadores al subir CSV y la caída de P1 de 3 a 1, y ordené podar métricas engañosas y controles de MLOps que la IA había sobre-diseñado inicialmente.

---

## Día 3 — Blindaje contra Excel, mejora del modelo (V3), nube y prueba de usuario

### Qué hice
- **Pruebas de estrés editando el CSV maestro en Excel:** aparecieron dos fallos reales (filas vacías `,,,,,,,,,,,,` que provocaron `IntCastingNaNError` y una columna fantasma `Unnamed: 13`). Blindé `cleaner.py` contra edición humana (BOM, `;`, filas/columnas vacías, `$2,499 MXN`, teléfonos en notación científica, acentos/mayúsculas y cuarentena sin tumbar la cola) y agregué un test específico (`6/6 passed`).
- **Separación estricta CRM vs. monitor:** descarté que el simulador leyera clics del dashboard hacia el archivo maestro y construí `scripts/simular_corte_crm.py` (con `--simular-cierres` para drenar leads desde el CRM simulado) y `scripts/reset_sistema.py`.
- **Experimento científico y promoción del modelo V3 (`EDA/experimento_mejora_ranking.ipynb`):** probé `log1p(horas_espera)` + indicadores SLA (`<= 30 min`, `> 8 h`) y retiré `gasto_canal_*` (que disparaban drift `CRITICAL` y no existen a las 8:00 AM).
  - *Resultado promovido:* CV Temporal ROC-AUC subió de `0.7026` → **`0.7213`**, OOT ROC/PR `0.7396 / 0.1824`, error de calibración (ECE) cayó a la mitad (`0.0156` → **`0.0079`**), captura Top-20% subió de `42.9%` → **`47.6%`** (`Lift 2.37x`), backtest real OOT Top-30% logró **`13` ventas reales ($20,187)** vs. **`4` ventas ($5,796)** en FIFO, y el drift global bajó de `CRITICAL` → **`WARNING`** (`Score Drift PSI = 0.0408 OK`).
- **Despliegue en la nube (Streamlit Community Cloud + Google Sheets en vivo):** agregué auto-arranque del modelo en nube, `packages.txt`, `requirements.txt` y sincronización automática desde Google Sheets (`LEADS_SHEET_CSV_URL`, cada 30 s por hash SHA-256). Corregí un `HTTP 400: Bad Request` real causado por parámetros extra (`&_t=`) y `gid=0` forzado en `/export?format=csv` (con respaldo automático `/gviz/tq?tqx=out:csv`).
- **Iteración directa por feedback de prueba con usuario:** tras observar el uso real, agregué en la vista de Coordinador la **reasignación de llamadas entre asesores** (mover 1 llamada específica o redistribuir todos los pendientes de un asesor ausente, preservando la reasignación ante sincronizaciones de Google Sheets y registrándola en la bitácora por IP). También se documentó el `Reboot app` necesario en Streamlit Cloud cuando se actualizan submódulos de `src/`.

### Prueba con usuarios (registro de sesión)

| Aspecto | Persona 1 |
| :--- | :--- |
| **Dispositivo y enlace probado** | Laptop y celular |
| **¿Entendió qué hacer sin ayuda?** | Sí |
| **Tiempo hasta su primera acción** | ~10 segundos |
| **Dudas o fricciones detectadas** | Preguntó cómo llenar datos cuando no conoce todos los campos del registro y sugirió poder reasignar llamadas entre asesores desde Coordinación |
| **Ajuste realizado** | Se implementó la **reasignación de llamadas por Coordinador** (individual y masiva por ausencia) con persistencia y auditoría por IP (`test_pipeline.py` actualizado, 6/6 en verde) |

### Cómo usé IA este día
- Delegué a la IA la implementación del blindaje en `cleaner.py`, el notebook de experimentos de ranking V3, la integración con Google Sheets, la lógica de reasignación en `scorer.py`/`dashboard.py` y el borrador estructurado de documentación.
- **Dónde intervine y corregí:** probé la herramienta con ediciones reales en Excel (exponiendo fallos que los tests sintéticos no veían), frené el acoplamiento cuando el simulador escribía desde el dashboard hacia el maestro del CRM, probé el despliegue real en Streamlit Cloud + Google Sheets reportando el `HTTP 400` y el `ImportError` de hot-reload, realicé la prueba de usuario real y decidí incorporar su sugerencia de reasignación de llamadas.

---

## Aprendizajes principales del proyecto
1. **El valor real está en velocidad y adopción, no en complejidad innecesaria:** con 102 ventas históricas, una Regresión Logística calibrada con `log1p(horas_espera)` supera a modelos más complejos y permite explicar cada prioridad en español claro.
2. **Probar en el entorno real destapa errores invisibles en local o en notebooks:** filas vacías de Excel, `Unnamed: 13`, cuotas desbalanceadas, `HTTP 400` en Google Sheets y necesidades reales como reasignar llamadas solo salieron al operar la herramienta de verdad.
3. **Usar IA acelera la ejecución, pero el criterio de producto y validación es humano:** delegar código me permitió iterar rápido en 3 días, mientras mi foco estuvo en validar datos, podar sobre-ingeniería, respetar el flujo real del CRM y escuchar feedback de usuarios.
