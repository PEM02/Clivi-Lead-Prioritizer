# Memo Ejecutivo — Misión A: "Que nadie se quede esperando"

**Para:** Equipo de Dirección y Operaciones Comerciales — Clivi  
**De:** Patricio Escobar  
**Asunto:** Propuesta e implementación de priorizador híbrido de leads sin sustituir el CRM actual  

---

## 1. Resumen ejecutivo

El análisis de los últimos 42 días de operación (`1,811` registros de leads) muestra que el principal cuello de botella comercial de Clivi no es la falta de demanda, sino **el orden y la velocidad con que se atiende a las personas que ya pidieron información**:

- **117 leads (6.5%) nunca recibieron asesor ni primer contacto**, a pesar de haber costado pauta (`57` de Meta, `37` de TikTok y `12` de Google).
- **49.1% de los leads contactados (`832` de `1,694`) esperó más de 8 horas.**
- Cuando se contacta en **≤ 30 minutos**, la tasa de venta es **11.96%**; después de 30 minutos cae a **4.37%** (`-63.5%` relativo), y después de 8 horas baja a **3.37%**.

Para atacar esto sin generar fricción operativa ni obligar al equipo a aprender un CRM nuevo, construí **Clivi Lead Prioritizer**: una **capa ligera de priorización** que se conecta al corte del CRM (solo lectura), entrega cada mañana a las 8:00 AM la lista priorizada y balanceada para los 5 asesores, y se actualiza en vivo conforme entran nuevas solicitudes durante el día.

En validación estricta fuera de tiempo (**Out-Of-Time**, últimos 10 días, `298` leads / `21` ventas reales), priorizar con el modelo captura **13 ventas reales ($20,187 MXN)** en el primer 30% de llamadas (`89` llamadas), frente a **4 ventas reales ($5,796 MXN)** atendiendo por orden de llegada (FIFO): **+225% más ventas reales con el mismo esfuerzo del equipo**.

---

## 2. Hallazgos clave de los datos

1. **Personas únicas vs. registros:** los `1,811` registros corresponden a **`1,741` personas únicas** (`70` teléfonos pidieron información más de una vez). Esos reingresos se conservaron como señal de reincidencia (`num_registros_previos`) en lugar de desecharse.
2. **Distribución horaria:** **66.3%** (`1,201`) de los leads llegan en horario laboral (`08:00–19:59`) y **33.7%** (`610`) durante la noche/madrugada (`20:00–07:59`). Esto descartó una solución exclusivamente batch a las 8:00 AM y justificó un **esquema híbrido** (corte matutino + actualización continua).
3. **Calidad de datos del CRM:** se auditaron y aislaron anomalías sin perder información útil: `109` fechas en formato `DD/MM/YYYY`, `14` edades fuera de rango (`0, 3, 140, 199`) y `5` ventas registradas con monto `$0`.
4. **Eficiencia por canal (42 días):**
   - **Google:** gasto `$36,453` · `27` ventas · CAC `$1,350` · ROAS `1.01x`
   - **Meta:** gasto `$93,373` · `52` ventas · CAC `$1,796` · ROAS `0.88x`
   - **TikTok:** gasto `$23,194` · `3` ventas · CAC `$7,731` · ROAS `0.23x` (`54%` no contesta o sin contactar)
   - *Nota importante sobre ROAS:* dado que en pauta principal de Meta aparece un esquema de **plan mensual**, si el monto registrado corresponde solo al primer cobro, el ROAS real depende de la retención mensual (LTV). Confirmar retención por canal es una prioridad paralela antes de recortar presupuesto en Meta; en TikTok, sin embargo, la baja contactabilidad y volumen mínimo de cierres sí justifican pausar o rediseñar campaña.

---

## 3. Diseño de la herramienta (criterio de producto)

La decisión central de arquitectura fue **no reemplazar el CRM de Clivi**:

- **Cero doble captura:** el CRM sigue siendo la única fuente de verdad (solo lectura para el priorizador). Los asesores continúan registrando ventas y seguimiento en su CRM habitual.
- **Interfaz mínima en 2 vistas separadas por enlace:**
  - **Vista Asesor:** muestra únicamente su siguiente llamada recomendada (teléfono, plan, canal, motivo en español generado con SHAP y acción sugerida) y 2 botones de 1 clic (`Contestó` / `No contestó`) solo para llevar el avance real del turno. La vista permite ver las colas de compañeros para cubrir ausencias rápidamente, atribuyendo siempre la acción al usuario que la ejecutó.
  - **Vista Coordinador:** carga de CSV del CRM o sincronización automática desde Google Sheets cada 30 s, ingreso rápido de lead en vivo, **reasignación de llamadas entre asesores** (individual o redistribución completa de pendientes ante ausencias), cierre diario con conteos reales y bitácora de accesos/acciones por IP para trazabilidad interna.
- **Sin promesas engañosas en pantalla operativa:** con `102` ventas históricas, mostrar "dinero esperado por cliente" al asesor genera falsa precisión. Las probabilidades, la simulación financiera IA vs. FIFO y el monitoreo de Data Drift se movieron deliberadamente al entorno técnico (`EDA/evaluacion_modelo.ipynb` + CLI).

---

## 4. Modelo de ranking y validación

- **Cero *target leakage*:** se entrenó únicamente con variables disponibles antes del primer contacto. Se excluyeron los `117` `sin_contactar` y los `61` `en_seguimiento` de los últimos 5 días para evitar sesgo por censura a la derecha (`1,633` leads entrenables, `102` ventas).
- **Elección del modelo:** en validación cronológica OOT se comparó LightGBM regularizado contra **Regresión Logística con calibración Platt (`sigmoid`)**. La Regresión Logística calibrada generalizó mejor y resultó más estable y explicable para este tamaño de muestra.
- **Iteración V3 (validada en `EDA/experimento_mejora_ranking.ipynb`):**
  - Se reemplazó `horas_espera` lineal por `log1p(horas_espera)` + indicadores de SLA (`<= 30 min` y `> 8 h`) para reflejar la caída real en escalón tras 30 minutos.
  - Se retiraron `gasto_canal_dia` y `gasto_canal_7d` tras detectar Data Drift `CRITICAL` en ellas (y porque no están disponibles en vivo a las 8:00 AM).
  - **Impacto medido:** ROC-AUC en CV temporal subió de `0.7026` a **`0.7213`**, el error de calibración (ECE) en OOT cayó a la mitad (`0.0156` → **`0.0079`**), la captura real de ventas en el Top 20% subió de `42.9%` a **`47.6%`** (`Lift 2.37x`), y el estado global de Drift bajó de `CRITICAL` a **`WARNING`** (Score Drift PSI = `0.0408 OK`).
- **Simulación a capacidad diaria (5 asesores × 25 llamadas = 125/día):** `7.05` vs `3.44` conversiones esperadas (`+104.6%`), elevando el ingreso esperado por hora-asesor de `$280.43` a `$611.72 MXN/h`.

---

## 5. Qué no funciona todavía (limitaciones honestas y plan a 30 días)

1. **Tamaño de muestra (`102` ventas):** antes de confiar en proyecciones financieras fijas, se requiere un **piloto controlado de 2 a 4 semanas** midiendo dos KPIs reales: porcentaje de leads contactados en `≤ 30 min` y tasa de cierre real del equipo.
2. **Vigencia de leads en seguimiento:** hoy la cola reúne `655` leads porque el CRM mantiene `540` casos en `en_seguimiento`. Acordar con operación una ventana de caducidad (ej. archivar sin respuesta tras 30 días) mantendrá la cola mucho más ágil.
3. **Persistencia compartida bidireccional y seguridad para producción 24/7:** la herramienta ya opera en HTTPS (Streamlit Cloud + Google Sheets en vivo) y deja preparados el esquema SQL (`sql/supabase_schema.sql`), cliente (`storage.py`) y workflow nocturno (`.github/workflows/daily_cycle.yml`), pero la lectura bidireccional desde Supabase queda para fase 2 (hoy la nube lee desde Google Sheets/CSV local del contenedor). Asimismo, para producción permanente en internet público se deben sustituir los parámetros de URL por tokens firmados o autenticación ligera.

---

## Enlaces de entrega

- **Herramienta en vivo:** [Acceso Asesor](https://clivi-lead-prioritizer-iumsvwq5eappwwcdh4kk5aw.streamlit.app/?asesor=Asesor%20B) · [Acceso Coordinador](https://clivi-lead-prioritizer-iumsvwq5eappwwcdh4kk5aw.streamlit.app/?rol=coordinador) · [Google Sheets (base en vivo)](https://docs.google.com/spreadsheets/d/1bRZfw7yvaXvJpoFoNmMTaZWzk0N8Y2XWvxBjh4ItfCw/edit?usp=sharing)
- **Repositorio:** [GitHub — PEM02/Clivi-Lead-Prioritizer](https://github.com/PEM02/Clivi-Lead-Prioritizer)

> **Nota de acceso temporal:** Los enlaces directos de demostración y el acceso de edición en Google Sheets permanecerán abiertos únicamente durante unos días para fines de evaluación y prueba; posteriormente serán restringidos.
