-- Esquema SQL para persistencia ligera en Supabase (PostgreSQL)
-- Ejecuta este script una sola vez en: Supabase Dashboard -> SQL Editor

CREATE TABLE IF NOT EXISTS public.queue_state (
    lead_id TEXT PRIMARY KEY,
    ranking INTEGER,
    prioridad_tier TEXT,
    en_capacidad_hoy BOOLEAN DEFAULT TRUE,
    estado_cola TEXT DEFAULT 'pendiente',
    asesor_sugerido TEXT,
    atendido_por TEXT,
    atendido_at TEXT,
    telefono TEXT,
    resultado TEXT,
    canal TEXT,
    anuncio_limpio TEXT,
    objetivo TEXT,
    estado TEXT,
    edad_limpia DOUBLE PRECISION,
    plan_de_interes DOUBLE PRECISION,
    fecha_registro_dt TEXT,
    fecha_cola_8am TEXT,
    horas_esperando DOUBLE PRECISION,
    num_registros_previos INTEGER DEFAULT 0,
    prob_conversion DOUBLE PRECISION,
    urgencia_caida_prob DOUBLE PRECISION,
    ingreso_esperado_mxn DOUBLE PRECISION,
    ingreso_en_riesgo_8h_mxn DOUBLE PRECISION,
    ingreso_por_hora_asesor_mxn DOUBLE PRECISION,
    priority_score DOUBLE PRECISION,
    razones_shap TEXT,
    accion_sugerida TEXT,
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS public.daily_reports (
    fecha_corte TEXT PRIMARY KEY,
    closed_at_utc TEXT,
    total_en_cola INTEGER,
    contestaron_hoy INTEGER,
    no_contestaron_hoy INTEGER,
    pendientes_sin_marcar INTEGER,
    resumen_json JSONB,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS public.audit_log (
    id BIGSERIAL PRIMARY KEY,
    timestamp TEXT NOT NULL,
    ip_origen TEXT,
    rol TEXT,
    usuario_enlace TEXT,
    accion TEXT,
    lead_id TEXT,
    asignado_original TEXT,
    es_apoyo_tercero TEXT,
    detalle TEXT,
    created_at TIMESTAMPTZ DEFAULT NOW()
);
