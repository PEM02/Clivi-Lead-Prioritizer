"""Lean link-routed operational monitor for Clivi Misión A: Advisor and Coordinator views."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

# Ensure src/ is importable on Streamlit Community Cloud even without an editable pip install
_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import pandas as pd
import streamlit as st

from clivi_prioritizer.config import load_settings
from clivi_prioritizer.etl.cleaner import run_etl
from clivi_prioritizer.model.scorer import (
    close_day,
    reassign_advisor_pending_calls,
    reassign_lead_advisor,
    run_scoring,
    score_incoming_lead,
    start_new_day,
    update_lead_call_status,
)
from clivi_prioritizer.model.trainer import train_pipeline
from clivi_prioritizer.storage import get_supabase_client

st.set_page_config(
    page_title="Clivi | Monitor de Llamadas",
    layout="wide",
)

settings = load_settings()

raw_leads_path = settings.resolve_path(settings.paths.raw_leads)
model_path = settings.resolve_path(settings.paths.model_bundle)
queue_path = settings.resolve_path(settings.paths.morning_queue)
audit_path = settings.resolve_path(settings.paths.audit_log)
history_dir = settings.resolve_path(settings.paths.history_dir)

STATUS_LABELS = {
    "pendiente": "Pendiente",
    "contesto": "Contestó",
    "no_contesto": "No contestó",
}


@st.cache_resource
def _get_audit_cache() -> list[dict[str, Any]]:
    """In-memory IP and action cache hydrated from audit_log.csv."""
    if audit_path.exists():
        try:
            df = pd.read_csv(audit_path).fillna("")
            return df.tail(500).to_dict(orient="records")
        except Exception:
            return []
    return []


def _get_client_ip() -> str:
    """Resolve client IP from reverse-proxy headers or Streamlit context."""
    try:
        forwarded = st.context.headers.get("X-Forwarded-For")
        if forwarded:
            return forwarded.split(",")[0].strip()
    except Exception:
        pass
    try:
        ip = st.context.ip_address
        if ip:
            return str(ip)
    except Exception:
        pass
    return "desconocida"


def _log_audit_event(
    *,
    rol: str,
    usuario: str,
    accion: str,
    lead_id: str = "",
    asignado_original: str = "",
    detalle: str = "",
) -> None:
    """Append event to in-memory IP cache, local audit CSV, and optional Supabase table."""
    cache = _get_audit_cache()
    event = {
        "timestamp": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
        "ip_origen": _get_client_ip(),
        "rol": rol,
        "usuario_enlace": usuario,
        "accion": accion,
        "lead_id": lead_id,
        "asignado_original": asignado_original,
        "es_apoyo_tercero": (
            "Sí" if (asignado_original and usuario != asignado_original and rol == "asesor") else "No"
        ),
        "detalle": detalle,
    }
    cache.append(event)
    if len(cache) > 500:
        del cache[:-500]

    audit_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(cache).to_csv(audit_path, index=False, encoding="utf-8-sig")

    sb = get_supabase_client()
    if sb.enabled:
        sb.upsert_records("audit_log", [event])


@st.cache_resource
def _get_sync_state() -> dict[str, Any]:
    """Shared lock and signature cache so concurrent refreshes only sync once per CSV save."""
    return {
        "lock": threading.Lock(),
        "last_synced_sig": None,
        "last_sync_error": None,
        "last_sheet_check_ts": 0.0,
        "last_sheet_hash": None,
        "last_sheet_sync_at": None,
    }


def _get_google_sheet_csv_url() -> str:
    """Read optional LEADS_SHEET_CSV_URL from Streamlit secrets or environment and normalize to CSV export URL."""
    url = os.environ.get("LEADS_SHEET_CSV_URL", "").strip()
    if not url:
        try:
            url = str(st.secrets.get("LEADS_SHEET_CSV_URL", "")).strip()
        except Exception:
            url = ""
    if not url:
        return ""

    # Already a direct CSV export or published CSV link
    if "output=csv" in url or "format=csv" in url or "tqx=out:csv" in url:
        return url

    # Auto-convert standard Google Sheets URL (/spreadsheets/d/<ID>/edit...) to CSV export
    match = re.search(r"/spreadsheets/d/([a-zA-Z0-9-_]+)", url)
    if match:
        sheet_id = match.group(1)
        gid_match = re.search(r"gid=(\d+)", url)
        if gid_match:
            return f"https://docs.google.com/spreadsheets/d/{sheet_id}/export?format=csv&gid={gid_match.group(1)}"
        # Omit gid when not specified so Google automatically exports the first tab
        return f"https://docs.google.com/spreadsheets/d/{sheet_id}/export?format=csv"
    return url


def _fetch_google_sheet_bytes(url: str) -> bytes:
    """Download CSV bytes from Google Sheets without invalid query params, with gviz fallback."""
    headers = {
        "User-Agent": "CliviLeadPrioritizer/1.0",
        "Cache-Control": "no-cache",
        "Pragma": "no-cache",
    }
    candidate_urls = [url]
    match = re.search(r"/spreadsheets/d/([a-zA-Z0-9-_]+)", url)
    if match and "gviz/tq" not in url:
        sheet_id = match.group(1)
        gid_match = re.search(r"gid=(\d+)", url)
        gviz = f"https://docs.google.com/spreadsheets/d/{sheet_id}/gviz/tq?tqx=out:csv"
        if gid_match:
            gviz += f"&gid={gid_match.group(1)}"
        candidate_urls.append(gviz)

    last_exc: Exception | None = None
    for candidate in candidate_urls:
        try:
            req = urllib.request.Request(candidate, headers=headers)
            with urllib.request.urlopen(req, timeout=12) as resp:
                return resp.read()
        except Exception as exc:
            last_exc = exc
            continue
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("No se pudo descargar la hoja de Google.")


def _sync_google_sheet_if_configured(
    *,
    force: bool = False,
    preserve_today_state: bool = True,
    interval_seconds: float = 30.0,
) -> tuple[bool, str]:
    """Pull live CSV from Google Sheets if LEADS_SHEET_CSV_URL is set and content changed."""
    url = _get_google_sheet_csv_url()
    if not url or not model_path.exists():
        return False, "Google Sheets no configurado."

    state = _get_sync_state()
    now = time.monotonic()
    if not force and (now - state["last_sheet_check_ts"]) < interval_seconds:
        return False, "Sin cambios pendientes."

    with state["lock"]:
        now = time.monotonic()
        if not force and (now - state["last_sheet_check_ts"]) < interval_seconds:
            return False, "Sin cambios pendientes."
        state["last_sheet_check_ts"] = now

        try:
            raw_bytes = _fetch_google_sheet_bytes(url)

            if not raw_bytes or raw_bytes.lstrip()[:15].lower().startswith((b"<!doctype", b"<html")):
                msg = (
                    "Google Sheets devolvió HTML en lugar de CSV. "
                    "Verifica que la hoja esté compartida como 'Cualquiera con el enlace puede ver' "
                    "o publicada en la web como CSV."
                )
                state["last_sync_error"] = msg
                return False, msg

            content_hash = hashlib.sha256(raw_bytes).hexdigest()
            if not force and state["last_sheet_hash"] == content_hash:
                return False, "La hoja de Google no tiene cambios nuevos."

            # Validate required columns before overwriting master CSV
            preview_df = pd.read_csv(io.BytesIO(raw_bytes), nrows=5)
            preview_cols = {str(c).strip().lstrip("\ufeff") for c in preview_df.columns}
            required_cols = {"lead_id", "fecha_registro", "canal", "telefono", "resultado", "plan_de_interes"}
            missing = sorted(required_cols - preview_cols)
            if missing:
                msg = f"A la hoja de Google le faltan columnas obligatorias: {', '.join(missing)}"
                state["last_sync_error"] = msg
                return False, msg

            raw_leads_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_raw = raw_leads_path.with_suffix(".sheet.tmp.csv")
            tmp_raw.write_bytes(raw_bytes)
            tmp_raw.replace(raw_leads_path)

            run_etl(settings)
            score_res = run_scoring(
                settings,
                preserve_today_state=(preserve_today_state and queue_path.exists()),
            )
            raw_stat = raw_leads_path.stat()
            state["last_synced_sig"] = (raw_stat.st_mtime, raw_stat.st_size)
            state["last_sheet_hash"] = content_hash
            state["last_sheet_sync_at"] = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
            state["last_sync_error"] = None
            return True, f"Sincronizado desde Google Sheets ({score_res.queue_size:,} leads en cola)."
        except Exception as exc:
            state["last_sync_error"] = f"Error al leer Google Sheets: {exc}"
            return False, state["last_sync_error"]


def _sync_if_master_csv_updated() -> bool:
    """Auto-run ETL + scoring (preserving today's clicks) if raw master CSV is newer than the queue."""
    if not raw_leads_path.exists() or not model_path.exists():
        return False

    try:
        raw_stat = raw_leads_path.stat()
        raw_sig = (raw_stat.st_mtime, raw_stat.st_size)
        queue_mtime = queue_path.stat().st_mtime if queue_path.exists() else 0.0
    except OSError:
        return False

    if raw_stat.st_mtime <= queue_mtime + 0.5:
        return False

    state = _get_sync_state()
    if state["last_synced_sig"] == raw_sig:
        return False

    with state["lock"]:
        try:
            raw_stat = raw_leads_path.stat()
            raw_sig = (raw_stat.st_mtime, raw_stat.st_size)
            queue_mtime = queue_path.stat().st_mtime if queue_path.exists() else 0.0
            if raw_stat.st_mtime <= queue_mtime + 0.5 or state["last_synced_sig"] == raw_sig:
                return False

            run_etl(settings)
            run_scoring(settings, preserve_today_state=queue_path.exists())
            state["last_synced_sig"] = raw_sig
            state["last_sync_error"] = None
            return True
        except (PermissionError, OSError):
            # File temporarily locked while Excel/CRM is writing; retry cleanly on next 8s tick
            return False
        except Exception as exc:
            state["last_sync_error"] = str(exc)
            return False


def _read_queue_live(path: Path) -> pd.DataFrame:
    _sync_google_sheet_if_configured(force=False, preserve_today_state=True)
    _sync_if_master_csv_updated()
    df = pd.read_csv(path)
    for col, default in [("estado_cola", "pendiente"), ("atendido_por", ""), ("atendido_at", "")]:
        if col not in df.columns:
            df[col] = default
    df["estado_cola"] = (
        df["estado_cola"]
        .fillna("pendiente")
        .astype(str)
        .replace({"atendida": "contesto", "reintento": "no_contesto"})
    )
    df["atendido_por"] = df["atendido_por"].fillna("").astype(str)
    df["atendido_at"] = df["atendido_at"].fillna("").astype(str)
    return df


def _format_wait_label(hours: float) -> str:
    if pd.isna(hours):
        return "Sin dato"
    if hours < 0.5:
        return f"Óptimo · {int(round(hours * 60))} min (SLA <= 30 min)"
    if hours < 2.0:
        return f"Atención pronta · {hours:.1f} h"
    return f"Retraso · {hours:.1f} h esperando"


def _render_audit_section() -> None:
    """IP access and action audit log (exclusively for Coordinator)."""
    st.subheader("Registro de accesos y trazabilidad por IP")
    cache = _get_audit_cache()
    if not cache:
        st.caption("Sin eventos registrados todavía.")
        return

    audit_df = pd.DataFrame(cache).iloc[::-1].reset_index(drop=True)

    c1, c2, c3 = st.columns(3)
    c1.metric("Eventos registrados", f"{len(audit_df):,}")
    c2.metric("IPs activas detectadas", f"{audit_df['ip_origen'].nunique():,}")
    c3.metric(
        "Acciones sobre leads de otro asesor",
        f"{int((audit_df['es_apoyo_tercero'] == 'Sí').sum()):,}",
    )

    ip_summary = (
        audit_df.groupby(["ip_origen", "rol", "usuario_enlace"], as_index=False)
        .agg(
            eventos=("accion", "count"),
            ultimo_acceso=("timestamp", "max"),
        )
        .sort_values("ultimo_acceso", ascending=False)
        .rename(
            columns={
                "ip_origen": "IP de origen",
                "rol": "Rol",
                "usuario_enlace": "Usuario del enlace",
                "eventos": "Eventos",
                "ultimo_acceso": "Último acceso",
            }
        )
    )
    st.markdown("**Resumen por dirección IP**")
    st.dataframe(ip_summary, use_container_width=True, hide_index=True)

    st.markdown("**Bitácora cronológica de acciones**")
    renamed_audit = audit_df.rename(
        columns={
            "timestamp": "Fecha / Hora",
            "ip_origen": "IP de origen",
            "rol": "Rol",
            "usuario_enlace": "Usuario (enlace)",
            "accion": "Acción",
            "lead_id": "Lead ID",
            "asignado_original": "Asesor original",
            "es_apoyo_tercero": "Tercero / Apoyo",
            "detalle": "Detalle",
        }
    )
    st.dataframe(renamed_audit, use_container_width=True, hide_index=True)

    a1, a2, _ = st.columns([1.6, 1.8, 2.6])
    today_tag = pd.Timestamp.now().strftime("%Y-%m-%d")
    a1.download_button(
        label="Descargar bitácora (CSV ligero)",
        data=audit_df.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"audit_ip_{today_tag}.csv",
        mime="text/csv",
        use_container_width=True,
    )
    if a2.button("Archivar y limpiar bitácora del día", use_container_width=True):
        history_dir.mkdir(parents=True, exist_ok=True)
        stamp = pd.Timestamp.now().strftime("%Y-%m-%d_%H%M%S")
        archive_file = history_dir / f"audit_{stamp}.csv"
        audit_df.to_csv(archive_file, index=False, encoding="utf-8-sig")
        cache.clear()
        if audit_path.exists():
            audit_path.unlink()
        st.success(f"Bitácora archivada en `{archive_file.name}` y limpiada correctamente.")
        st.rerun()


def _ensure_bootstrapped() -> None:
    """Auto-initialize ETL, model, and queue on fresh cloud deployments where gitignored artifacts don't exist yet."""
    if model_path.exists() and queue_path.exists():
        return
    if not raw_leads_path.exists():
        return
    state = _get_sync_state()
    with state["lock"]:
        if model_path.exists() and queue_path.exists():
            return
        with st.spinner("Inicializando pipeline de datos, modelo y cola matutina por primera vez..."):
            run_etl(settings)
            if not model_path.exists():
                train_pipeline(settings, model_choice="auto", auto_promote=True)
            if not queue_path.exists():
                run_scoring(settings, preserve_today_state=False)
            raw_stat = raw_leads_path.stat()
            state["last_synced_sig"] = (raw_stat.st_mtime, raw_stat.st_size)


_ensure_bootstrapped()
_sync_if_master_csv_updated()
if not queue_path.exists():
    st.warning("Aún no existe `cola_matutina.csv`. Ejecuta `uv run clivi-prioritizer run-all` primero.")
    st.stop()

_boot_queue = _read_queue_live(queue_path)
_all_advisors = sorted(_boot_queue["asesor_sugerido"].dropna().unique().tolist())

# Strict link-only routing (Advisor and Coordinator only; MLOps lives in CLI + notebook)
qp_rol = str(st.query_params.get("rol", "")).strip().lower()
qp_asesor = str(st.query_params.get("asesor", "")).strip()

resolved_role: str | None = None
resolved_user: str | None = None

if qp_rol == "coordinador":
    resolved_role = "coordinador"
    resolved_user = "Coordinador"
elif qp_asesor in _all_advisors:
    resolved_role = "asesor"
    resolved_user = qp_asesor

if resolved_role is None or resolved_user is None:
    st.title("Clivi — Acceso restringido")
    st.info(
        "El acceso a este monitor se realiza exclusivamente mediante el enlace asignado por el administrador "
        "del sistema."
    )
    st.stop()

session_key = f"logged_{resolved_role}_{resolved_user}"
if not st.session_state.get(session_key):
    _log_audit_event(
        rol=resolved_role,
        usuario=resolved_user,
        accion="acceso_vista",
        detalle=f"Ingreso mediante enlace ({resolved_role})",
    )
    st.session_state[session_key] = True

st.sidebar.title("Clivi — Misión A")
st.sidebar.markdown(f"**Rol:** `{resolved_role.upper()}`  \n**Usuario:** `{resolved_user}`")
auto_refresh = st.sidebar.toggle("Auto-actualizar (8 s)", value=(resolved_role == "asesor"))
if st.sidebar.button("Actualizar ahora"):
    st.cache_data.clear()
    st.rerun()


def _render_advisor_monitor(actor: str) -> None:
    queue_df = _read_queue_live(queue_path)
    last_mod = pd.Timestamp(queue_path.stat().st_mtime, unit="s").strftime("%Y-%m-%d %H:%M:%S")
    advisors = sorted(queue_df["asesor_sugerido"].dropna().unique().tolist())

    st.title(f"Monitor de Llamadas — {actor}")
    st.caption(
        f"Última actualización: {last_mod} · "
        "Vista abierta para consultar y apoyar pendientes de compañeros (toda acción queda registrada a tu usuario)."
    )

    options = ["Todos los asesores", *advisors]
    default_filter_idx = options.index(actor) if actor in options else 0

    col_sel, col_cap, col_prio = st.columns([2, 1.5, 1.5])
    selected_advisor = col_sel.selectbox(
        "Ver llamadas asignadas a:",
        options=options,
        index=default_filter_idx,
        help="Puedes consultar la fila de un compañero si necesita apoyo; al marcar una llamada se registrará tu usuario.",
    )
    solo_cap = col_cap.checkbox("Solo bloque sugerido de hoy", value=True)
    solo_urgentes = col_prio.checkbox("Solo prioridad P1 y P2", value=False)

    st.markdown("#### Avance real del equipo hoy")
    team_cols = st.columns(len(advisors))
    for idx, adv in enumerate(advisors):
        adv_all = queue_df[queue_df["asesor_sugerido"] == adv]
        adv_pend = adv_all[
            (adv_all["estado_cola"] == "pendiente") & (adv_all["en_capacidad_hoy"] == True)  # noqa: E712
        ]
        adv_ans = int(((queue_df["estado_cola"] == "contesto") & (queue_df["atendido_por"] == adv)).sum())
        adv_no = int(((queue_df["estado_cola"] == "no_contesto") & (queue_df["atendido_por"] == adv)).sum())
        team_cols[idx].metric(
            label=adv,
            value=f"{adv_ans + adv_no} llamadas",
            delta=f"{adv_ans} contestó · {adv_no} no contestó · {len(adv_pend)} pend.",
            delta_color="off",
        )

    view_df = queue_df[queue_df["estado_cola"] == "pendiente"].copy()
    if selected_advisor != "Todos los asesores":
        view_df = view_df[view_df["asesor_sugerido"] == selected_advisor]
    if solo_cap:
        view_df = view_df[view_df["en_capacidad_hoy"] == True]  # noqa: E712
    if solo_urgentes:
        view_df = view_df[view_df["prioridad_tier"].isin(["P1 - Crítico", "P2 - Alto"])]

    if view_df.empty:
        st.success("No hay llamadas pendientes con los filtros actuales.")
    else:
        top_lead = view_df.iloc[0]
        orig_advisor = str(top_lead["asesor_sugerido"])
        is_covering = orig_advisor != actor

        st.markdown("---")
        st.subheader("Siguiente llamada recomendada")
        with st.container(border=True):
            h1, h2, h3, h4 = st.columns([1.4, 1.3, 1.4, 1.5])
            h1.markdown(f"**Teléfono:** `{top_lead['telefono']}`  \n**ID:** `{top_lead['lead_id']}`")
            h2.markdown(
                f"**Prioridad:** `{top_lead['prioridad_tier']}`  \n"
                f"**Asignado a:** `{orig_advisor}`"
                + (f" *(apoyo de {actor})*" if is_covering else "")
            )
            h3.markdown(
                f"**Objetivo:** {top_lead['objetivo']}  \n"
                f"**Plan de interés:** ${top_lead['plan_de_interes']:,.0f} MXN"
            )
            h4.markdown(
                f"**Canal:** {top_lead['canal']}  \n"
                f"**Espera:** {_format_wait_label(top_lead['horas_esperando'])}"
            )
            st.markdown(f"**Motivo de prioridad:** {top_lead['razones_shap']}")
            st.markdown(f"**Acción sugerida:** {top_lead['accion_sugerida']}")

            b1, b2, _ = st.columns([1.4, 1.5, 3.4])
            if b1.button(
                "Contestó",
                key=f"ans_{top_lead['lead_id']}",
                type="primary",
                use_container_width=True,
            ):
                update_lead_call_status(str(top_lead["lead_id"]), "contesto", actor, settings)
                _log_audit_event(
                    rol="asesor",
                    usuario=actor,
                    accion="marcar_contesto",
                    lead_id=str(top_lead["lead_id"]),
                    asignado_original=orig_advisor,
                    detalle="Marcada como contestó",
                )
                st.toast(f"{top_lead['lead_id']} marcada como Contestó por {actor}")
                st.rerun()

            if b2.button(
                "No contestó",
                key=f"noans_{top_lead['lead_id']}",
                use_container_width=True,
            ):
                update_lead_call_status(str(top_lead["lead_id"]), "no_contesto", actor, settings)
                _log_audit_event(
                    rol="asesor",
                    usuario=actor,
                    accion="marcar_no_contesto",
                    lead_id=str(top_lead["lead_id"]),
                    asignado_original=orig_advisor,
                    detalle="Marcada como no contestó",
                )
                st.toast(f"{top_lead['lead_id']} marcada como No contestó por {actor}")
                st.rerun()

        st.subheader(f"Lista de siguientes llamadas ({len(view_df):,})")
        display_df = view_df[
            [
                "ranking",
                "prioridad_tier",
                "asesor_sugerido",
                "telefono",
                "lead_id",
                "resultado",
                "canal",
                "objetivo",
                "estado",
                "plan_de_interes",
                "horas_esperando",
                "razones_shap",
                "accion_sugerida",
            ]
        ].rename(
            columns={
                "ranking": "#",
                "prioridad_tier": "Prioridad",
                "asesor_sugerido": "Asesor",
                "telefono": "Teléfono",
                "lead_id": "ID",
                "resultado": "Estatus CRM",
                "canal": "Canal",
                "objetivo": "Objetivo",
                "estado": "Estado",
                "plan_de_interes": "Plan (MXN)",
                "horas_esperando": "Espera (h)",
                "razones_shap": "Motivo de prioridad",
                "accion_sugerida": "Acción sugerida",
            }
        )
        st.dataframe(display_df, use_container_width=True, hide_index=True)

        st.download_button(
            label="Descargar lista (CSV)",
            data=display_df.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"llamadas_{selected_advisor.lower().replace(' ', '_')}.csv",
            mime="text/csv",
        )

    handled_df = queue_df[queue_df["estado_cola"].isin(["contesto", "no_contesto"])].copy()
    with st.expander(f"Llamadas marcadas hoy ({len(handled_df):,})", expanded=False):
        if handled_df.empty:
            st.caption("Todavía no se han marcado llamadas hoy.")
        else:
            shown_handled = handled_df.copy()
            shown_handled["estado_cola"] = shown_handled["estado_cola"].map(STATUS_LABELS)
            st.dataframe(
                shown_handled[
                    [
                        "lead_id",
                        "telefono",
                        "estado_cola",
                        "asesor_sugerido",
                        "atendido_por",
                        "atendido_at",
                        "canal",
                        "plan_de_interes",
                    ]
                ].rename(
                    columns={
                        "lead_id": "ID",
                        "telefono": "Teléfono",
                        "estado_cola": "Resultado llamada",
                        "asesor_sugerido": "Asignado original",
                        "atendido_por": "Marcado por",
                        "atendido_at": "Hora",
                        "canal": "Canal",
                        "plan_de_interes": "Plan (MXN)",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )
            u1, u2 = st.columns([2, 1])
            lead_undo = u1.selectbox(
                "Regresar una llamada a pendientes:",
                options=handled_df["lead_id"].astype(str).tolist(),
                key="undo_select",
            )
            if u2.button("Regresar a pendientes", use_container_width=True):
                orig = str(
                    handled_df.loc[handled_df["lead_id"].astype(str) == lead_undo, "asesor_sugerido"].iloc[0]
                )
                update_lead_call_status(lead_undo, "pendiente", actor, settings)
                _log_audit_event(
                    rol="asesor",
                    usuario=actor,
                    accion="deshacer_pendiente",
                    lead_id=lead_undo,
                    asignado_original=orig,
                    detalle="Regresado manualmente a pendientes",
                )
                st.toast(f"{lead_undo} regresó a pendientes")
                st.rerun()


def _render_coordinator_view() -> None:
    queue_df = _read_queue_live(queue_path)

    st.title("Panel de Coordinación Comercial")
    st.caption("Carga de CSV del CRM · Supervisión de llamadas reales · Cierre diario · Trazabilidad por IP")

    sync_err = _get_sync_state().get("last_sync_error")
    if sync_err:
        st.warning(f"Aviso de sincronización automática del CSV maestro: {sync_err}")
    anomalies_path = settings.resolve_path(settings.paths.anomalies_leads)
    if anomalies_path.exists():
        try:
            anom_df = pd.read_parquet(anomalies_path)
            rejected = anom_df[
                anom_df.get("anom_fecha_invalida", False) | anom_df.get("anom_resultado_invalido", False)
            ]
            if not rejected.empty:
                ids_preview = ", ".join(rejected["lead_id"].astype(str).head(5).tolist())
                st.warning(
                    f"Se aislaron {len(rejected)} fila(s) del CSV maestro por fecha o estatus inválido "
                    f"({ids_preview}) sin afectar la cola de los asesores."
                )
        except Exception:
            pass

    with st.expander("Cargar CSV del CRM (mañana / actualización del día)", expanded=False):
        sheet_url = _get_google_sheet_csv_url()
        if sheet_url:
            last_gs = _get_sync_state().get("last_sheet_sync_at") or "pendiente"
            gs1, gs2 = st.columns([2.2, 1.2])
            gs1.caption(f"Google Sheets conectado (auto-sync cada 30 s) · Última sincronización: `{last_gs}`")
            if gs2.button("Sincronizar Google Sheets ahora", use_container_width=True):
                updated, msg = _sync_google_sheet_if_configured(force=True, preserve_today_state=True)
                if updated:
                    _log_audit_event(
                        rol="coordinador",
                        usuario="Coordinador",
                        accion="sync_google_sheets",
                        detalle=msg,
                    )
                    st.success(msg)
                    st.rerun()
                else:
                    st.info(msg)
            st.divider()
        else:
            st.caption(
                "Tip nube: configura `LEADS_SHEET_CSV_URL` en Streamlit Secrets para sincronizar "
                "automáticamente desde una hoja de Google Sheets cada 30 s."
            )

        modo_carga = st.radio(
            "Modo de carga",
            [
                "Agregar a la base actual (conserva avance de llamadas de hoy)",
                "Reemplazar base completa (inicia nueva jornada desde cero)",
            ],
            horizontal=True,
        )
        uploaded = st.file_uploader("Selecciona un archivo CSV de leads", type=["csv"])
        if uploaded is not None and st.button("Procesar CSV y actualizar cola", type="primary"):
            raw_path = settings.resolve_path(settings.paths.raw_leads)
            new_df = pd.read_csv(uploaded)
            new_df.columns = [str(c).strip().lstrip("\ufeff") for c in new_df.columns]
            new_df = new_df.loc[:, ~new_df.columns.str.match(r"^Unnamed:\s*\d+$")].dropna(how="all")
            required_cols = {"lead_id", "fecha_registro", "canal", "telefono", "resultado", "plan_de_interes"}
            missing_cols = sorted(required_cols - set(new_df.columns))
            if missing_cols:
                st.error(f"El CSV no tiene las columnas obligatorias: {', '.join(missing_cols)}")
            else:
                if raw_path.exists():
                    backup_path = raw_path.with_suffix(".bak.csv")
                    backup_path.write_bytes(raw_path.read_bytes())

                preserve_state = modo_carga.startswith("Agregar")
                if preserve_state and raw_path.exists():
                    base_df = pd.read_csv(raw_path)
                    base_df.columns = [str(c).strip().lstrip("\ufeff") for c in base_df.columns]
                    base_df = base_df.loc[:, ~base_df.columns.str.match(r"^Unnamed:\s*\d+$")].dropna(how="all")
                    merged_raw = (
                        pd.concat([base_df, new_df], ignore_index=True)
                        .drop_duplicates(subset=["lead_id"], keep="last")
                    )
                    merged_raw.to_csv(raw_path, index=False)
                    detail_msg = (
                        f"Agregados {len(new_df)} leads (total base: {len(merged_raw)}; avance preservado)"
                    )
                else:
                    new_df.to_csv(raw_path, index=False)
                    detail_msg = f"Base reemplazada con {len(new_df)} leads (jornada reiniciada)"

                run_etl(settings)
                run_scoring(settings, preserve_today_state=preserve_state)
                _log_audit_event(
                    rol="coordinador",
                    usuario="Coordinador",
                    accion="carga_csv",
                    detalle=detail_msg,
                )
                st.cache_data.clear()
                st.success(f"Cola actualizada correctamente. {detail_msg}.")
                st.rerun()

    with st.expander("Ingresar solicitud individual en tiempo real", expanded=False):
        with st.form("live_lead_form", clear_on_submit=True):
            c1, c2, c3, c4 = st.columns(4)
            canal_in = c1.selectbox("Canal", ["Google", "Meta", "Referido", "Organico", "TikTok"])
            plan_in = c2.selectbox("Plan de interés (MXN)", [2499.0, 1599.0, 1299.0])
            objetivo_in = c3.selectbox("Objetivo", ["control de peso", "diabetes tipo 2"])
            estado_in = c4.selectbox(
                "Estado",
                ["CDMX", "Estado de Mexico", "Jalisco", "Nuevo Leon", "Puebla", "Queretaro", "Guanajuato"],
            )

            c5, c6, c7, c8 = st.columns(4)
            edad_in = c5.number_input("Edad", min_value=18, max_value=95, value=40)
            tel_in = c6.text_input("Teléfono", value="55-99100001")
            anuncio_in = c7.text_input(
                "Anuncio",
                value="Busqueda marca" if canal_in == "Google" else "Imagen plan mensual",
            )
            espera_in = c8.number_input("Horas esperando", min_value=0.0, max_value=72.0, value=0.0, step=0.25)

            if st.form_submit_button("Puntuar y asignar ahora", type="primary"):
                res = score_incoming_lead(
                    {
                        "canal": canal_in,
                        "plan_de_interes": plan_in,
                        "objetivo": objetivo_in,
                        "estado": estado_in,
                        "edad": edad_in,
                        "telefono": tel_in,
                        "anuncio": anuncio_in,
                        "horas_espera": espera_in,
                    },
                    settings,
                    append_to_queue=True,
                )
                _log_audit_event(
                    rol="coordinador",
                    usuario="Coordinador",
                    accion="ingesta_lead_vivo",
                    lead_id=str(res["lead_id"]),
                    asignado_original=str(res["asesor_sugerido"]),
                    detalle=f"{canal_in} | Ranking #{res['ranking']} ({res['prioridad_tier']})",
                )
                st.success(
                    f"Lead {res['lead_id']} asignado a {res['asesor_sugerido']} en posición #{res['ranking']} "
                    f"({res['prioridad_tier']})."
                )
                queue_df = _read_queue_live(queue_path)

    tab_queue, tab_cycle, tab_audit = st.tabs(
        ["Cola del Equipo", "Corte del Día y Reinicio", "Auditoría y Accesos (IP)"]
    )

    with tab_queue:
        c1, c2, c3, c4 = st.columns(4)
        pend_cap = queue_df[(queue_df["estado_cola"] == "pendiente") & (queue_df["en_capacidad_hoy"] == True)]  # noqa: E712
        c1.metric("Leads en cola total", f"{len(queue_df):,}")
        c2.metric("Pendientes bloque hoy", f"{len(pend_cap):,}")
        c3.metric("Contestó hoy", f"{int((queue_df['estado_cola'] == 'contesto').sum()):,}")
        c4.metric("No contestó hoy", f"{int((queue_df['estado_cola'] == 'no_contesto').sum()):,}")

        with st.expander("Reasignar llamadas entre asesores", expanded=False):
            advisors_avail = sorted(
                a for a in queue_df["asesor_sugerido"].dropna().astype(str).unique().tolist() if a.strip() != ""
            )
            pending_rows = queue_df[queue_df["estado_cola"] == "pendiente"].copy()
            r_col1, r_col2 = st.columns(2)

            with r_col1:
                st.markdown("**1. Mover una llamada específica**")
                if pending_rows.empty:
                    st.caption("No hay llamadas pendientes para reasignar.")
                else:
                    lead_options = pending_rows["lead_id"].astype(str).tolist()
                    lead_labels = {
                        str(r["lead_id"]): (
                            f"#{int(r['ranking'])} · {r['lead_id']} · {r['asesor_sugerido']} · "
                            f"{r['prioridad_tier']} · {r['telefono']}"
                        )
                        for _, r in pending_rows.iterrows()
                    }
                    sel_lead = st.selectbox(
                        "Llamada pendiente",
                        options=lead_options,
                        format_func=lambda lid: lead_labels[lid],
                        key="coord_reassign_lead",
                    )
                    cur_adv = str(
                        pending_rows.loc[pending_rows["lead_id"].astype(str) == sel_lead, "asesor_sugerido"].iloc[0]
                    )
                    dest_options = [a for a in advisors_avail if a != cur_adv]
                    dest_adv = st.selectbox(
                        "Nuevo asesor asignado",
                        options=dest_options if dest_options else advisors_avail,
                        key="coord_reassign_dest",
                    )
                    if st.button("Reasignar llamada", type="primary", use_container_width=True):
                        res_r = reassign_lead_advisor(sel_lead, dest_adv, settings)
                        _log_audit_event(
                            rol="coordinador",
                            usuario="Coordinador",
                            accion="reasignar_asesor",
                            lead_id=sel_lead,
                            asignado_original=res_r["old_advisor"],
                            detalle=f"Reasignado de {res_r['old_advisor']} a {res_r['new_advisor']}",
                        )
                        st.success(
                            f"Lead {sel_lead} reasignado de {res_r['old_advisor']} a {res_r['new_advisor']}."
                        )
                        st.rerun()

            with r_col2:
                st.markdown("**2. Redistribuir pendientes de un asesor (ej. ausencia)**")
                if len(advisors_avail) < 2:
                    st.caption("Se necesitan al menos 2 asesores para redistribuir carga.")
                else:
                    src_adv = st.selectbox(
                        "Asesor origen",
                        options=advisors_avail,
                        key="coord_bulk_src",
                    )
                    bulk_targets = ["Distribuir equitativamente entre el resto"] + [
                        a for a in advisors_avail if a != src_adv
                    ]
                    bulk_dest = st.selectbox(
                        "Destino de los pendientes",
                        options=bulk_targets,
                        key="coord_bulk_dest",
                    )
                    only_cap_bulk = st.checkbox(
                        "Mover solo el bloque sugerido de hoy",
                        value=True,
                        key="coord_bulk_cap",
                    )
                    if st.button("Reasignar pendientes del asesor", use_container_width=True):
                        target_arg = None if bulk_dest.startswith("Distribuir") else bulk_dest
                        res_b = reassign_advisor_pending_calls(
                            src_adv,
                            target_arg,
                            settings,
                            only_today_capacity=only_cap_bulk,
                        )
                        if res_b["moved_count"] == 0:
                            st.info(f"{src_adv} no tiene llamadas pendientes en el bloque seleccionado.")
                        else:
                            dist_txt = ", ".join(f"{k}: {v}" for k, v in res_b["distribution"].items())
                            _log_audit_event(
                                rol="coordinador",
                                usuario="Coordinador",
                                accion="reasignar_carga_asesor",
                                asignado_original=src_adv,
                                detalle=f"Movidas {res_b['moved_count']} llamadas ({dist_txt})",
                            )
                            st.success(
                                f"Se reasignaron {res_b['moved_count']} llamadas de {src_adv} ({dist_txt})."
                            )
                            st.rerun()

        f1, f2, f3, f4 = st.columns(4)
        asesor_sel = f1.multiselect("Asesor asignado", sorted(queue_df["asesor_sugerido"].unique()))
        tier_sel = f2.multiselect("Prioridad", sorted(queue_df["prioridad_tier"].unique()))
        canal_sel = f3.multiselect("Canal", sorted(queue_df["canal"].unique()))
        solo_cap_coord = f4.checkbox("Solo bloque sugerido de hoy", value=True)

        filtered = queue_df.copy()
        if asesor_sel:
            filtered = filtered[filtered["asesor_sugerido"].isin(asesor_sel)]
        if tier_sel:
            filtered = filtered[filtered["prioridad_tier"].isin(tier_sel)]
        if canal_sel:
            filtered = filtered[filtered["canal"].isin(canal_sel)]
        if solo_cap_coord:
            filtered = filtered[filtered["en_capacidad_hoy"] == True]  # noqa: E712

        shown = filtered.copy()
        shown["estado_cola"] = shown["estado_cola"].map(STATUS_LABELS)
        st.dataframe(
            shown[
                [
                    "ranking",
                    "estado_cola",
                    "prioridad_tier",
                    "asesor_sugerido",
                    "atendido_por",
                    "lead_id",
                    "telefono",
                    "resultado",
                    "canal",
                    "objetivo",
                    "plan_de_interes",
                    "horas_esperando",
                    "razones_shap",
                    "accion_sugerida",
                ]
            ].rename(
                columns={
                    "ranking": "#",
                    "estado_cola": "Estado hoy",
                    "prioridad_tier": "Prioridad",
                    "asesor_sugerido": "Asesor",
                    "atendido_por": "Marcado por",
                    "lead_id": "ID",
                    "telefono": "Teléfono",
                    "resultado": "Estatus CRM",
                    "canal": "Canal",
                    "objetivo": "Objetivo",
                    "plan_de_interes": "Plan (MXN)",
                    "horas_esperando": "Espera (h)",
                    "razones_shap": "Motivo de prioridad",
                    "accion_sugerida": "Acción sugerida",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

        st.download_button(
            label="Descargar cola filtrada (CSV)",
            data=filtered.to_csv(index=False).encode("utf-8-sig"),
            file_name="cola_equipo_filtrada.csv",
            mime="text/csv",
        )

    with tab_cycle:
        sb_client = get_supabase_client()
        st.subheader("Corte operativo del día y reinicio de jornada")
        st.caption(
            f"Persistencia nube (Supabase): **{'Conectado' if sb_client.enabled else 'Modo local CSV'}** · "
            "Los cortes guardan únicamente conteos reales (contestó / no contestó / pendientes) para cruzar con el CRM."
        )

        cc1, cc2 = st.columns(2)
        with cc1:
            st.markdown("**1. Cierre del día (guardar conteos reales)**")
            st.caption("Archiva el snapshot de la cola y guarda cuántas llamadas contestaron o no por asesor.")
            if st.button("Guardar corte del día", type="primary", use_container_width=True):
                rep = close_day(settings, actor="Coordinador")
                _log_audit_event(
                    rol="coordinador",
                    usuario="Coordinador",
                    accion="cierre_jornada",
                    detalle=(
                        f"Corte {rep['fecha_corte']} | Contestó: {rep['contestaron_hoy']} | "
                        f"No contestó: {rep['no_contestaron_hoy']}"
                    ),
                )
                st.success(
                    f"Corte {rep['fecha_corte']} guardado: {rep['contestaron_hoy']} contestaron, "
                    f"{rep['no_contestaron_hoy']} no contestaron, {rep['pendientes_sin_marcar']} pendientes."
                )

        with cc2:
            st.markdown("**2. Iniciar nueva jornada (08:00 AM)**")
            st.caption("Re-ejecuta ETL con el CSV más reciente (incluyendo leads de la noche) y reinicia el tablero.")
            if st.button("Iniciar nueva jornada", use_container_width=True):
                run_etl(settings)
                res_day = start_new_day(settings)
                _log_audit_event(
                    rol="coordinador",
                    usuario="Coordinador",
                    accion="inicio_jornada",
                    detalle=f"Nueva jornada generada ({res_day.queue_size} leads)",
                )
                st.cache_data.clear()
                st.success(f"Nueva jornada iniciada con {res_day.queue_size:,} leads priorizados.")
                st.rerun()

        st.markdown("---")
        st.markdown("#### Cortes diarios guardados")
        report_files = sorted(history_dir.glob("resumen_*.json"), reverse=True) if history_dir.exists() else []
        if not report_files:
            st.caption("Todavía no se ha guardado ningún corte diario.")
        else:
            rows_rep: list[dict[str, Any]] = []
            latest_report: dict[str, Any] | None = None
            for idx, rpath in enumerate(report_files):
                with rpath.open("r", encoding="utf-8") as fh:
                    rdata = json.load(fh)
                if idx == 0:
                    latest_report = rdata
                rows_rep.append(
                    {
                        "Fecha corte": rdata.get("fecha_corte"),
                        "Contestó": rdata.get("contestaron_hoy", rdata.get("atendidas_hoy", 0)),
                        "No contestó": rdata.get("no_contestaron_hoy", rdata.get("reintentos_hoy", 0)),
                        "Pendientes": rdata.get("pendientes_sin_marcar", rdata.get("pendientes_sin_atender", 0)),
                        "Cerrado por": rdata.get("closed_by"),
                    }
                )
            st.dataframe(pd.DataFrame(rows_rep), use_container_width=True, hide_index=True)

            if latest_report and latest_report.get("por_asesor"):
                st.markdown(f"**Desglose por asesor — último corte ({latest_report['fecha_corte']})**")
                adv_rep = (
                    pd.DataFrame(latest_report["por_asesor"])
                    .T.reset_index()
                    .rename(columns={"index": "Asesor"})
                )
                st.dataframe(adv_rep, use_container_width=True, hide_index=True)

        root_original = settings.resolve_path("leads_ficticios.csv")
        if root_original.exists():
            st.markdown("---")
            with st.expander("Restaurar base de demostración y limpiar caché"):
                clear_audit = st.checkbox("Limpiar también la bitácora de IPs (`audit_log.csv`)", value=False)
                if st.button("Restaurar `leads_ficticios.csv` original y regenerar cola"):
                    raw_path = settings.resolve_path(settings.paths.raw_leads)
                    raw_path.write_bytes(root_original.read_bytes())
                    if clear_audit and audit_path.exists():
                        audit_path.unlink()
                    st.cache_data.clear()
                    st.cache_resource.clear()
                    run_etl(settings)
                    start_new_day(settings)
                    st.success("Base restaurada y cola regenerada desde cero.")
                    st.rerun()

    with tab_audit:
        _render_audit_section()


if resolved_role == "asesor":
    if auto_refresh:

        @st.fragment(run_every=8)
        def _live_advisor_fragment() -> None:
            _render_advisor_monitor(resolved_user)

        _live_advisor_fragment()
    else:
        _render_advisor_monitor(resolved_user)
else:
    _render_coordinator_view()
