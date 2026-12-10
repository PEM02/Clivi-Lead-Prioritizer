"""Lightweight persistence adapter supporting local files and optional Supabase REST sync."""

from __future__ import annotations

import json
import os
from typing import Any
from urllib import error, request

import pandas as pd


class SupabaseSyncClient:
    """Zero-dependency PostgREST client for Supabase (activates only when credentials exist)."""

    def __init__(self, url: str | None = None, api_key: str | None = None) -> None:
        self.url = (url or os.getenv("SUPABASE_URL", "")).strip().rstrip("/")
        self.api_key = (api_key or os.getenv("SUPABASE_KEY", "")).strip()

    @property
    def enabled(self) -> bool:
        return bool(self.url and self.api_key)

    def _headers(self, prefer: str | None = None) -> dict[str, str]:
        headers = {
            "apikey": self.api_key,
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        if prefer:
            headers["Prefer"] = prefer
        return headers

    def upsert_records(
        self,
        table: str,
        records: list[dict[str, Any]],
        *,
        on_conflict: str | None = None,
        timeout: int = 15,
    ) -> bool:
        """Upsert a batch of JSON-serializable records into a Supabase table."""
        if not self.enabled or not records:
            return False

        cleaned = [_sanitize_record(r) for r in records]
        endpoint = f"{self.url}/rest/v1/{table}"
        if on_conflict:
            endpoint = f"{endpoint}?on_conflict={on_conflict}"

        payload = json.dumps(cleaned, ensure_ascii=False).encode("utf-8")
        req = request.Request(
            endpoint,
            data=payload,
            headers=self._headers("resolution=merge-duplicates,return=minimal"),
            method="POST",
        )
        try:
            with request.urlopen(req, timeout=timeout):
                return True
        except (error.URLError, TimeoutError, OSError):
            return False

    def fetch_table(self, table: str, *, limit: int = 2000, timeout: int = 15) -> pd.DataFrame | None:
        """Fetch rows from a Supabase table into a DataFrame; returns None if unavailable."""
        if not self.enabled:
            return None

        endpoint = f"{self.url}/rest/v1/{table}?select=*&limit={limit}"
        req = request.Request(endpoint, headers=self._headers(), method="GET")
        try:
            with request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return pd.DataFrame(data)
        except (error.URLError, TimeoutError, OSError, json.JSONDecodeError):
            return None


def _sanitize_record(record: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in record.items():
        if pd.isna(v) if not isinstance(v, (list, dict)) else False:
            out[k] = None
        elif hasattr(v, "item"):
            out[k] = v.item()
        else:
            out[k] = v
    return out


def get_supabase_client() -> SupabaseSyncClient:
    """Resolve Supabase credentials from environment variables or Streamlit secrets."""
    url = os.getenv("SUPABASE_URL", "").strip()
    key = os.getenv("SUPABASE_KEY", "").strip()
    if not (url and key):
        try:
            import streamlit as st

            url = url or str(st.secrets.get("SUPABASE_URL", "")).strip()
            key = key or str(st.secrets.get("SUPABASE_KEY", "")).strip()
        except Exception:
            pass
    return SupabaseSyncClient(url=url, api_key=key)
