"""Reseteo completo de fabrica para dejar el sistema limpio y listo para `run-all`.

Que hace:
  1. Restaura `data/raw/leads_ficticios.csv` y `data/raw/gasto_por_canal.csv` desde los originales en la raiz.
  2. Elimina respaldos temporales en `data/raw/` (`*.bak.csv`, `*.tmp.csv`), conservando los CSVs de demo.
  3. Borra todos los archivos generados en:
     - `data/processed/`
     - `data/outputs/` (incluyendo `audit_log.csv`, `cola_matutina.csv` y `data/outputs/historico/`)
     - `artifacts/` (modelos, perfil de referencia y reporte de drift)
  4. Opcionalmente ejecuta `clivi-prioritizer run-all` al terminar (`--run-all`).

Uso:
  uv run python scripts/reset_sistema.py
  uv run python scripts/reset_sistema.py --run-all
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent


def _delete_files_in_dir(target_dir: Path) -> int:
    if not target_dir.exists():
        return 0
    removed = 0
    for item in target_dir.rglob("*"):
        if item.is_file():
            item.unlink()
            removed += 1
    return removed


def reset_all() -> None:
    raw_dir = ROOT_DIR / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    # 1. Restaurar archivos maestros originales desde la raiz
    for filename in ("leads_ficticios.csv", "gasto_por_canal.csv"):
        src = ROOT_DIR / filename
        dst = raw_dir / filename
        if not src.exists():
            raise FileNotFoundError(f"No se encontro el respaldo original en raiz: {src}")
        shutil.copy2(src, dst)
        print(f"[OK] Restaurado: {dst.relative_to(ROOT_DIR)}")

    # 2. Borrar temporales (*.bak.csv, *.tmp.csv) en data/raw/
    raw_removed = 0
    for pattern in ("*.bak.csv", "*.tmp.csv"):
        for tmp_file in raw_dir.glob(pattern):
            tmp_file.unlink()
            raw_removed += 1
    if raw_removed:
        print(f"[OK] Eliminados {raw_removed} respaldo(s) temporal(es) en data/raw/")

    # 3. Vaciar processed, outputs (incluido historico y audit_log) y artifacts
    for rel in ("data/processed", "data/outputs", "artifacts"):
        folder = ROOT_DIR / rel
        count = _delete_files_in_dir(folder)
        print(f"[OK] Limpiado {rel}/ ({count} archivo(s) eliminado(s))")

    print("\nSistema en estado limpio de fabrica. Listo para ejecutar:")
    print("  uv run clivi-prioritizer run-all")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Limpia todos los artefactos, colas y logs, y restaura los CSVs originales."
    )
    parser.add_argument(
        "--run-all",
        action="store_true",
        help="Ejecuta `uv run clivi-prioritizer run-all` automaticamente despues del reset.",
    )
    args = parser.parse_args()

    reset_all()

    if args.run_all:
        print("\n[RUN-ALL] Reconstruyendo pipeline completo...")
        cmd = [sys.executable, "-m", "clivi_prioritizer.cli", "run-all"]
        res = subprocess.run(cmd, cwd=ROOT_DIR)
        return res.returncode

    return 0


if __name__ == "__main__":
    sys.exit(main())
