#!/usr/bin/env bash
# Outside Judge Deterministic Verification Harness for DuckMap 3D
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -n "${PYTHON:-}" ]; then
  PY="$PYTHON"
elif [ -x "$ROOT_DIR/.venv/bin/python" ]; then
  PY="$ROOT_DIR/.venv/bin/python"
else
  PY="$(command -v python3)"
fi

echo "============================================================"
echo "  OUTSIDE JUDGE: DuckMap 3D Verification Harness"
echo "============================================================"

echo "[1/4] Python bytecode compilation check ($PY)..."
"$PY" -m compileall -q "$ROOT_DIR/duckmap" "$ROOT_DIR/tests"
echo "  PASS: All Python modules compile cleanly."

echo "[2/4] JavaScript syntax check (node --check)..."
if command -v node >/dev/null 2>&1; then
  node --check "$ROOT_DIR/web/duckmap.js"
  echo "  PASS: duckmap.js syntax valid."
else
  echo "  SKIP: node not found in PATH."
fi

echo "[3/4] Running deterministic pytest suite..."
PYTHONPATH="$ROOT_DIR" "$PY" -m pytest "$ROOT_DIR/tests" -v

echo "[4/4] Outside Judge Verdict: 100% PASS"
echo "============================================================"
