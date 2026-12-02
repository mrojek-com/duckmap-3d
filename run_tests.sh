#!/usr/bin/env bash
# Outside Judge Deterministic Verification Harness for EpipolarWorld3D
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="$ROOT_DIR/.venv/bin/python"

echo "============================================================"
echo "  OUTSIDE JUDGE: EpipolarWorld3D Verification Harness"
echo "============================================================"

echo "[1/4] Python bytecode compilation check..."
"$PY" -m compileall -q "$ROOT_DIR/epipolar_world" "$ROOT_DIR/duckmap" "$ROOT_DIR/tests"
echo "  PASS: All Python modules compile cleanly."

echo "[2/4] JavaScript syntax check (node --check)..."
for jsf in "$ROOT_DIR/web/app.js" "$ROOT_DIR/web/duckmap.js"; do
  if [ -f "$jsf" ]; then
    node --check "$jsf"
    echo "  PASS: $(basename "$jsf") syntax valid."
  fi
done

echo "[3/4] Running deterministic pytest suite (T01 - T08)..."
PYTHONPATH="$ROOT_DIR" "$PY" -m pytest "$ROOT_DIR/tests" -v

echo "[4/4] Outside Judge Verdict: 100% PASS"
echo "============================================================"
