#!/usr/bin/env bash
set -euo pipefail

: "${RP_SWEEP:?expected a shared sweep directory}"
: "${RP_SESSION_DIR:?expected the session log directory}"
: "${RP_PROJECT_DIR:?expected the shared checkout}"
if [[ ! -f "$RP_SWEEP/runs.jsonl" || ! -r "$RP_SWEEP/runs.jsonl" ||
      ! -d "$RP_SWEEP/results" || ! -r "$RP_SWEEP/results" || ! -x "$RP_SWEEP/results" ]]; then
    echo "Worker cannot read runs.jsonl and results/ at $RP_SWEEP. Check the shared mounts." >&2
    exit 1
fi

# HTCondor starts us in writable job scratch. Marimo edit can autosave here.
umask 077
export MPLCONFIGDIR="$PWD/.matplotlib"
export MPLBACKEND=Agg PYTHONUNBUFFERED=1
notebook=analyze_finite_time_stability.py
python="$RP_PROJECT_DIR/.venv/bin/python"
if [[ ! -x "$python" ]]; then
    echo "Worker cannot execute $python. Check that the checkout and its Python interpreter are on shared storage." >&2
    exit 1
fi
if ! "$python" -c 'import altair, marimo, matplotlib, pyarrow; from red_patterns.tables import ridge_growth'; then
    echo "Project imports failed on the worker. Check the shared interpreter and run uv sync --locked in $RP_PROJECT_DIR." >&2
    exit 1
fi
cp "$RP_PROJECT_DIR/analysis/$notebook" .
exec "$python" -m marimo edit "$notebook" --headless --no-sandbox --skip-update-check \
    --no-token --host 127.0.0.1 --port "${RP_WORKER_PORT:-8080}" > "$RP_SESSION_DIR/server.log"
