#!/usr/bin/env bash
set -euo pipefail

if (( $# < 1 || $# > 2 )); then
    echo "Usage: $0 SWEEP_DIR [MARIMO_IMAGE_TAG]" >&2
    exit 2
fi
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
RP_PROJECT_DIR=$(cd -- "$script_dir/.." && pwd -P)
RP_SWEEP=$(cd -- "$1" && pwd -P)
image_tag=${2:-0.25.2-data}
if [[ ! -x "$RP_PROJECT_DIR/.venv/bin/python" ]]; then
    echo "Missing project Python. In $RP_PROJECT_DIR run: uv sync --locked --managed-python --python 3.12" >&2
    exit 1
fi
if [[ ! -f "$RP_SWEEP/runs.jsonl" || ! -d "$RP_SWEEP/results" ]]; then
    echo "Expected runs.jsonl and results/ in $RP_SWEEP" >&2
    exit 1
fi
if [[ ! $image_tag =~ ^[[:alnum:]_][[:alnum:]_.-]{0,127}$ ]]; then
    echo "Invalid Docker image tag: $image_tag" >&2
    exit 2
fi
RP_WORKER_PORT=${RP_WORKER_PORT:-8080}
submit_port=${RP_SUBMIT_PORT:-3718}
local_port=${RP_LOCAL_PORT:-$submit_port}
memory_gb=${RP_MEMORY_GB:-16}
for port in "$RP_WORKER_PORT" "$submit_port" "$local_port"; do
    if [[ ! $port =~ ^[1-9][0-9]{0,4}$ ]] || (( port > 65535 )); then
        echo "Invalid TCP port: $port" >&2
        exit 2
    fi
done
if [[ ! $memory_gb =~ ^[1-9][0-9]*$ ]]; then
    echo "RP_MEMORY_GB must be a positive integer" >&2
    exit 2
fi

mkdir -p -- "$RP_SWEEP/logs"
# Marimo prints its generated access token here. mktemp creates a private directory.
RP_SESSION_DIR=$(mktemp -d "$RP_SWEEP/logs/marimo.XXXXXXXX")
export RP_PROJECT_DIR RP_SWEEP RP_SESSION_DIR RP_WORKER_PORT
cd -- "$RP_SESSION_DIR"
echo "Session logs: $RP_SESSION_DIR"
submission=$(condor_submit -terse "IMAGE_TAG=$image_tag" "MEMORY_GB=$memory_gb" \
    "WORKER_SCRIPT=$script_dir/run-marimo.sh" "$script_dir/marimo.submit")
# A one-job terse result can be "123.0" or "123.0 - 123.0".
read -r job_id remainder <<< "$submission"
if [[ ! $job_id =~ ^[0-9]+\.[0-9]+$ || ( -n $remainder && $remainder != "- $job_id" ) ]]; then
    echo "Unexpected condor_submit job ID: $submission" >&2
    exit 1
fi
echo "Job $job_id submitted. To end the session: condor_rm $job_id"
echo "Check status: condor_q $job_id"
echo "To forward the worker port, run on the submit node:"
printf '  condor_ssh_to_job -auto-retry -ssh "ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:%s:127.0.0.1:%s" %s\n' \
    "$submit_port" "$RP_WORKER_PORT" "$job_id"
submit_host=${RP_SSH_HOST:-$(id -un)@$(hostname -f)}
echo "On your laptop, use your existing forward or run:"
printf '  ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:%s:127.0.0.1:%s %q\n' "$local_port" "$submit_port" "$submit_host"
echo "Once Marimo starts, open http://127.0.0.1:$local_port and enter the access_token from the submit node:"
printf '  cat %q\n' "$RP_SESSION_DIR/server.log"
