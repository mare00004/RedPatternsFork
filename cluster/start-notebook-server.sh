#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "Usage: $0 [--port PORT] SWEEP_DIR [MARIMO_IMAGE_TAG]" >&2
    exit 2
}
positionals=()
while (( $# )); do
    case $1 in
        --port)
            [[ -n ${2:-} ]] || usage
            RP_WORKER_PORT=$2
            RP_SUBMIT_PORT=$2
            RP_LOCAL_PORT=$2
            shift 2 ;;
        --) shift; positionals+=("$@"); break ;;
        -*) usage ;;
        *) positionals+=("$1"); shift ;;
    esac
done
set -- "${positionals[@]}"
(( $# >= 1 && $# <= 2 )) || usage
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
RP_SESSION_DIR=$(mktemp -d "$RP_SWEEP/logs/marimo.XXXXXXXX")
export RP_PROJECT_DIR RP_SWEEP RP_SESSION_DIR RP_WORKER_PORT
cd -- "$RP_SESSION_DIR"
echo "Session logs: $RP_SESSION_DIR"
sweep_name=${RP_SWEEP##*/}
batch_name="marimo-${sweep_name//[^a-zA-Z0-9_.-]/_}-${RP_SESSION_DIR##*.}"
echo "Notebook job tag: $batch_name"
echo "Find it on the submit node: condor_q -nobatch -constraint 'JobBatchName == \"$batch_name\"'"

# Finish the submission on Ctrl-C so we get the exact ID to remove.
interrupted=false
trap 'interrupted=true' INT
submission=$(trap '' INT; exec condor_submit -terse -batch-name "$batch_name" "IMAGE_TAG=$image_tag" "MEMORY_GB=$memory_gb" \
    "WORKER_SCRIPT=$script_dir/run-marimo.sh" "$script_dir/marimo.submit")
# A one-job terse result can be "123.0" or "123.0 - 123.0".
read -r job_id remainder <<< "$submission"
if [[ ! $job_id =~ ^[0-9]+\.[0-9]+$ || ( -n $remainder && $remainder != "- $job_id" ) ]]; then
    echo "Unexpected condor_submit job ID: $submission" >&2
    exit 1
fi
echo "Job $job_id submitted. To end the session: condor_rm $job_id"
tunnel_pid=
stop_notebook() {
    trap '' INT
    if [[ -n $tunnel_pid ]]; then
        kill -TERM -- "-$tunnel_pid" 2>/dev/null || true
    fi
    echo "Stopping $batch_name (job $job_id)..."
    if ! condor_rm "$job_id"; then
        echo "Removal failed for $batch_name. Retry on the submit node: condor_rm $job_id" >&2
        exit 1
    fi
    exit 130
}
if [[ $interrupted == true ]]; then stop_notebook; fi
echo "Check status: condor_q $job_id"
forward="ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:$submit_port:127.0.0.1:$RP_WORKER_PORT"
echo "To reconnect to this job later from the submit node:"
printf '  condor_ssh_to_job -auto-retry -ssh "%s" %s\n' "$forward" "$job_id"
submit_host=${RP_SSH_HOST:-$(id -un)@$(hostname -f)}
echo "On your laptop, use your existing forward or run:"
printf '  ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:%s:127.0.0.1:%s %q\n' "$local_port" "$submit_port" "$submit_host"
echo "Once Marimo starts, open http://127.0.0.1:$local_port on your laptop."
echo "Opening the tunnel to job $job_id. Press Ctrl-C here to stop the notebook."
# Give the tunnel its own process group so cleanup also closes its ssh child.
set -m
condor_ssh_to_job -auto-retry -ssh "$forward" "$job_id" </dev/null &
tunnel_pid=$!
trap stop_notebook INT
if [[ $interrupted == true ]]; then stop_notebook; fi
wait "$tunnel_pid"
