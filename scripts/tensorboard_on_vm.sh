#!/usr/bin/env bash
# tensorboard_on_vm.sh — start TensorBoard inside a detached tmux
# session on the VM so it survives SSH disconnect.
#
# Usage (run on the VM):
#   ./scripts/tensorboard_on_vm.sh [session-name] [logdir] [port]
#
# Defaults: session=tb, logdir=runs/, port=6006.
#
# View it from anywhere:
#   - GCP console: open the VM, click "SSH", then in the SSH-in-browser
#     tab use "Web preview" with port 6006.
#   - Or from your laptop with gcloud installed:
#       gcloud compute start-iap-tunnel <vm> 6006 \
#         --local-host-port=localhost:6006
#     then open http://localhost:6006 in your browser.
#
# Reattach:    tmux attach -t <session-name>
# Stop:        tmux kill-session -t <session-name>
set -euo pipefail

SESSION="${1:-tb}"
LOGDIR="${2:-runs/}"
PORT="${3:-6006}"

if ! command -v tmux >/dev/null 2>&1; then
  echo "error: tmux is required but not installed." >&2
  echo "       sudo apt-get install -y tmux  (Debian/Ubuntu)" >&2
  exit 1
fi

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "tmux session '$SESSION' already running."
  echo "Reattach with:  tmux attach -t $SESSION"
  exit 0
fi

tmux new-session -d -s "$SESSION" \
  "uv run tensorboard --logdir $LOGDIR --bind_all --port $PORT"

echo "TensorBoard launched in tmux session '$SESSION' on port $PORT."
echo "Reattach with:  tmux attach -t $SESSION"
echo "Stop with:      tmux kill-session -t $SESSION"
