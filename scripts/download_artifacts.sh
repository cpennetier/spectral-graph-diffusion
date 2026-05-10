#!/usr/bin/env bash
# download_artifacts.sh — pull the training artifacts (run dir +
# checkpoints) from a GCP VM down to ./artifacts/<run-id>/ on the
# laptop. Run from the laptop after training completes.
#
# Usage:
#   ./scripts/download_artifacts.sh <vm-name> <run-id> [zone]
#
# Example:
#   ./scripts/download_artifacts.sh sgd-train 2c_prod_20260504_023400
#
# Defaults: zone=us-central1-a.
set -euo pipefail

VM="${1:-}"
RUN_ID="${2:-}"
if [ -z "$VM" ] || [ -z "$RUN_ID" ]; then
  echo "usage: $0 <vm-name> <run-id> [zone]" >&2
  echo "  e.g. $0 sgd-train 2c_prod_20260504_023400" >&2
  exit 2
fi
ZONE="${3:-us-central1-a}"

if ! command -v gcloud >/dev/null 2>&1; then
  echo "error: gcloud is required but not installed." >&2
  echo "       https://cloud.google.com/sdk/docs/install" >&2
  exit 1
fi

LOCAL_DIR="./artifacts/$RUN_ID"
mkdir -p "$LOCAL_DIR"

echo "==> downloading runs/$RUN_ID/ to $LOCAL_DIR/"
# scp --recurse handles the entire run dir including the
# checkpoints subdirectory written by Phase 2c's train.py
# (run_dir/checkpoints/), so a single transfer covers everything.
gcloud compute scp --recurse \
  "$VM:~/spectral-graph-diffusion/runs/$RUN_ID" \
  "$LOCAL_DIR/" \
  --zone="$ZONE"

echo ""
echo "Artifacts downloaded to $LOCAL_DIR/"
echo "Contents:"
if [ -d "$LOCAL_DIR/$RUN_ID" ]; then
  ls -lah "$LOCAL_DIR/$RUN_ID/" 2>/dev/null || true
  if [ -d "$LOCAL_DIR/$RUN_ID/checkpoints" ]; then
    echo ""
    echo "  checkpoints/:"
    ls -lah "$LOCAL_DIR/$RUN_ID/checkpoints/" 2>/dev/null | head -20 || true
  fi
fi

echo ""
echo "Next: stop the VM to avoid further charges."
echo "  gcloud compute instances stop $VM --zone=$ZONE"
