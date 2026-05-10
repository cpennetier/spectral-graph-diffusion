#!/usr/bin/env bash
# status.sh — fetch and pretty-print the current training heartbeat
# from a GCP VM. Run from your laptop. Requires `gcloud` and a
# configured GCP project; reads
# ~/spectral-graph-diffusion/runs/<glob>/heartbeat.json on the VM
# (most-recent by mtime).
#
# Usage:
#   ./scripts/status.sh <vm-name> [zone] [run-glob]
#
# Defaults: zone=us-central1-a, run-glob=runs/2c_prod_*/heartbeat.json
#
# Examples:
#   ./scripts/status.sh sgd-train
#   ./scripts/status.sh sgd-train us-central1-a 'runs/2c_smoke_*/heartbeat.json'
set -euo pipefail

VM="${1:-}"
if [ -z "$VM" ]; then
  echo "usage: $0 <vm-name> [zone] [run-glob]" >&2
  exit 2
fi
ZONE="${2:-us-central1-a}"
RUN_GLOB="${3:-runs/2c_prod_*/heartbeat.json}"

if ! command -v gcloud >/dev/null 2>&1; then
  echo "error: gcloud is required but not installed." >&2
  echo "       https://cloud.google.com/sdk/docs/install" >&2
  exit 1
fi

if ! command -v python3 >/dev/null 2>&1; then
  echo "error: python3 is required but not installed." >&2
  exit 1
fi

# Fetch the most recent heartbeat (by mtime) matching the glob.
RAW=$(gcloud compute ssh "$VM" --zone="$ZONE" \
  --command="cd ~/spectral-graph-diffusion && \
    ls -t $RUN_GLOB 2>/dev/null | head -1 | xargs -I{} cat {}" \
  2>/dev/null || true)

if [ -z "$RAW" ]; then
  echo "No heartbeat found for glob '$RUN_GLOB' on '$VM' in '$ZONE'."
  echo "Has training started? Try: ./scripts/status.sh $VM $ZONE 'runs/*/heartbeat.json'"
  exit 1
fi

python3 - <<PY
import json
raw = """$RAW"""
d = json.loads(raw)
elapsed = int(d.get("elapsed_seconds") or 0)
eta = int(d.get("eta_seconds") or 0)
def fmt(s):
    h, rem = divmod(s, 3600)
    m, _ = divmod(rem, 60)
    return f"{h}h {m:02d}m"
total = max(d.get("total_steps") or 1, 1)
step = d.get("current_step") or 0
print(f"  status:     {d.get('status')}")
print(f"  step:       {step:,} / {total:,} ({step / total * 100:.1f}%)")
print(f"  epoch:      {d.get('current_epoch')} / {d.get('total_epochs')}")
loss = d.get("loss_smoothed_window100")
best = d.get("best_loss")
print(f"  loss:       {loss:.4f}  (best {best:.4f})" if loss is not None and best is not None
      else f"  loss:       {loss}  (best {best})")
tps = d.get("throughput_steps_per_sec")
print(f"  throughput: {tps:.2f} it/s" if tps is not None else "  throughput: —")
print(f"  elapsed:    {fmt(elapsed)}")
print(f"  ETA:        {fmt(eta)}")
print(f"  GPU mem:    {d.get('gpu_memory_used_mb')} MB")
print(f"  GPU util:   {d.get('gpu_utilization_pct')}%")
print(f"  ckpt:       {d.get('last_checkpoint_path')}")
print(f"  updated:    {d.get('updated_at_iso')}")
PY
