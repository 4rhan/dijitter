#!/usr/bin/env bash
# Closed-loop sim eval of one checkpoint: plain pi0.5 first, then each ACG scale, same seeds (same worlds).
#
#   bash scripts/run_eval.sh                                   # baseline only, 50 episodes
#   SCALES="none 0.5 1 2" bash scripts/run_eval.sh             # baseline + ACG sweep
#   ACG_LAYERS=15-17 SCALES=0.25 bash scripts/run_eval.sh      # ACG on chosen action-expert layers
#   NUM_STEPS=64 ACG_LAYERS=15-17 SCALES="none 1" bash scripts/run_eval.sh   # more denoising steps (see scripts/acg_pi05.py)
#   CKPT=outputs/train/pi05_inhand_lora/checkpoints/006000/pretrained_model N=10 bash scripts/run_eval.sh
#   CKPT=... REPO_ID=abc_easy EVAL_ARGS="--categories can whisk --sides left" bash scripts/run_eval.sh
#   EVAL_ARGS="--save-video" NAME=videos N=10 bash scripts/run_eval.sh   # extra eval_sim.py flags
#   SERVER_ARGS="--rtc-horizon 10" NAME=rtc10 bash scripts/run_eval.sh   # extra serve_pi05.py flags (here RTC,
#     scripts/rtc_pi05.py); NAME must carry them, the run tags do not
#   SCALES="none 1" NAME=vid EVAL_ARGS="--seeds 3 17 --save-video" bash scripts/run_eval.sh   # chosen worlds on video,
#     then: python scripts/side_by_side.py --run baseline=outputs/eval/vid_baseline --run acg=outputs/eval/vid_lambda1_keepprefix --out ...
#
# For each setting: start scripts/serve_pi05.py, wait for it to load, run scripts/eval_sim.py, stop the
# server. Results land in outputs/eval/<NAME>_<setting>/summary.json; the last lines compare them.
set -euo pipefail
cd "$(dirname "$0")/.."

CKPT=${CKPT:-outputs/train/pi05_inhand_lora/checkpoints/last/pretrained_model}
NAME=${NAME:-$(basename "$(dirname "$(readlink -f "$CKPT")")")}  # step number of the checkpoint
SCALES=${SCALES:-none}
N=${N:-50}
EVAL_ARGS=${EVAL_ARGS:-}
SERVER_ARGS=${SERVER_ARGS:-}
ACG_LAYERS=${ACG_LAYERS:-half}  # action-expert layers ACG perturbs (see scripts/acg_pi05.py)
NUM_STEPS=${NUM_STEPS:-}  # denoising steps; empty = the checkpoint's own (10)
steps=()
if [ -n "$NUM_STEPS" ]; then steps=(--num-steps "$NUM_STEPS"); fi
PORT=${PORT:-8000}
REPO_ID=${REPO_ID:-abc_inhand_transfer}  # the dataset the checkpoint was trained on
export HF_HUB_OFFLINE=1
mkdir -p outputs/eval

SERVER=""
cleanup() { [ -n "$SERVER" ] && kill "$SERVER" 2>/dev/null || true; }
trap cleanup EXIT

for s in $SCALES; do
  if [ "$s" = none ]; then
    tag=${NAME}_baseline; acg=()
  else
    tag=${NAME}_lambda${s}_keepprefix; acg=(--acg-scale "$s" --acg-layers "$ACG_LAYERS")
    [ "$ACG_LAYERS" = half ] || tag=${tag}_L$ACG_LAYERS
  fi
  if [ -n "$NUM_STEPS" ]; then tag=${tag}_steps$NUM_STEPS; fi
  if [ -f "outputs/eval/$tag/summary.json" ]; then echo "== $tag: already done"; continue; fi
  echo "== $tag: serving $CKPT ${acg[*]}"
  # shellcheck disable=SC2086  # SERVER_ARGS is a list of flags
  python scripts/serve_pi05.py --checkpoint "$CKPT" --repo-id "$REPO_ID" --port "$PORT" "${acg[@]}" "${steps[@]}" $SERVER_ARGS \
    > "outputs/eval/$tag.server.log" 2>&1 &
  SERVER=$!
  until grep -q "pi05 server" "outputs/eval/$tag.server.log"; do
    kill -0 "$SERVER" 2>/dev/null || { echo "server died:"; tail -20 "outputs/eval/$tag.server.log"; exit 1; }
    sleep 5
  done
  grep -E "warm-up|GPU memory" "outputs/eval/$tag.server.log"
  # shellcheck disable=SC2086  # EVAL_ARGS is a list of flags
  python scripts/eval_sim.py --port "$PORT" --tag "$tag" --num-episodes "$N" $EVAL_ARGS
  kill "$SERVER"; wait "$SERVER" 2>/dev/null || true; SERVER=""
done

python - "$NAME" <<'EOF'
import json, sys, pathlib
rows = sorted(pathlib.Path("outputs/eval").glob(f"{sys.argv[1]}_*/summary.json"))
print(f"\n{'run':<24}{'success':>9}{'latency ms':>12}{'JerkRMS':>10}{'ATV':>10}{'switch':>9}")
for p in rows:
    s = json.loads(p.read_text())
    print(f"{s['tag']:<24}{s['success_rate']:>9.0%}{s['latency_ms_mean']:>12.0f}{s['jerk_rms']:>10.1f}{s['atv']:>10.5f}{s['switch_jump']:>9.4f}")
EOF
