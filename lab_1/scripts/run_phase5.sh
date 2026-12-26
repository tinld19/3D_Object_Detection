#!/usr/bin/env bash
# Phase 5 ablation (depth-aware decoder), same protocol and run naming as scripts/run_phase2.sh.
#   scripts/run_phase5.sh [JOBS] [SEEDS]     e.g. scripts/run_phase5.sh 2 "42 43 44"
# Evaluate afterwards with: scripts/run_phase2.sh eval   (it picks up every runs/*-s4[234])
set -euo pipefail
cd "$(dirname "$0")/.."
export RUNS=${RUNS:-runs}

run_one() {  # variant:seed
  local variant="${1%%:*}" seed="${1##*:}"
  local out="$RUNS/${variant//_/-}-s$seed"
  if [ -f "$out/last.pt" ] && grep -q "Early stopping\|done" "$out/train.log" 2>/dev/null; then echo "skip $out"; return; fi
  mkdir -p "$out"
  local resume=()
  [ -f "$out/last.pt" ] && resume=(--resume "$out/last.pt")
  echo "train $variant seed=$seed -> $out"
  python scripts/train.py --config "configs/$variant.json" --seed "$seed" --output-dir "$out" \
      --device cuda --amp --batch-size 16 --num-workers 4 ${resume[@]+"${resume[@]}"} 2>&1 | tee -a "$out/train.log"
}
export -f run_one

for seed in ${2:-42}; do
  for variant in phase5_dq phase5_dq_ref phase5_full; do echo "$variant:$seed"; done
done | xargs -P "${1:-1}" -I{} bash -c 'set -o pipefail; run_one {}'
