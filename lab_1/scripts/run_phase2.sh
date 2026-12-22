#!/usr/bin/env bash
# Phase 2+4 experiment queue: every variant is trained with the same protocol (configs/*.json: select_by=ap,
# eval_every=2, patience=12, min_epochs=20, epochs=100). Run from lab_1/.
#   scripts/run_phase2.sh train [JOBS]   # JOBS runs share the GPU (default 1; the earlier runs used 2 on a 4090)
#   scripts/run_phase2.sh eval           # dump KITTI txt + devkit-style AP for every finished run, then cross-check one
# Seed 42 of every variant goes first so the main table exists early; extra seeds follow.
set -euo pipefail
cd "$(dirname "$0")/.."
RUNS=${RUNS:-runs}
COMMON=(--amp --batch-size 16 --num-workers 4)
FIRST=(baseline_rgb:42 depth_add:42 fusion_concat_conv:42 fusion_gated_res:42 fusion_gated:42 fusion_cross_attn:42)
EXTRA=(baseline_rgb:43 depth_add:43 fusion_concat_conv:43 baseline_rgb:44 depth_add:44 fusion_concat_conv:44)

run_one() {  # variant:seed
  local variant="${1%%:*}" seed="${1##*:}"
  local out="$RUNS/${variant//_/-}-s$seed"
  if [ -f "$out/last.pt" ] && grep -q "Early stopping\|done" "$out/train.log" 2>/dev/null; then echo "skip $out"; return; fi
  mkdir -p "$out"
  local resume=()
  [ -f "$out/last.pt" ] && resume=(--resume "$out/last.pt")
  echo "train $variant seed=$seed -> $out"
  python scripts/train.py --config "configs/$variant.json" --seed "$seed" --output-dir "$out" "${COMMON[@]}" \
      "${resume[@]}" 2>&1 | tee -a "$out/train.log"
}
export -f run_one; export RUNS; export COMMON_STR="${COMMON[*]}"

case "${1:-}" in
  train)
    jobs="${2:-1}"
    printf '%s\n' "${FIRST[@]}" "${EXTRA[@]}" | xargs -P "$jobs" -I{} bash -c 'COMMON=($COMMON_STR); run_one {}'
    ;;
  eval)
    for d in "$RUNS"/*-s4[234]; do
      [ -f "$d/best.pt" ] || continue
      python scripts/evaluate.py --checkpoint "$d/best.pt" --nms-iou 0.5 --dump-kitti "$d/kitti_val" --output "$d/eval_devkit.json"
      python scripts/evaluate.py --checkpoint "$d/best.pt" --nms-iou 0.5 --matching legacy --output "$d/eval_legacy.json"
    done
    first=$(ls -d "$RUNS"/*-s42 | head -1)
    python scripts/run_official_eval.py --pred-dir "$first/kitti_val" --label-dir ../data/training/label_2 \
        --split-file ../kitti_imagesets/val.txt --cross-check
    ;;
  *) echo "usage: $0 train [JOBS] | eval" >&2; exit 2 ;;
esac
