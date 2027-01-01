"""KITTI AP40 (3D/BEV) evaluation of a checkpoint, or a side-by-side comparison of result files.
    python scripts/evaluate.py --checkpoint runs/fusion-gated/best.pt
    python scripts/evaluate.py --compare runs/*/eval.json
    python scripts/evaluate.py --checkpoint runs/x/best.pt --dump-kitti runs/x/kitti_val   # also write KITTI txt results
    python scripts/evaluate.py --from-kitti runs/x/kitti_val --label-dir data/training/label_2 \\
        --split-file kitti_imagesets/val.txt                                               # re-score txt results only
"""
import _bootstrap  # noqa: F401
import argparse
import json
from pathlib import Path

from depth_rfdetr.engine import build_model_from_checkpoint
from depth_rfdetr.evaluation import evaluate_model
from depth_rfdetr.utils import select_device


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--compare", nargs="+", type=Path)
    p.add_argument("--split", default="val")
    p.add_argument("--limit", type=int)
    p.add_argument("--device")
    p.add_argument("--score-thr", type=float, default=0.05)
    p.add_argument("--nms-iou", type=float)
    p.add_argument("--output", type=Path)
    p.add_argument("--matching", choices=["devkit", "legacy"], default="devkit")
    p.add_argument("--dontcare", action="store_true", help="also suppress detections inside DontCare regions")
    p.add_argument("--no-depth-map-ensemble", action="store_true",
                   help="ablation: final depth uses only the regressed and geometric sources")
    p.add_argument("--dump-kitti", type=Path, help="write detections as KITTI result txt files to this directory")
    p.add_argument("--from-kitti", type=Path, help="score an existing KITTI result directory (no model)")
    p.add_argument("--label-dir", type=Path, help="label_2 directory (with --from-kitti)")
    p.add_argument("--split-file", type=Path, help="ImageSets file listing the frames (with --from-kitti)")
    args = p.parse_args()

    if args.compare:
        from depth_rfdetr.evaluation import kitti_metrics
        runs = {path.parent.name: json.loads(path.read_text())["result"] for path in args.compare}
        print(kitti_metrics.format_comparison(runs))
        return
    if args.from_kitti:
        if not (args.label_dir and args.split_file):
            p.error("--from-kitti needs --label-dir and --split-file")
        from depth_rfdetr.data.kitti_io import read_split
        from depth_rfdetr.evaluation import evaluate_kitti_dirs, kitti_metrics
        result = evaluate_kitti_dirs(args.from_kitti, args.label_dir, read_split(args.split_file), args.dontcare)
        print(kitti_metrics.format_table(result, "from-kitti"))
        if args.output:
            args.output.write_text(json.dumps({"result": result}, indent=2))
        return
    if not args.checkpoint:
        p.error("--checkpoint, --compare or --from-kitti is required")
    device = select_device(args.device)
    model, cfg = build_model_from_checkpoint(args.checkpoint, device)
    model.depth_map_in_ensemble = not args.no_depth_map_ensemble
    report = evaluate_model(model, cfg, device, args.split, args.limit, score_thr=args.score_thr,
                            nms_iou=args.nms_iou, matching=args.matching, dontcare=args.dontcare,
                            dump_dir=args.dump_kitti)
    print(report["table"])
    if "depth" in report:
        print("depth:", {k: round(v, 4) for k, v in report["depth"].items()})
    # a separate default file, so the ablation never overwrites the regular result
    out = args.output or args.checkpoint.parent / ("eval_nomap.json" if args.no_depth_map_ensemble else "eval.json")
    out.write_text(json.dumps({"checkpoint": str(args.checkpoint),
                               "depth_map_in_ensemble": model.depth_map_in_ensemble, **report}, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
