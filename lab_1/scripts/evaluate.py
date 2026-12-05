"""KITTI AP40 (3D/BEV) evaluation of a checkpoint, or a side-by-side comparison of result files.
    python scripts/evaluate.py --checkpoint runs/fusion-gated/best.pt
    python scripts/evaluate.py --compare runs/*/eval.json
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
    args = p.parse_args()

    if args.compare:
        from depth_rfdetr.evaluation import kitti_metrics
        runs = {path.parent.name: json.loads(path.read_text())["result"] for path in args.compare}
        print(kitti_metrics.format_comparison(runs))
        return
    if not args.checkpoint:
        p.error("--checkpoint or --compare is required")
    device = select_device(args.device)
    model, cfg = build_model_from_checkpoint(args.checkpoint, device)
    report = evaluate_model(model, cfg, device, args.split, args.limit, score_thr=args.score_thr,
                            nms_iou=args.nms_iou)
    print(report["table"])
    if "depth" in report:
        print("depth:", {k: round(v, 4) for k, v in report["depth"].items()})
    out = args.output or args.checkpoint.parent / "eval.json"
    out.write_text(json.dumps({"checkpoint": str(args.checkpoint), **report}, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
