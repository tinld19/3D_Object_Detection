"""Run a trained model on one KITTI image and draw the predicted 3D cuboids.
    python scripts/infer.py --checkpoint runs/fusion-gated/best.pt \
        --image ../data/data_object_image_2/training/image_2/000010.png \
        --calib ../data/data_object_calib/training/calib/000010.txt --score-thr 0.3
"""
import _bootstrap  # noqa: F401
import argparse
from pathlib import Path

from depth_rfdetr.constants import TARGET_CLASSES
from depth_rfdetr.engine import build_model_from_checkpoint, predict_image
from depth_rfdetr.engine.visualize import depth_heatmap, draw_detections
from depth_rfdetr.utils import select_device


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--image", type=Path, required=True)
    p.add_argument("--calib", type=Path, required=True, help="KITTI calib file containing P2")
    p.add_argument("--score-thr", type=float, default=0.3)
    p.add_argument("--nms-iou", type=float)
    p.add_argument("--device")
    p.add_argument("--output", type=Path, help="default: <checkpoint dir>/infer_<image stem>.png")
    p.add_argument("--no-2d", action="store_true", help="do not draw the 2D boxes")
    p.add_argument("--depth-map", action="store_true", help="also save the predicted depth map overlay")
    args = p.parse_args()

    device = select_device(args.device)
    model, cfg = build_model_from_checkpoint(args.checkpoint, device)
    res = predict_image(model, cfg, args.image, args.calib, device, args.score_thr, args.nms_iou)
    out = args.output or args.checkpoint.parent / f"infer_{args.image.stem}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    draw_detections(res["image"], res["detections"], res["p2"], res["scale"], draw_2d=not args.no_2d).save(out)

    print(f"{len(res['detections'])} detections (score >= {args.score_thr}) -> {out}")
    for d in res["detections"]:
        h, w, l, x, y, z, ry = d["box"]
        print(f"  {TARGET_CLASSES[d['class']]:<10} score={d['score']:.2f} dims(h,w,l)=({h:.2f},{w:.2f},{l:.2f}) "
              f"loc(x,y,z)=({x:.2f},{y:.2f},{z:.2f}) ry={ry:.2f}")
    if args.depth_map:
        if res["depth_map"] is None:
            print("model has no depth branch (fusion=none); no depth map saved")
        else:
            from PIL import Image
            heat = depth_heatmap(res["depth_map"], res["image"].size, cfg.data.depth_min, cfg.data.depth_max)
            path = out.with_name(out.stem + "_depth.png")
            Image.blend(res["image"].convert("RGB"), heat, 0.5).save(path)
            print(f"depth map -> {path}")


if __name__ == "__main__":
    main()
