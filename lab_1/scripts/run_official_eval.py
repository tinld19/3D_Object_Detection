"""Score KITTI result txt files with the official KITTI devkit (evaluate_object.cpp, small CLI patch) and, optionally,
cross-check the in-repo evaluator against it. No paths are fixed: everything is passed on the command line.

    python scripts/run_official_eval.py --pred-dir runs/x/kitti_val --label-dir ../data/training/label_2 \\
        --split-file ../kitti_imagesets/val.txt --cross-check

The devkit is downloaded and compiled on first use (tools/kitti_eval/build.sh; needs the Boost headers).
"""
import _bootstrap  # noqa: F401
import argparse
import json
import subprocess
import sys
from pathlib import Path

from depth_rfdetr.data.kitti_io import read_split

TOOLS = Path(__file__).resolve().parents[1] / "tools" / "kitti_eval"
BINARY = TOOLS / "build" / "evaluate_object"
LEVELS = ("easy", "moderate", "hard")
FILES = {"3d": "_detection_3d.txt", "bev": "_detection_ground.txt"}
CLASSES = ("Car", "Pedestrian", "Cyclist")
CAR_THRESHOLDS = (0.7, 0.5)


def ensure_binary() -> None:
    if not BINARY.exists():
        subprocess.run([str(TOOLS / "build.sh")], check=True)


def run_devkit(label_dir: Path, pred_dir: Path, split_file: Path, out_dir: Path, car_iou: float) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run([str(BINARY), str(label_dir), str(pred_dir), str(split_file), str(out_dir), str(car_iou)],
                          capture_output=True, text=True)
    (out_dir / "devkit.log").write_text(proc.stdout + proc.stderr)
    if proc.returncode != 0 or "An error occured" in proc.stdout:
        sys.exit(f"official devkit failed (see {out_dir / 'devkit.log'}):\n{proc.stdout[-1500:]}")


def read_curve(path: Path) -> dict[str, float]:
    """AP40 per difficulty: mean of the 40 precision samples at recall 1/40 .. 1 (recall 0 is dropped), as in R40."""
    rows = [[float(v) for v in line.split()] for line in path.read_text().splitlines() if line.strip()]
    return {name: sum(r[1 + k] for r in rows[1:]) / 40 for k, name in enumerate(LEVELS)}


def collect(out_dir: Path, cls: str) -> dict:
    return {metric: read_curve(out_dir / "plot" / f"{cls.lower()}{suffix}") for metric, suffix in FILES.items()
            if (out_dir / "plot" / f"{cls.lower()}{suffix}").exists()}


def official_result(label_dir: Path, pred_dir: Path, split_file: Path, out_dir: Path) -> dict:
    ensure_binary()
    result = {c: {"3d": {}, "bev": {}} for c in CLASSES}
    for car_iou in CAR_THRESHOLDS:
        run_dir = out_dir / f"car_iou_{car_iou}"
        run_devkit(label_dir, pred_dir, split_file, run_dir, car_iou)
        classes = ("Car", "Pedestrian", "Cyclist") if car_iou == CAR_THRESHOLDS[0] else ("Car",)
        for cls in classes:
            thr = car_iou if cls == "Car" else 0.5
            for metric, curve in collect(run_dir, cls).items():
                result[cls][metric][thr] = curve
    return result


def table(result: dict, title: str) -> str:
    lines = [title, "", "| Class | Metric | IoU | Easy | Moderate | Hard |", "| --- | --- | --- | --- | --- | --- |"]
    for cls, metrics in result.items():
        for metric, thrs in metrics.items():
            for thr, curve in thrs.items():
                lines.append(f"| {cls} | {metric} | {thr} | " + " | ".join(f"{100 * curve[l]:.2f}" for l in LEVELS) + " |")
    return "\n".join(lines)


def compare(official: dict, repo: dict) -> float:
    worst = 0.0
    lines = ["| Class | Metric | IoU | Level | Official | Repo | Diff |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for cls, metrics in official.items():
        for metric, thrs in metrics.items():
            for thr, curve in thrs.items():
                for level in LEVELS:
                    a, b = 100 * curve[level], 100 * repo[cls][metric][thr][level]
                    diff = abs(a - b) if b == b else float("nan")
                    worst = max(worst, diff) if diff == diff else worst
                    lines.append(f"| {cls} | {metric} | {thr} | {level} | {a:.2f} | {b:.2f} | {a - b:+.3f} |")
    print("\n".join(lines))
    return worst


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pred-dir", type=Path, required=True)
    p.add_argument("--label-dir", type=Path, required=True)
    p.add_argument("--split-file", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, help="default: <pred-dir>/../official_eval")
    p.add_argument("--cross-check", action="store_true", help="also score with the in-repo evaluator and compare")
    p.add_argument("--dontcare", action="store_true", help="in-repo evaluator only: enable DontCare suppression")
    p.add_argument("--output", type=Path, help="write the official results as JSON")
    args = p.parse_args()
    out_dir = args.out_dir or args.pred_dir.resolve().parent / "official_eval"

    official = official_result(args.label_dir, args.pred_dir, args.split_file, out_dir)
    print(table(official, "Official KITTI devkit (AP40, %)"))
    if args.output:
        args.output.write_text(json.dumps(official, indent=2))
    if args.cross_check:
        from depth_rfdetr.evaluation import evaluate_kitti_dirs
        repo = evaluate_kitti_dirs(args.pred_dir, args.label_dir, read_split(args.split_file), args.dontcare)
        print("\nCross-check (in-repo evaluator vs official devkit)\n")
        worst = compare(official, repo)
        print(f"\nlargest absolute difference: {worst:.3f} AP")


if __name__ == "__main__":
    main()
