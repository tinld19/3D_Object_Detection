"""Synthetic KITTI fixtures shared by the tests."""
from pathlib import Path

from PIL import Image

P2 = "721.5 0 609.5 44.8 0 721.5 172.8 0.2 0 0 1 0.003"
LABELS = [
    "Car 0.00 0 -1.58 600.0 170.0 700.0 230.0 1.5 1.6 3.9 -2.0 1.7 20.0 -1.6",
    "Pedestrian 0.00 0 -0.2 300.0 160.0 330.0 240.0 1.8 0.6 0.8 -5.0 1.6 12.0 0.1",
    "Van 0.00 0 0.0 100.0 150.0 200.0 220.0 2.0 1.9 4.5 -8.0 1.6 25.0 0.0",
    "DontCare -1 -1 -10 800.0 180.0 900.0 220.0 -1 -1 -1 -1000 -1000 -1000 -10",
]


def make_kitti(root: Path, stems=("000000", "000001", "000002", "000003", "000004", "000005")) -> dict:
    """Write images/labels/calibs and train/val ImageSets; returns the directory layout."""
    img, lab, cal, spl = (root / n for n in ("image_2", "label_2", "calib", "splits"))
    for d in (img, lab, cal, spl):
        d.mkdir(parents=True, exist_ok=True)
    for stem in stems:
        Image.new("RGB", (1242, 375), (90, 120, 150)).save(img / f"{stem}.png")
        (lab / f"{stem}.txt").write_text("\n".join(LABELS) + "\n")
        (cal / f"{stem}.txt").write_text(f"P0: {P2}\nP2: {P2}\n")
    (spl / "train.txt").write_text("\n".join(stems[:4]) + "\n")
    (spl / "val.txt").write_text("\n".join(stems[4:]) + "\n")
    return {"image_dir": str(img), "label_dir": str(lab), "calib_dir": str(cal), "split_dir": str(spl)}
