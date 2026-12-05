"""Parsers for KITTI image sizes, calibration, label files and ImageSets splits."""
import struct
from pathlib import Path

from depth_rfdetr.constants import IGNORED_CLASSES, remap_class


def read_split(path: Path) -> list[str]:
    """Ordered, de-duplicated image-id stems from an ImageSets file."""
    ids = (line.strip() for line in Path(path).read_text().splitlines())
    return list(dict.fromkeys(i for i in ids if i))


def read_image_size(path: Path) -> tuple[int, int]:
    """(width, height) from a PNG header without decoding pixels."""
    with Path(path).open("rb") as f:
        if f.read(8) != b"\x89PNG\r\n\x1a\n" or f.read(4) != b"\x00\x00\x00\r" or f.read(4) != b"IHDR":
            raise ValueError(f"Expected a PNG image with an IHDR header: {path}")
        width, height = struct.unpack(">II", f.read(8))
    return width, height


def read_calibration(path: Path) -> dict[str, list[float]]:
    values: dict[str, list[float]] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        key, sep, numbers = line.partition(":")
        if sep:
            values[key] = [float(n) for n in numbers.split()]
    return values


def read_p2(path: Path) -> list[float]:
    p2 = read_calibration(path).get("P2")
    if p2 is None or len(p2) != 12:
        raise ValueError(f"Calibration has no 12-value P2 matrix: {path}")
    return p2


def read_labels(path: Path, width: int, height: int, remap: bool = True) -> list[dict]:
    """Parse a KITTI label_2 file.

    ``remap=True`` applies the 3-class training policy (dropping other classes); ``remap=False`` keeps raw
    class names, which the evaluator needs for DontCare/neighbour handling.
    """
    labels = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if len(fields) != 15 or fields[0] in IGNORED_CLASSES:
            continue
        name = remap_class(fields[0]) if remap else fields[0]
        if name is None:
            continue
        left, top, right, bottom = map(float, fields[4:8])
        raw_height = bottom - top
        left, right = max(0.0, left), min(float(width), right)
        top, bottom = max(0.0, top), min(float(height), bottom)
        if right <= left or bottom <= top:
            continue
        labels.append({
            "class_name": name,
            "truncation": float(fields[1]),
            "occlusion": int(float(fields[2])),
            "bbox": [left, top, right - left, bottom - top],
            "bbox_height_raw": raw_height,
            "dimensions": [float(v) for v in fields[8:11]],  # h, w, l
            "location": [float(v) for v in fields[11:14]],  # x, y, z (camera frame)
            "rotation_y": float(fields[14]),
        })
    return labels
