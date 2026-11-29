"""Convert KITTI camera labels into the COCO layout accepted by RF-DETR."""

import argparse
import json
import math
import shutil
import struct
from pathlib import Path

from kitti_classes import TARGET_CLASSES, remap_class


IGNORED_CLASSES = {"DontCare"}


def _read_split(path: Path) -> list[str]:
    """Read an ImageSets file into ordered, de-duplicated image-id stems."""
    ids = (line.strip() for line in path.read_text().splitlines())
    return list(dict.fromkeys(i for i in ids if i))


def _image_size(path: Path) -> tuple[int, int]:
    with path.open("rb") as image:
        if image.read(8) != b"\x89PNG\r\n\x1a\n" or image.read(4) != b"\x00\x00\x00\r" or image.read(4) != b"IHDR":
            raise ValueError(f"Expected a PNG image with an IHDR header: {path}")
        width, height = struct.unpack(">II", image.read(8))
    return width, height


def _calibration(path: Path) -> dict[str, list[float]]:
    values: dict[str, list[float]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        key, separator, numbers = line.partition(":")
        if separator:
            values[key] = [float(number) for number in numbers.split()]
    return values


def _labels(path: Path, width: int, height: int, remap: bool = True) -> list[dict]:
    labels = []
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if len(fields) != 15 or fields[0] in IGNORED_CLASSES:
            continue
        if remap:
            class_name = remap_class(fields[0])
            if class_name is None:
                continue
        else:
            class_name = fields[0]
        left, top, right, bottom = map(float, fields[4:8])
        raw_height = float(fields[7]) - float(fields[5])
        left, right = max(0.0, left), min(float(width), right)
        top, bottom = max(0.0, top), min(float(height), bottom)
        if right <= left or bottom <= top:
            continue
        labels.append(
            {
                "class_name": class_name,
                "truncation": float(fields[1]),
                "occlusion": int(float(fields[2])),
                "bbox": [left, top, right - left, bottom - top],
                "bbox_height_raw": raw_height,
                "dimensions": [float(value) for value in fields[8:11]],
                "location": [float(value) for value in fields[11:14]],
                "rotation_y": float(fields[14]),
            }
        )
    return labels


def _repeat_factor(classes_present: set[str], image_freq: dict[str, float],
                    threshold: float = 0.5, cap: int = 5) -> int:
    """RFS-style repeat factor: how many times to duplicate an image containing these classes."""
    eligible = [image_freq[c] for c in classes_present if image_freq.get(c, 0) > 0]
    if not eligible:
        return 1
    factor = max(math.sqrt(threshold / freq) for freq in eligible)
    return max(1, min(cap, round(factor)))


def _repeat_count(record: dict, image_freq: dict[str, float]) -> int:
    classes_present = {label["class_name"] for label in record["labels"]} & set(TARGET_CLASSES)
    return _repeat_factor(classes_present, image_freq)


def _write_split(records: list[dict], categories: list[dict], output_dir: Path, oversample: bool = False) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    annotations, images = [], []
    annotation_id = 1
    image_id = 1
    category_ids = {category["name"]: category["id"] for category in categories}
    image_freq = {}
    if oversample and records:
        image_freq = {
            class_name: sum(
                1 for record in records if any(label["class_name"] == class_name for label in record["labels"])
            )
            / len(records)
            for class_name in TARGET_CLASSES
        }
    for record in records:
        repeat = _repeat_count(record, image_freq) if oversample else 1
        for copy_index in range(repeat):
            if copy_index == 0:
                destination = output_dir / record["image_path"].name
            else:
                destination = output_dir / f"{record['image_path'].stem}__dup{copy_index}{record['image_path'].suffix}"
            shutil.copy2(record["image_path"], destination)
            images.append(
                {
                    "id": image_id,
                    "file_name": destination.name,
                    "width": record["width"],
                    "height": record["height"],
                    "calibration": record["calibration"],
                }
            )
            for label in record["labels"]:
                bbox = label["bbox"]
                annotations.append(
                    {
                        "id": annotation_id,
                        "image_id": image_id,
                        "category_id": category_ids[label["class_name"]],
                        "bbox": bbox,
                        "area": bbox[2] * bbox[3],
                        "iscrowd": 0,
                        "dimensions": label["dimensions"],
                        "location": label["location"],
                        "rotation_y": label["rotation_y"],
                    }
                )
                annotation_id += 1
            image_id += 1
    (output_dir / "_annotations.coco.json").write_text(
        json.dumps({"images": images, "annotations": annotations, "categories": categories}, indent=2), encoding="utf-8"
    )


def convert_dataset(
    image_dir: Path, label_dir: Path, calib_dir: Path, output_dir: Path, split_dir: Path
) -> None:
    """Create RF-DETR COCO `train` and `valid` splits from KITTI files using ImageSets membership."""
    train_stems = set(_read_split(split_dir / "train.txt"))
    val_stems = set(_read_split(split_dir / "val.txt"))
    records = []
    for image_path in sorted(image_dir.glob("*.png")):
        stem = image_path.stem
        if stem not in train_stems and stem not in val_stems:
            continue
        label_path, calib_path = label_dir / f"{stem}.txt", calib_dir / f"{stem}.txt"
        if not label_path.exists() or not calib_path.exists():
            continue
        width, height = _image_size(image_path)
        records.append(
            {
                "stem": stem,
                "image_path": image_path,
                "width": width,
                "height": height,
                "labels": _labels(label_path, width, height),
                "calibration": _calibration(calib_path),
            }
        )
    if not records:
        raise FileNotFoundError("No matching KITTI image, label, and calibration files were found.")
    class_names = sorted({label["class_name"] for record in records for label in record["labels"]})
    categories = [{"id": index, "name": name, "supercategory": name} for index, name in enumerate(class_names, start=1)]
    _write_split([r for r in records if r["stem"] in train_stems], categories, output_dir / "train", oversample=True)
    _write_split([r for r in records if r["stem"] in val_stems], categories, output_dir / "valid", oversample=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-dir", type=Path, default=Path("data/data_object_image_2/training/image_2"))
    parser.add_argument("--label-dir", type=Path, default=Path("data/training/label_2"))
    parser.add_argument("--calib-dir", type=Path, default=Path("data/data_object_calib/training/calib"))
    parser.add_argument("--output-dir", type=Path, default=Path("dataset"))
    parser.add_argument("--split-dir", type=Path, default=Path("kitti_imagesets"))
    args = parser.parse_args()
    convert_dataset(args.image_dir, args.label_dir, args.calib_dir, args.output_dir, args.split_dir)


if __name__ == "__main__":
    main()
