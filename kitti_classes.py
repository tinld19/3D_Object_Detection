"""Shared KITTI class policy: the 3 classes approach B (and RF-DETR) train/predict/evaluate on."""

TARGET_CLASSES = ("Car", "Pedestrian", "Cyclist")

CLASS_MAP = {
    "Car": "Car",
    "Pedestrian": "Pedestrian",
    "Person_sitting": "Pedestrian",
    "Cyclist": "Cyclist",
    "Van": None,
    "Truck": None,
    "Tram": None,
    "Misc": None,
}


def remap_class(name: str) -> str | None:
    """Map a raw KITTI label class to one of TARGET_CLASSES, or None to drop it. Unknown names are dropped."""
    return CLASS_MAP.get(name)
