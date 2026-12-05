"""Project-wide constants: the 3-class KITTI policy and depth-bin defaults."""

TARGET_CLASSES = ("Car", "Pedestrian", "Cyclist")
CLASS_TO_ID = {name: i for i, name in enumerate(TARGET_CLASSES)}

# Raw KITTI label -> target class (None drops the object from training data).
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

IGNORED_CLASSES = frozenset({"DontCare"})

DEPTH_MIN = 2.0
DEPTH_MAX = 60.0
DEPTH_BINS = 80
ORIENT_BINS = 12

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def remap_class(name: str) -> str | None:
    """Map a raw KITTI class to a target class, or None to drop it."""
    return CLASS_MAP.get(name)
