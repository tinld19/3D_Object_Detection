"""Draw RF-DETR proposal-backed 3D cuboids from a trained 3D-stage checkpoint (arch a or b)."""

import argparse
import math
from pathlib import Path
import sys

from monocular_3d import ForegroundDepth3DRegressor, RFDETRDinoAdapter
from prepare_dataset import _calibration


EDGES = ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7))


def project_cuboid(dimensions, location, yaw, p2):
    """Project a KITTI bottom-centre cuboid through its P2 calibration."""
    height, width, length = dimensions
    x, y, z = location
    cosine, sine = math.cos(yaw), math.sin(yaw)
    local = (
        (length / 2, 0, width / 2), (length / 2, 0, -width / 2),
        (-length / 2, 0, -width / 2), (-length / 2, 0, width / 2),
        (length / 2, -height, width / 2), (length / 2, -height, -width / 2),
        (-length / 2, -height, -width / 2), (-length / 2, -height, width / 2),
    )
    points = []
    for local_x, local_y, local_z in local:
        camera_x = cosine * local_x + sine * local_z + x
        camera_z = -sine * local_x + cosine * local_z + z
        projected_z = p2[8] * camera_x + p2[9] * (local_y + y) + p2[10] * camera_z + p2[11]
        if projected_z <= 0:
            raise ValueError("Cuboid lies behind the camera.")
        projected_x = p2[0] * camera_x + p2[1] * (local_y + y) + p2[2] * camera_z + p2[3]
        projected_y = p2[4] * camera_x + p2[5] * (local_y + y) + p2[6] * camera_z + p2[7]
        points.append((projected_x / projected_z, projected_y / projected_z))
    return points


def checkpoint_matches(saved_path, supplied_path):
    return Path(saved_path).resolve() == supplied_path.resolve()


def draw_cuboid(image, points, label):
    from PIL import ImageDraw

    draw = ImageDraw.Draw(image)
    for start, end in EDGES:
        draw.line((points[start], points[end]), fill="lime", width=2)
    left, top = min(x for x, _ in points), min(y for _, y in points)
    draw.text((left, max(0, top - 12)), label, fill="lime", stroke_width=1, stroke_fill="black")


def device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def _predict_arch_a(args, state, selected_device, image, p2, image_width, image_height):
    """Approach-A (ForegroundDepth3DRegressor) path; returns (dims, location, yaw, score, name) per detection."""
    import torch
    from rfdetr import RFDETRNano

    classes = state["classes"]
    class_ids = {name: index for index, name in enumerate(classes)}
    three_d = ForegroundDepth3DRegressor(len(classes), feature_mode=state.get("feature_mode", "fusion")).to(selected_device)
    three_d.load_state_dict(state["state_dict"])
    three_d.eval()
    mean = torch.as_tensor(state["target_mean"], device=selected_device)
    std = torch.as_tensor(state["target_std"], device=selected_device)
    detector = RFDETRNano.from_checkpoint(args.rfdetr_checkpoint, device=selected_device)
    adapter = RFDETRDinoAdapter(args.rfdetr_checkpoint, loader=lambda _path: detector).to(selected_device)

    detections = detector.predict(image, threshold=args.confidence, include_source_image=False)
    matched = [
        (box, float(score), str(name))
        for box, score, name in zip(detections.xyxy, detections.confidence, detections.data["class_name"])
        if str(name) in class_ids
    ]
    out = []
    if matched:
        resized = image.resize((384, 384))
        pixels = torch.tensor(bytearray(resized.tobytes()), dtype=torch.float32).view(384, 384, 3)
        boxes = torch.tensor(
            [[left / image_width, top / image_height, (right - left) / image_width, (bottom - top) / image_height]
             for (left, top, right, bottom), _, _ in matched], dtype=torch.float32, device=selected_device,
        )
        geometry = torch.cat((boxes, torch.tensor(
            [p2[0] / image_width, p2[5] / image_height, p2[2] / image_width, p2[6] / image_height],
            dtype=torch.float32, device=selected_device,
        ).expand(len(matched), -1)), dim=1)
        class_tensor = torch.tensor([class_ids[name] for _, _, name in matched], dtype=torch.long, device=selected_device)
        with torch.no_grad():
            features = adapter(pixels.permute(2, 0, 1).div_(255).unsqueeze(0).to(selected_device))
            predictions, _ = three_d(features, [boxes], [class_tensor], [geometry])
        for (_, confidence, name), prediction in zip(matched, predictions[0]):
            h, w, l, x, y, z, sine, cosine = (prediction * std + mean).tolist()
            out.append(((h, w, l), (x, y, z), math.atan2(sine, cosine), confidence, name))
    return out


def _predict_arch_b(args, state, selected_device, image, p2, image_width, image_height):
    """Approach-B (MonoDetr3D) path; returns (dims, location, yaw, score, name) per detection.

    Reuses eval_3d's model-building (_make_b_fns) and single-image decode (decode_arch_b)
    so the inference path matches the evaluation path exactly.
    """
    import torch

    from eval_3d import _make_b_fns, decode_arch_b
    from mono3d_model import MonoDetr3D
    from mono3d_targets import rescale_p2

    classes = state["classes"]
    feature_mode = state["feature_mode"]
    size = state.get("image_size", 384)
    size_h, size_w = (size, size) if isinstance(size, int) else tuple(size)
    mean_dims = state["mean_dims"]
    mean_dims = [mean_dims[c] for c in classes] if isinstance(mean_dims, dict) else mean_dims
    model = MonoDetr3D(len(classes), mean_dims, feature_mode=feature_mode,
                       num_queries=state.get("num_queries", 50),
                       decoder_layers=state.get("decoder_layers", 3)).to(selected_device)
    if any(key.startswith("depth_predictor.embed_head") for key in state["state_dict"]):
        raise SystemExit(
            "This checkpoint predates the depth-embedding refinement (its DepthPredictor still has "
            "'embed_head', not 'embed_refine') and cannot be loaded by the current model — the weights "
            "are not a renamed/compatible layer, they compute something structurally different. "
            "Evaluate this checkpoint by checking out the pre-refinement commit instead (git checkout 6ad4ab5)."
        )
    model.load_state_dict(state["state_dict"])
    model.eval()
    feature_fn, proposal_fn = _make_b_fns(args, selected_device)

    resized = image.resize((size_w, size_h))
    pixels = torch.tensor(bytearray(resized.tobytes()), dtype=torch.float32).view(size_h, size_w, 3)
    pixels = pixels.permute(2, 0, 1).div_(255).unsqueeze(0).to(selected_device)
    p2_in = rescale_p2(p2, (image_width, image_height), (size_w, size_h))
    preds = decode_arch_b(model, feature_fn, proposal_fn, pixels, p2_in, classes,
                          (size_h, size_w), args.confidence, feature_mode)
    out = []
    for d in preds:
        h, w, l, x, y, z, ry = d["box"]
        out.append(((h, w, l), (x, y, z), ry, d["score"], d["class"]))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--calib", type=Path, required=True)
    parser.add_argument("--rfdetr-checkpoint", type=Path, required=True)
    parser.add_argument("--3d-checkpoint", dest="three_d_checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--confidence", type=float, default=0.5)
    parser.add_argument("--device", choices=("cuda", "mps", "cpu"))
    args = parser.parse_args()
    for path in (args.image, args.calib, args.rfdetr_checkpoint, args.three_d_checkpoint):
        if not path.is_file():
            raise SystemExit(f"File not found: {path}")
    p2 = _calibration(args.calib).get("P2")
    if len(p2 or []) != 12:
        raise SystemExit(f"Calibration has no 12-value P2 matrix: {args.calib}")
    try:
        import torch
        from PIL import Image
    except ImportError as error:
        raise SystemExit('Install dependencies first: pip install -r requirements.txt') from error

    selected_device = args.device or device()
    state = torch.load(args.three_d_checkpoint, map_location=selected_device)
    arch = state.get("arch", "a")
    saved_rfdetr = state.get("rfdetr_checkpoint")
    if saved_rfdetr and not checkpoint_matches(saved_rfdetr, args.rfdetr_checkpoint):
        print(
            f"Warning: 3D stage was trained with RF-DETR checkpoint {saved_rfdetr}, "
            f"but inference uses {args.rfdetr_checkpoint}.",
            file=sys.stderr,
        )

    with Image.open(args.image) as source:
        image = source.convert("RGB")
    image_width, image_height = image.size

    try:
        predict = _predict_arch_b if arch == "b" else _predict_arch_a
        detections = predict(args, state, selected_device, image, p2, image_width, image_height)
    except ImportError as error:
        raise SystemExit("Install dependencies first: pip install -r requirements.txt") from error

    for dims, location, yaw, confidence, name in detections:
        try:
            points = project_cuboid(dims, location, yaw, p2)
        except ValueError:
            continue
        draw_cuboid(image, points, f"{name} {confidence:.2f} z={location[2]:.1f}m")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    image.save(args.output)
    print(f"Saved {args.output} with {len(detections)} matched 3D proposals.")


if __name__ == "__main__":
    main()
