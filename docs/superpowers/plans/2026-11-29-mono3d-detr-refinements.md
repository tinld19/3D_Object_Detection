# Mono3D DETR (Approach B) Refinements Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Restrict approach B (and its shared RF-DETR data pipeline) to exactly `Car, Pedestrian, Cyclist`, fix duplicate 3D boxes, align the depth embedding with MonoDETR's mechanism, add early stopping, switch to a native-aspect-ratio input, and improve RF-DETR's own Pedestrian/Cyclist recall — plus re-apply four small fixes from an earlier local session that never reached `main` (RF-DETR proposal batching, `--limit`/`--log-every`/`--grad-accum` ergonomics, `infer_3d.py`'s arch dispatch).

**Architecture:** No new modules beyond a tiny shared class-policy constant and an opt-in letterbox fallback; every other change is a targeted edit to an existing file in the approach-B pipeline (`mono3d_*.py`, `train_mono3d_detr.py`, `eval_3d.py`, `infer_3d.py`, `prepare_dataset.py`, `train.py`). Approach A is touched only incidentally, via `prepare_dataset.py`'s shared label parsing.

**Tech Stack:** Python 3.14, PyTorch (local: CPU-only 2.14.1; server: CUDA), unittest (no pytest installed), PIL.

**Spec:** `docs/superpowers/specs/2026-11-29-mono3d-detr-refinements-design.md`

## Global Constraints

- Test runner: `.venv/bin/python -m unittest` (pytest is not installed locally). Run full suite with `.venv/bin/python -m unittest discover -s tests`.
- No GPU / real RF-DETR checkpoint locally — all new tests use synthetic tensors and injected stubs (`predict_fn=`, `loader=`, monkeypatched `_make_b_fns`/`MonoDetr3D.predict`), matching the existing test patterns in `tests/test_mono3d_encoder.py`, `tests/test_eval_3d.py`, `tests/test_infer_3d.py`.
- Class policy (exact, from the spec): `CLASS_MAP = {"Car": "Car", "Pedestrian": "Pedestrian", "Person_sitting": "Pedestrian", "Cyclist": "Cyclist", "Van": None, "Truck": None, "Tram": None, "Misc": None}`. `None` means the object is dropped entirely (not an ignore/DontCare region).
- NMS: per-class greedy 2D-IoU, threshold **0.6**, applied after score-thresholding and before top-N capping in `MonoDetr3D.predict()`.
- Depth embedding: a continuous sine/cosine positional encoding of the scalar `depth_map` (meters), refined by one learned `Conv2d(C,C,1)`. No per-bin embedding table, no dependency on the full bin-probability distribution.
- Depth loss formula is **unchanged** (`SetCriterion.loss_depth`'s Laplacian NLL on metric/meter depth) — do not touch it in this plan.
- Resolution default: `image_size = (height=384, width=1280)`, always as a `(height, width)` tuple downstream (matches `MonoDetr3D.forward`'s existing `img_h, _ = image_size` convention). `rescale_p2`'s `(W, H)`-ordered size params are unaffected — callers keep passing `(width, height)` to it.
- Early stopping (B training only): default patience **7** epochs (of up to `--epochs`, default 30), monitoring validation total loss; the existing best-by-valid-loss checkpoint save is unchanged.
- Oversampling (RF-DETR COCO export, train split only): RFS-style repeat factor, threshold **0.5**, cap **5**.
- RF-DETR/DINOv2 only accepts square input (confirmed by the user, not a hypothetical). Since `image_size` defaults to the non-square `(384, 1280)`, **every** call into the frozen backbone and the frozen RF-DETR proposal source must go through the letterbox wrappers from Task 11 — this is unconditional, not an opt-in flag. The wrappers degenerate to an identity no-op when fed an already-square tensor, so there is no behavior change for any existing square-resolution checkpoint or test.
- Approach A (`monocular_3d.py`, `train.py`'s RF-DETR path, `eval_3d.py`'s arch-a path, `infer_3d.py`'s arch-a path) is not otherwise touched; it inherits the 3-class policy only because it shares `prepare_dataset._labels()`.

## Review Focus

- A non-square `(384, 1280)` input must produce a feature/depth-map grid whose aspect ratio actually matches `(height, width)`, not a square shape silently assumed somewhere downstream (Task 9).
- NMS must never suppress a detection of one class because of a high-IoU detection of a **different** class (Task 6).
- An object whose class maps to `None` (e.g. `Van`) must disappear entirely from both the 2D (RF-DETR) and 3D (B) training data — including the foreground depth-map painting — with no crash on a label file that contains only such objects (Task 1).
- Early stopping must still leave the single best-by-valid-loss checkpoint in place when it halts, not just stop before ever reaching an improvement (Task 8).
- Oversampling must never duplicate anything in the **validation** split — only the train split's repeat-factor sampling runs, otherwise AP evaluation would be silently inflated/biased (Task 2).
- Every path that calls the frozen RF-DETR backbone or proposal source (`train_mono3d_detr.py` training/validation, `eval_3d.py`'s arch-b eval, `infer_3d.py`'s arch-b inference) must go through the letterbox wrapper — a `(384, 1280)` image reaching the frozen backbone un-letterboxed is a hard crash, not a degraded result, since RF-DETR/DINOv2 only accepts square input (Task 11).

---

### Task 1: Shared KITTI class policy

**Files:**
- Create: `kitti_classes.py`
- Modify: `prepare_dataset.py` (`_labels`, around `prepare_dataset.py:36-60`)
- Modify: `eval_3d.py` (`EVAL_CLASSES`, `eval_3d.py:11`)
- Test: `tests/test_kitti_classes.py`
- Test: `tests/test_prepare_dataset.py` (extend existing file, or create if absent)

**Interfaces:**
- Produces: `kitti_classes.TARGET_CLASSES: tuple[str, ...]` = `("Car", "Pedestrian", "Cyclist")`; `kitti_classes.CLASS_MAP: dict[str, str | None]` (exact mapping above); `kitti_classes.remap_class(name: str) -> str | None`.
- Consumes (Task 2): the same `CLASS_MAP`/`TARGET_CLASSES` for oversampling's per-class image frequency.

- [ ] **Step 1: Write the failing test for `remap_class`**

```python
# tests/test_kitti_classes.py
import unittest
from kitti_classes import TARGET_CLASSES, remap_class

class RemapClassTest(unittest.TestCase):
    def test_target_classes_pass_through(self):
        for name in TARGET_CLASSES:
            self.assertEqual(name, remap_class(name))

    def test_person_sitting_merges_into_pedestrian(self):
        self.assertEqual("Pedestrian", remap_class("Person_sitting"))

    def test_van_truck_tram_misc_are_dropped(self):
        for name in ("Van", "Truck", "Tram", "Misc"):
            self.assertIsNone(remap_class(name))

    def test_unknown_name_is_dropped(self):
        self.assertIsNone(remap_class("Something_unseen"))
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m unittest tests.test_kitti_classes -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'kitti_classes'`)

- [ ] **Step 3: Implement `kitti_classes.py`**

```python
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m unittest tests.test_kitti_classes -v`
Expected: PASS (4 tests)

- [ ] **Step 5: Write the failing test for `_labels()` dropping/merging**

Add to `tests/test_prepare_dataset.py` (create the file if it doesn't already exist; if it exists, add this test class alongside the others):

```python
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from prepare_dataset import _labels

class LabelsClassPolicyTest(unittest.TestCase):
    def test_labels_merges_person_sitting_and_drops_van(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "000001.txt"
            path.write_text(
                "Car 0.00 0 -1.5 10 10 40 30 1.5 1.6 3.9 1.0 1.7 20.0 0.1\n"
                "Person_sitting 0.00 0 -1.5 50 50 70 90 1.3 0.5 0.8 2.0 1.5 10.0 0.0\n"
                "Van 0.00 0 -1.5 20 20 60 60 2.0 1.8 5.0 -3.0 1.6 15.0 0.0\n"
                "DontCare -1 -1 -10 0 0 0 0 -1 -1 -1 -1000 -1000 -1000 -10\n"
            )
            labels = _labels(path, width=1242, height=375)
        names = sorted(label["class_name"] for label in labels)
        self.assertEqual(["Car", "Pedestrian"], names)
```

- [ ] **Step 6: Run test to verify it fails**

Run: `.venv/bin/python -m unittest tests.test_prepare_dataset.LabelsClassPolicyTest -v`
Expected: FAIL (3 labels incl. "Van", or "Person_sitting" not remapped)

- [ ] **Step 7: Wire `remap_class` into `_labels()` in `prepare_dataset.py`**

In the loop over label lines (`prepare_dataset.py:36-60`), after the existing `if len(fields) != 15 or fields[0] in IGNORED_CLASSES: continue` guard, add:

```python
mapped_class = remap_class(fields[0])
if mapped_class is None:
    continue
```

and use `mapped_class` (not `fields[0]`) for the `"class_name"` value in the appended label dict. Add `from kitti_classes import remap_class` to the top of `prepare_dataset.py`.

- [ ] **Step 8: Run test to verify it passes**

Run: `.venv/bin/python -m unittest tests.test_prepare_dataset.LabelsClassPolicyTest -v`
Expected: PASS

- [ ] **Step 9: Point `eval_3d.py`'s `EVAL_CLASSES` at the shared constant**

Replace `EVAL_CLASSES = ("Car", "Pedestrian", "Cyclist")` (`eval_3d.py:11`) with
`from kitti_classes import TARGET_CLASSES as EVAL_CLASSES` (remove the old tuple literal). Run the existing eval_3d test suite to confirm nothing broke: `.venv/bin/python -m unittest tests.test_eval_3d -v`.

- [ ] **Step 10: Run the full suite and commit**

Run: `.venv/bin/python -m unittest discover -s tests`
Expected: all pass (no regressions)

```bash
git add kitti_classes.py prepare_dataset.py eval_3d.py tests/test_kitti_classes.py tests/test_prepare_dataset.py
git commit -m "feat: shared 3-class KITTI policy (merge Person_sitting, drop Van/Truck/Tram/Misc)"
```

---

### Task 2: RF-DETR COCO oversampling (train split only)

**Files:**
- Modify: `prepare_dataset.py` (`_write_split`, `convert_dataset`, `main`; `prepare_dataset.py:63-139`)
- Test: `tests/test_prepare_dataset.py` (extend)

**Interfaces:**
- Consumes: `kitti_classes.TARGET_CLASSES` (Task 1).
- Produces: `_repeat_factor(classes_present: set[str], image_freq: dict[str, float], threshold: float = 0.5, cap: int = 5) -> int`; `_write_split(records, categories, output_dir, oversample: bool = False)` (new `oversample` parameter, default `False` preserves current behavior for the valid split).

- [ ] **Step 1: Write the failing test for `_repeat_factor`**

```python
class RepeatFactorTest(unittest.TestCase):
    def test_no_target_classes_present_gives_factor_one(self):
        self.assertEqual(1, _repeat_factor(set(), {"Car": 0.9}))

    def test_rare_class_gets_higher_factor_than_common_class(self):
        freq = {"Car": 0.9, "Cyclist": 0.05}
        self.assertGreater(_repeat_factor({"Cyclist"}, freq), _repeat_factor({"Car"}, freq))

    def test_factor_is_capped(self):
        freq = {"Cyclist": 0.001}
        self.assertEqual(5, _repeat_factor({"Cyclist"}, freq, cap=5))

    def test_factor_never_below_one(self):
        freq = {"Car": 1.0}
        self.assertEqual(1, _repeat_factor({"Car"}, freq))
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m unittest tests.test_prepare_dataset.RepeatFactorTest -v`
Expected: FAIL (`_repeat_factor` not defined)

- [ ] **Step 3: Implement `_repeat_factor` in `prepare_dataset.py`**

```python
import math

def _repeat_factor(classes_present: set[str], image_freq: dict[str, float],
                   threshold: float = 0.5, cap: int = 5) -> int:
    """RFS-style repeat factor: how many times to duplicate an image containing these classes."""
    eligible = [image_freq[c] for c in classes_present if image_freq.get(c, 0) > 0]
    if not eligible:
        return 1
    factor = max(math.sqrt(threshold / freq) for freq in eligible)
    return max(1, min(cap, round(factor)))
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m unittest tests.test_prepare_dataset.RepeatFactorTest -v`
Expected: PASS

- [ ] **Step 5: Write the failing test for `_write_split`'s oversampling behavior**

```python
class WriteSplitOversampleTest(unittest.TestCase):
    def _record(self, stem, width, height, class_names, image_dir):
        image_path = image_dir / f"{stem}.png"
        from PIL import Image
        Image.new("RGB", (width, height)).save(image_path)
        return {
            "stem": stem, "image_path": image_path, "width": width, "height": height,
            "labels": [{"class_name": n, "bbox": [0, 0, 10, 10], "dimensions": [1.5, 1.6, 3.9],
                       "location": [0.0, 1.0, 10.0], "rotation_y": 0.0} for n in class_names],
            "calibration": {"P2": [1.0] * 12},
        }

    def test_rare_class_image_is_duplicated_under_distinct_filenames_train_only(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            image_dir = tmp / "src"
            image_dir.mkdir()
            records = [
                self._record("000001", 100, 50, ["Car"], image_dir),
                self._record("000002", 100, 50, ["Cyclist"], image_dir),
            ]
            categories = [{"id": 1, "name": "Car", "supercategory": "Car"},
                         {"id": 2, "name": "Cyclist", "supercategory": "Cyclist"}]
            train_dir, valid_dir = tmp / "train", tmp / "valid"
            _write_split(records, categories, train_dir, oversample=True)
            _write_split(records, categories, valid_dir, oversample=False)

        import json
        train_coco = json.loads((train_dir / "_annotations.coco.json").read_text())
        valid_coco = json.loads((valid_dir / "_annotations.coco.json").read_text())
        self.assertEqual(2, len(valid_coco["images"]))  # never duplicated
        self.assertGreater(len(train_coco["images"]), 2)  # Cyclist image duplicated
        filenames = [img["file_name"] for img in train_coco["images"]]
        self.assertEqual(len(filenames), len(set(filenames)))  # every file_name is unique
```

(Note: `_record`'s last argument writes a real PNG so `_write_split`'s `shutil.copy2` has a source file; adjust the fixture if `_write_split` needs other fields present on `record` that aren't listed above — check the current `_write_split` body for exactly what it reads from `record`.)

- [ ] **Step 6: Run test to verify it fails**

Run: `.venv/bin/python -m unittest tests.test_prepare_dataset.WriteSplitOversampleTest -v`
Expected: FAIL (`_write_split() got an unexpected keyword argument 'oversample'`)

- [ ] **Step 7: Implement oversampling in `_write_split`**

Add an `oversample: bool = False` parameter. When `True`: first compute `image_freq[c] = (count of records containing class c) / len(records)` for `c` in `kitti_classes.TARGET_CLASSES`; then for each record compute `classes_present = {l["class_name"] for l in record["labels"]} & set(TARGET_CLASSES)` and `repeat = _repeat_factor(classes_present, image_freq)`. Write `repeat` copies of that record: the first under the image's original filename (as today), each additional copy under a filename with a `__dupN` suffix before the extension (`shutil.copy2` the same source file to the new destination name), each getting its own `images` entry (`id`, unique `file_name`) and its own set of `annotations` (same boxes, new `annotation_id`s, `image_id` pointing at that copy). When `oversample=False`, behavior is exactly what it is today (one copy, one `images` entry per record).

- [ ] **Step 8: Run test to verify it passes**

Run: `.venv/bin/python -m unittest tests.test_prepare_dataset.WriteSplitOversampleTest -v`
Expected: PASS

- [ ] **Step 9: Wire `oversample=True` for the train split only, in `convert_dataset`**

In `convert_dataset` (`prepare_dataset.py:101-131`), change the two `_write_split` calls so only the train-split call passes `oversample=True`:

```python
_write_split([r for r in records if r["stem"] in train_stems], categories, output_dir / "train", oversample=True)
_write_split([r for r in records if r["stem"] in val_stems], categories, output_dir / "valid", oversample=False)
```

- [ ] **Step 10: Run the full suite and commit**

Run: `.venv/bin/python -m unittest discover -s tests`
Expected: all pass

```bash
git add prepare_dataset.py tests/test_prepare_dataset.py
git commit -m "feat: RFS-style oversampling of Pedestrian/Cyclist images in RF-DETR's COCO export"
```

---

### Task 3: Batch RF-DETR proposal calls (re-apply)

**Files:**
- Modify: `mono3d_encoder.py` (`RFDETRProposalSource`, `mono3d_encoder.py:13-65`)
- Modify: `tests/test_mono3d_encoder.py`

**Interfaces:**
- Produces: `RFDETRProposalSource.forward(images)` now sends the whole batch through `predict_fn` in one call; `predict_fn(images: list[Tensor]) -> list[dict|Detections]` (changed from one-image-in/one-det-out).

- [ ] **Step 1: Write the failing test asserting one batched `predict_fn` call**

```python
def test_sends_whole_batch_in_one_predict_call(self):
    calls = []

    def predict(images):
        calls.append(len(images))
        return [{"xyxy": np.zeros((0, 4)), "confidence": np.zeros(0), "class_id": np.zeros(0, dtype=int)}
               for _ in images]

    src = mono3d_encoder.RFDETRProposalSource("ckpt", predict_fn=predict)
    src(torch.rand(5, 3, 32, 32))
    self.assertEqual([5], calls)
```

Also update the two existing tests (`test_converts_xyxy_pixels_to_normalized_cxcywh`, `test_empty_detections`) so their `predict_fn` takes a `images` **list** and returns a **list** of dicts (one per input image), matching the new contract — see Step 3's docstring for the exact shape.

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m unittest tests.test_mono3d_encoder.ProposalSourceTest -v`
Expected: FAIL (old tests' `predict_fn` is called with a single image, raising inside the new batched `forward`, or the new test's call-count assertion fails against the current per-image loop)

- [ ] **Step 3: Rewrite `RFDETRProposalSource` to batch**

```python
class RFDETRProposalSource(nn.Module):
    """Runs a frozen RF-DETR and returns normalized-cxcywh 2D proposals.

    ``predict_fn(images)`` takes a *list* of images (each Tensor[3,H,W], values
    in [0,1]) and returns a list of objects/dicts, one per input image in
    order, each exposing ``xyxy`` [P,4] pixels, ``confidence`` [P] and
    ``class_id`` [P] (attribute or key access, as supervision.Detections).
    The whole batch is sent to RF-DETR in one call so it runs as a single
    batched forward pass instead of one forward per image.
    """

    def __init__(self, checkpoint, predict_fn=None):
        super().__init__()
        self.checkpoint = checkpoint
        self._predict_fn = predict_fn
        for p in self.parameters():
            p.requires_grad_(False)

    def _get_predict(self):
        if self._predict_fn is None:
            from rfdetr import RFDETRNano

            model = RFDETRNano.from_checkpoint(str(self.checkpoint))
            self._predict_fn = lambda images: model.predict(images, include_source_image=False)
        return self._predict_fn

    @staticmethod
    def _field(det, name):
        return det[name] if isinstance(det, dict) else getattr(det, name)

    @torch.no_grad()
    def forward(self, images):
        predict = self._get_predict()
        height, width = images.shape[-2:]
        detections = predict(list(images))
        out = []
        for det in detections:
            xyxy = _to_tensor(self._field(det, "xyxy"), torch.float32).reshape(-1, 4)
            x1, y1, x2, y2 = xyxy.unbind(-1)
            boxes = torch.stack(
                [(x1 + x2) / 2 / width, (y1 + y2) / 2 / height, (x2 - x1) / width, (y2 - y1) / height],
                dim=-1,
            ).clamp(0.0, 1.0)
            out.append({
                "boxes2d": boxes,
                "scores": _to_tensor(self._field(det, "confidence"), torch.float32).reshape(-1),
                "classes": _to_tensor(self._field(det, "class_id"), torch.long).reshape(-1),
            })
        return out
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m unittest tests.test_mono3d_encoder -v`
Expected: PASS (3 tests in `ProposalSourceTest`)

- [ ] **Step 5: Run the full suite and commit**

Run: `.venv/bin/python -m unittest discover -s tests`

```bash
git add mono3d_encoder.py tests/test_mono3d_encoder.py
git commit -m "perf: batch RF-DETR proposal calls instead of looping per image"
```

---

### Task 4: `--grad-accum` for RF-DETR's own training (re-apply)

**Files:**
- Modify: `train.py`
- Test: `tests/test_train.py` (create)

**Interfaces:**
- Produces: `train.build_train_kwargs(args) -> dict` (new, extracted for testability); `--grad-accum` CLI arg (default `1`), forwarded as `grad_accum_steps`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_train.py
import unittest
from train import parse_args, build_train_kwargs

class BuildTrainKwargsTest(unittest.TestCase):
    def test_default_grad_accum_is_one(self):
        args = parse_args(["--dataset-dir", "d"])
        self.assertEqual(1, build_train_kwargs(args)["grad_accum_steps"])

    def test_grad_accum_is_forwarded(self):
        args = parse_args(["--dataset-dir", "d", "--grad-accum", "4"])
        self.assertEqual(4, build_train_kwargs(args)["grad_accum_steps"])
```

If `train.py` currently parses args inline in `main()` rather than via a standalone `parse_args(argv=None)`, extract one first (mirroring `train_mono3d_detr.py`'s existing `parse_args(argv=None)` pattern) as part of this step — this is a mechanical refactor the test above requires.

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m unittest tests.test_train -v`
Expected: FAIL (`build_train_kwargs`/importable `parse_args` not defined)

- [ ] **Step 3: Extract `parse_args`, add `--grad-accum`, and implement `build_train_kwargs`**

```python
def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=Path("dataset"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/rfdetr-kitti"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=1,
                        help="Gradient-accumulation steps; total batch = batch_size * grad_accum.")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--resolution", type=int, default=384)
    parser.add_argument("--early-stopping-patience", type=int, default=15)
    parser.add_argument("--progress-bar", choices=("rich", "tqdm", "none"), default="rich")
    parser.add_argument("--device", choices=("cuda", "mps", "cpu"))
    return parser.parse_args(argv)


def build_train_kwargs(args) -> dict:
    return dict(
        dataset_dir=str(args.dataset_dir), output_dir=str(args.output_dir), epochs=args.epochs,
        batch_size=args.batch_size, grad_accum_steps=args.grad_accum, num_workers=args.num_workers,
        resolution=args.resolution, device=args.device or device(), early_stopping=True,
        early_stopping_patience=args.early_stopping_patience,
        progress_bar=None if args.progress_bar == "none" else args.progress_bar,
    )


def main() -> None:
    args = parse_args()
    try:
        from rfdetr import RFDETRNano
    except ImportError as error:
        raise SystemExit('Install dependencies first: pip install "rfdetr[train]"') from error
    RFDETRNano().train(**build_train_kwargs(args))
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m unittest tests.test_train -v`
Expected: PASS

- [ ] **Step 5: Run the full suite and commit**

```bash
git add train.py tests/test_train.py
git commit -m "feat: expose --grad-accum for RF-DETR training, extract testable build_train_kwargs"
```

---

### Task 5: `--limit`/`--log-every` smoke-test ergonomics for `train_mono3d_detr.py` (re-apply)

**Files:**
- Modify: `train_mono3d_detr.py`
- Modify: `tests/test_train_mono3d_detr.py`

**Interfaces:**
- Produces: `--limit INT` (truncates the dataset for fast smoke runs); `--log-every INT` (default `1`; prints per-iteration train loss and per-iteration valid-loss progress; `0` disables). `train_epoch(..., log_every=0)` and `evaluate(..., log_every=0)` gain this parameter.

- [ ] **Step 1: Write the failing tests**

Add to `tests/test_train_mono3d_detr.py`'s existing `TrainTest` (or equivalent) class: a test that runs `train_epoch`/`evaluate` with `log_every=1` on a 1-batch loader and captures stdout (`contextlib.redirect_stdout`), asserting it contains an `"iter 1/1"` line for training and a `"[valid] iter 1/1"` line for validation. Add to the args test class: `--limit 5` parses to `args.limit == 5` and default `args.limit is None`; default `args.log_every == 1`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m unittest tests.test_train_mono3d_detr -v`
Expected: FAIL (unrecognized arguments `--limit`/`--log-every`, or no stdout output)

- [ ] **Step 3: Implement in `train_mono3d_detr.py`**

Add `--limit` and `--log-every` (default `1`) to `parse_args`. In `run_training`, after constructing `dataset`, add: `if args.limit: dataset.samples = dataset.samples[:args.limit]`. Add a `log_every` parameter to `train_epoch` and `evaluate`; inside each loop, every `log_every`-th iteration (1-indexed), print a one-line progress message with the running average loss (training: include elapsed seconds/iteration; validation: average loss so far). Pass `args.log_every` from `run_training`'s calls to both functions.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m unittest tests.test_train_mono3d_detr -v`
Expected: PASS

- [ ] **Step 5: Run the full suite and commit**

```bash
git add train_mono3d_detr.py tests/test_train_mono3d_detr.py
git commit -m "feat: --limit/--log-every smoke-test ergonomics for Mono3D DETR training"
```

---

### Task 6: Per-class 2D NMS

**Files:**
- Modify: `mono3d_heads.py` (`decode_boxes`, `mono3d_heads.py:78-114`; new `nms_2d`)
- Modify: `mono3d_model.py` (`MonoDetr3D.predict`, `mono3d_model.py:49-61`)
- Modify: `tests/test_mono3d_heads.py`, `tests/test_mono3d_model.py`

**Interfaces:**
- Produces: `mono3d_heads.nms_2d(detections: list[dict], iou_threshold: float) -> list[dict]` (expects each dict to have `"class"`, `"score"`, `"box2d"=(x1,y1,x2,y2)`). `decode_boxes(...)`'s per-query dicts gain a `"box2d"` key (pixel-space xyxy) alongside the existing `"score"`, `"class"`, `"box"`.
- Consumes: nothing new.

- [ ] **Step 1: Write the failing test for `nms_2d`**

```python
class Nms2dTest(unittest.TestCase):
    def test_suppresses_overlapping_same_class_keeps_higher_score(self):
        dets = [
            {"class": 0, "score": 0.9, "box2d": (10, 10, 50, 50)},
            {"class": 0, "score": 0.8, "box2d": (12, 12, 52, 52)},  # near-duplicate
        ]
        kept = nms_2d(dets, iou_threshold=0.6)
        self.assertEqual(1, len(kept))
        self.assertEqual(0.9, kept[0]["score"])

    def test_keeps_both_when_different_classes_even_if_overlapping(self):
        dets = [
            {"class": 0, "score": 0.9, "box2d": (10, 10, 50, 50)},
            {"class": 1, "score": 0.8, "box2d": (12, 12, 52, 52)},
        ]
        self.assertEqual(2, len(nms_2d(dets, iou_threshold=0.6)))

    def test_keeps_both_same_class_non_overlapping(self):
        dets = [
            {"class": 0, "score": 0.9, "box2d": (0, 0, 10, 10)},
            {"class": 0, "score": 0.8, "box2d": (100, 100, 110, 110)},
        ]
        self.assertEqual(2, len(nms_2d(dets, iou_threshold=0.6)))
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m unittest tests.test_mono3d_heads.Nms2dTest -v`
Expected: FAIL (`nms_2d` not defined)

- [ ] **Step 3: Implement `nms_2d` and `_iou_xyxy` in `mono3d_heads.py`**

```python
def _iou_xyxy(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def nms_2d(detections, iou_threshold):
    """Per-class greedy 2D-IoU NMS. Each detection dict needs 'class', 'score', 'box2d'=(x1,y1,x2,y2)."""
    by_class = {}
    for d in detections:
        by_class.setdefault(d["class"], []).append(d)
    kept = []
    for items in by_class.values():
        items = sorted(items, key=lambda d: d["score"], reverse=True)
        chosen = []
        for item in items:
            if all(_iou_xyxy(item["box2d"], c["box2d"]) <= iou_threshold for c in chosen):
                chosen.append(item)
        kept.extend(chosen)
    return kept
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m unittest tests.test_mono3d_heads.Nms2dTest -v`
Expected: PASS

- [ ] **Step 5: Write the failing test for `decode_boxes` exposing `box2d`**

Extend the existing `DecodeTest` in `tests/test_mono3d_heads.py`: after calling `decode_boxes(...)`, assert `"box2d"` is a 4-tuple of floats present in `res[0][0]`, and that it's consistent with `out["boxes2d"]`'s normalized cxcywh scaled by `(IMG_W, IMG_H)` (compute the expected xyxy inline in the test from the known `box_h`/cx=cy=0.5/bw=0.1 fixture values already in `_outputs`).

- [ ] **Step 6: Run test to verify it fails**

Run: `.venv/bin/python -m unittest tests.test_mono3d_heads.DecodeTest -v`
Expected: FAIL (no `"box2d"` key)

- [ ] **Step 7: Add `box2d` to `decode_boxes`'s per-query output**

In `decode_boxes` (`mono3d_heads.py:78-114`), inside the `for n in range(N)` loop, compute the pixel-space xyxy from `outputs["boxes2d"][b, n]` (normalized cxcywh) and `img_w`/`img_h`, and add it to the appended dict:

```python
cx, cy, bw, bh = (float(t) for t in outputs["boxes2d"][b, n])
box2d = (
    (cx - bw / 2) * img_w, (cy - bh / 2) * img_h,
    (cx + bw / 2) * img_w, (cy + bh / 2) * img_h,
)
per.append({"score": float(score[b, n]), "class": int(cls[b, n]),
           "box": (h, w, l, x, y, zz, ry), "box2d": box2d})
```

- [ ] **Step 8: Run test to verify it passes**

Run: `.venv/bin/python -m unittest tests.test_mono3d_heads.DecodeTest -v`
Expected: PASS

- [ ] **Step 9: Write the failing test for `MonoDetr3D.predict()` applying NMS and stripping `box2d`**

Add to `tests/test_mono3d_model.py`: a test that monkeypatches `mono3d_heads.decode_boxes` (or constructs `outputs`/`ref_points` such that two queries land on the same class with heavily overlapping `box2d`) and asserts `predict()`'s output has fewer entries than `decode_boxes`'s raw output for that image, and that every returned dict's keys are exactly `{"score", "class", "box"}` (no `"box2d"` leaking out).

- [ ] **Step 10: Run test to verify it fails**

Run: `.venv/bin/python -m unittest tests.test_mono3d_model -v`
Expected: FAIL (no NMS applied yet, or `box2d` still present)

- [ ] **Step 11: Wire NMS into `MonoDetr3D.predict()`**

In `mono3d_model.py:56-61`, between the score-threshold filter and top-N capping, add the NMS call and strip `box2d` before returning:

```python
from mono3d_heads import Mono3DHeads, decode_boxes, depth_ensemble, nms_2d
...
out = []
for per in decoded:
    keep = [d for d in per if d["score"] >= score_thr]
    keep = nms_2d(keep, iou_threshold=0.6)
    keep.sort(key=lambda d: d["score"], reverse=True)
    out.append([{"score": d["score"], "class": d["class"], "box": d["box"]} for d in keep[:self.num_queries]])
return out
```

- [ ] **Step 12: Run test to verify it passes**

Run: `.venv/bin/python -m unittest tests.test_mono3d_model -v`
Expected: PASS

- [ ] **Step 13: Run the full suite and commit**

```bash
git add mono3d_heads.py mono3d_model.py tests/test_mono3d_heads.py tests/test_mono3d_model.py
git commit -m "feat: per-class 2D NMS in MonoDetr3D.predict() to remove duplicate boxes"
```

---

### Task 7: Depth embedding as a sine encoding of `depth_map` (MonoDETR-style)

**Files:**
- Modify: `mono3d_depth.py` (`DepthPredictor`, `mono3d_depth.py:28-43`)
- Modify: `tests/test_mono3d_depth.py`

**Interfaces:**
- Produces: `mono3d_depth._sine_depth_embed(depth_values: Tensor, channels: int) -> Tensor` (new, pure function: `[...] -> [..., channels]`). `DepthPredictor.forward(f)` keeps returning `(logits, depth_map, depth_embed)`, same shapes as before (`depth_embed: [B, channels, h, w]`); `DepthPredictor` no longer has an `embed_head` attribute (replaced by `embed_refine`).
- Consumes: nothing new; `mono3d_model.py`'s unpacking of the 3-tuple is unaffected.

- [ ] **Step 1: Write the failing tests for `_sine_depth_embed`**

```python
class SineDepthEmbedTest(unittest.TestCase):
    def test_different_depths_give_different_embeddings(self):
        out = _sine_depth_embed(torch.tensor([1.0, 50.0]), 8)
        self.assertEqual((2, 8), tuple(out.shape))
        self.assertFalse(torch.allclose(out[0], out[1]))

    def test_equal_depths_give_identical_embeddings(self):
        out = _sine_depth_embed(torch.tensor([3.0, 3.0]), 8)
        torch.testing.assert_close(out[0], out[1])
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m unittest tests.test_mono3d_depth.SineDepthEmbedTest -v`
Expected: FAIL (`_sine_depth_embed` not defined)

- [ ] **Step 3: Implement `_sine_depth_embed`**

```python
def _sine_depth_embed(depth_values, channels):
    """Continuous sinusoidal positional encoding of scalar metric depth values. [...] -> [..., channels]."""
    half = channels // 2
    omega = 1.0 / (10000 ** (torch.arange(half, device=depth_values.device, dtype=depth_values.dtype) / half))
    angles = depth_values.unsqueeze(-1) * omega
    return torch.cat([angles.sin(), angles.cos()], dim=-1)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m unittest tests.test_mono3d_depth.SineDepthEmbedTest -v`
Expected: PASS

- [ ] **Step 5: Write the failing test for `DepthPredictor`'s new embedding**

Extend the existing `DepthPredictor` test class: assert `depth_embed.shape == (B, channels, h, w)` for a forward pass (same as before — this should already pass once Step 7 lands, confirming no shape regression); assert `hasattr(dp, "embed_head") is False` and `hasattr(dp, "embed_refine") is True`.

- [ ] **Step 6: Run test to verify it fails**

Run: `.venv/bin/python -m unittest tests.test_mono3d_depth -v`
Expected: FAIL (`embed_head` still present)

- [ ] **Step 7: Replace `embed_head` with the sine encoding + `embed_refine` in `DepthPredictor`**

```python
class DepthPredictor(nn.Module):
    def __init__(self, channels=256, bins=80, depth_min=2.0, depth_max=60.0):
        super().__init__()
        self.bins, self.depth_min, self.depth_max = bins, depth_min, depth_max
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU(inplace=True),
        )
        self.logits_head = nn.Conv2d(channels, bins + 1, 1)
        self.embed_refine = nn.Conv2d(channels, channels, 1)

    def forward(self, f):
        h = self.body(f)
        logits = self.logits_head(h)
        depth_map = soft_argmax_depth(logits, self.bins, self.depth_min, self.depth_max)
        depth_embed = _sine_depth_embed(depth_map, h.shape[1]).permute(0, 3, 1, 2)
        depth_embed = self.embed_refine(depth_embed)
        return logits, depth_map, depth_embed
```

- [ ] **Step 8: Run test to verify it passes**

Run: `.venv/bin/python -m unittest tests.test_mono3d_depth -v`
Expected: PASS

- [ ] **Step 9: Run the full suite (including `mono3d_model`/`mono3d_decoder` tests, since they consume `depth_embed`) and commit**

Run: `.venv/bin/python -m unittest discover -s tests`

```bash
git add mono3d_depth.py tests/test_mono3d_depth.py
git commit -m "feat: depth embedding as a sine encoding of depth_map, replacing the disconnected embed_head"
```

---

### Task 8: Early stopping for Mono3D DETR training

**Files:**
- Modify: `train_mono3d_detr.py` (`parse_args`, `run_training`)
- Modify: `tests/test_train_mono3d_detr.py`

**Interfaces:**
- Produces: `--early-stopping-patience INT` (default `7`). `run_training` stops the epoch loop early when validation total loss hasn't improved for `patience` consecutive epochs; the existing best-checkpoint save behavior is unchanged.

- [ ] **Step 1: Write the failing tests**

Add a test that drives `run_training`'s epoch loop logic directly (or, if that's impractical without a full model, extract the early-stop decision into a small standalone helper — see Step 3 — and test that helper directly):

```python
class EarlyStopDecisionTest(unittest.TestCase):
    def test_stops_after_patience_epochs_without_improvement(self):
        losses = [1.0, 1.1, 1.2, 1.3, 1.1, 1.2, 1.3, 1.4, 1.5]  # improves once (epoch 1), then plateaus
        stop_epoch = None
        best, since_improve = float("inf"), 0
        for epoch, loss in enumerate(losses, start=1):
            if loss < best:
                best, since_improve = loss, 0
            else:
                since_improve += 1
                if since_improve >= 2:  # small patience for a fast test
                    stop_epoch = epoch
                    break
        self.assertEqual(3, stop_epoch)
```

(This test pins the *decision logic* in isolation; Step 3 implements the same logic inline in `run_training`, and Step 5's test exercises it through `run_training` itself with a tiny synthetic dataset/patience.)

Also add: `parse_args([...])["early_stopping_patience"] == 7` by default, and `== 2` when `--early-stopping-patience 2` is passed.

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m unittest tests.test_train_mono3d_detr -v`
Expected: FAIL (`--early-stopping-patience` unrecognized)

- [ ] **Step 3: Add the CLI flag and early-stop logic in `run_training`**

Add `parser.add_argument("--early-stopping-patience", type=int, default=7)` to `parse_args`. In `run_training`'s epoch loop:

```python
best, epochs_since_improve = float("inf"), 0
for epoch in range(1, args.epochs + 1):
    train_loss = train_epoch(...)
    valid_loss = evaluate(...) if valid_idx else train_loss
    print(f"epoch={epoch} train_loss={train_loss:.4f} valid_loss={valid_loss:.4f}")
    if valid_loss < best:
        best, epochs_since_improve = valid_loss, 0
        save_checkpoint(args.output, model, meta)
    else:
        epochs_since_improve += 1
        if epochs_since_improve >= args.early_stopping_patience:
            print(f"Early stopping at epoch {epoch} (no improvement for {args.early_stopping_patience} epochs)")
            break
return best
```

- [ ] **Step 4: Run the CLI-flag test to verify it passes**

Run: `.venv/bin/python -m unittest tests.test_train_mono3d_detr -v`
Expected: PASS

- [ ] **Step 5: Write and pass an integration test through `run_training` with `--early-stopping-patience 2` and a synthetic non-improving stub, confirming it stops before `--epochs`'s budget and the saved checkpoint matches the best epoch** (reuse this file's existing stub `feature_fn`/`proposal_fn` injection pattern; set `--epochs` to something larger than `2 + the epoch of first improvement` so the test can tell early stopping fired rather than the budget running out).

- [ ] **Step 6: Run the full suite and commit**

```bash
git add train_mono3d_detr.py tests/test_train_mono3d_detr.py
git commit -m "feat: early stopping for Mono3D DETR training (patience 7)"
```

---

### Task 9: Non-square `Mono3DDetrDataset`

**Files:**
- Modify: `mono3d_data.py` (`Mono3DDetrDataset.__init__`, `Mono3DDetrDataset.__getitem__`; `mono3d_data.py:58-131`)
- Modify: `tests/test_mono3d_data.py`

**Interfaces:**
- Produces: `Mono3DDetrDataset(..., feature_size: tuple[int,int], image_size: int | tuple[int,int] = (384, 1280), ...)` — `image_size` accepts **either** a single `int` (legacy/square, normalized to `(size, size)`) **or** a `(height, width)` tuple; `self.image_size` is always stored as a normalized `(height, width)` tuple. This keeps `tests/test_mono3d_data.py`'s existing fixture helper (`dataset(root, **kw)` at `tests/test_mono3d_data.py:29`, which always passes `image_size=48` as a plain int) working unchanged — do not edit that helper.
- Consumes: nothing new (`rescale_p2` and `horizontal_flip` already take/derive `(width, height)`/shape-based sizes correctly and need no change).

- [ ] **Step 1: Write the failing test for a non-square sample**

Add to `tests/test_mono3d_data.py` (build the synthetic image/label/calib fixture the same way the file's existing tests already do, with a non-square source image, e.g. `100x50` original pixels):

```python
def test_non_square_image_size_resizes_to_height_width(self):
    dataset = Mono3DDetrDataset(image_dir, label_dir, calib_dir, feature_size=(4, 12),
                                image_size=(32, 96))  # (height, width)
    sample = dataset[0]
    self.assertEqual((3, 32, 96), tuple(sample["image"].shape))
    self.assertEqual((4, 12), tuple(sample["depth_map_target"].shape))
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m unittest tests.test_mono3d_data -v`
Expected: FAIL (current code treats `image_size` as a single int and does a square resize)

- [ ] **Step 3: Update `Mono3DDetrDataset` to a `(height, width)` tuple `image_size`**

In `__init__` (`mono3d_data.py:58-62`), change the signature's default from `image_size: int = 384` to `image_size: int | tuple[int, int] = (384, 1280)`; normalize it so `self.image_size` is always a `(height, width)` tuple regardless of which form was passed:
```python
self.image_size = (image_size, image_size) if isinstance(image_size, int) else tuple(image_size)
```
This keeps the existing test fixture's `image_size=48` (a plain int) working — it normalizes to `(48, 48)`, identical to today's behavior.

In `__getitem__` (`mono3d_data.py:95-131`), replace:
```python
size = self.image_size
with Image.open(s["image"]) as source:
    pixels = source.convert("RGB").resize((size, size))
    image = torch.tensor(bytearray(pixels.tobytes()), dtype=torch.float32).view(size, size, 3)
```
with:
```python
size_h, size_w = self.image_size
with Image.open(s["image"]) as source:
    pixels = source.convert("RGB").resize((size_w, size_h))  # PIL takes (width, height)
    image = torch.tensor(bytearray(pixels.tobytes()), dtype=torch.float32).view(size_h, size_w, 3)
```
and update the `rescale_p2(s["p2"], (w, h), (size, size))` call to `rescale_p2(s["p2"], (w, h), (size_w, size_h))` (its `in_size` param is documented `(W, H)`, so pass the width first).

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m unittest tests.test_mono3d_data -v`
Expected: PASS

- [ ] **Step 5: Confirm `horizontal_flip` needs no change**

Run the existing flip tests (`tests.test_mono3d_data -k flip` or the relevant test class) to confirm `horizontal_flip`'s `width_in = float(sample["image"].shape[-1])` already works unchanged for a non-square sample (it reads the actual tensor width, not a hardcoded square size). No code change expected here — this step is a confirmation, not an edit.

- [ ] **Step 6: Run the full suite and commit**

```bash
git add mono3d_data.py tests/test_mono3d_data.py
git commit -m "feat: Mono3DDetrDataset takes a (height, width) image_size, no longer forces square"
```

---

### Task 10: Non-square resolution through train/eval/infer, and `infer_3d.py` arch dispatch (re-apply)

**Files:**
- Modify: `train_mono3d_detr.py` (`parse_args`, `run_training`)
- Modify: `eval_3d.py` (`_images_b`, `decode_arch_b`)
- Modify: `infer_3d.py` (full arch dispatch re-add)
- Modify: `tests/test_train_mono3d_detr.py`, `tests/test_eval_3d.py`, `tests/test_infer_3d.py`

**Interfaces:**
- Consumes: Task 9's `Mono3DDetrDataset(..., image_size: tuple[int,int])`.
- Produces: `train_mono3d_detr.parse_args` sets `args.image_size = (args.image_height, args.image_width)` (default `(384, 1280)`); checkpoints store `meta["image_size"]` as that tuple. `eval_3d._images_b`/`infer_3d._predict_arch_b` read `state["image_size"]`, accepting **either** a legacy single `int` (old checkpoints, treated as square) **or** a `(height, width)` tuple/list, for backward compatibility. `infer_3d.py` regains `_predict_arch_a`/`_predict_arch_b` dispatch (as previously built, adapted for the tuple size).

- [ ] **Step 1: Write the failing test for `train_mono3d_detr.py`'s new CLI**

```python
def test_default_image_size_is_height_384_width_1280(self):
    args = parse_args(["--rfdetr-checkpoint", "x"])
    self.assertEqual((384, 1280), args.image_size)

def test_image_height_width_flags_override(self):
    args = parse_args(["--rfdetr-checkpoint", "x", "--image-height", "288", "--image-width", "960"])
    self.assertEqual((288, 960), args.image_size)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m unittest tests.test_train_mono3d_detr -v`
Expected: FAIL (`args.image_size` is still `384`, an int)

- [ ] **Step 3: Replace the hardcoded square constant in `train_mono3d_detr.py`**

Remove `args.image_size, args.num_queries, args.decoder_layers = 384, 50, 3`. Add:
```python
p.add_argument("--image-height", type=int, default=384)
p.add_argument("--image-width", type=int, default=1280)
```
and, after parsing:
```python
args.image_size = (args.image_height, args.image_width)
args.num_queries, args.decoder_layers = 50, 3
```
`run_training` already passes `image_size=args.image_size` into `Mono3DDetrDataset(...)` and stores `meta["image_size"]` — both now naturally carry the tuple; no further change needed there.

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m unittest tests.test_train_mono3d_detr -v`
Expected: PASS

- [ ] **Step 5: Write the failing test for `eval_3d.py`'s tuple + legacy-int handling**

Update `tests/test_eval_3d.py`'s `TestArchB._setup` to save `"image_size": (32, 32)` (a tuple, keeping the fixture's square geometry so existing numeric assertions don't need to change) instead of the current plain `32`, and add one new test using a **legacy int** `"image_size": 32` confirming `_images_b` still works (backward compatibility with checkpoints saved before this change).

- [ ] **Step 6: Run test to verify it fails**

Run: `.venv/bin/python -m unittest tests.test_eval_3d -v`
Expected: FAIL (`int(state.get("image_size", 384))` chokes on a tuple, or the new legacy test doesn't exist yet)

- [ ] **Step 7: Update `_images_b`/`decode_arch_b` in `eval_3d.py` for tuple-or-int `image_size`**

```python
size = state.get("image_size", (384, 1280))
size_h, size_w = (size, size) if isinstance(size, int) else tuple(size)
...
resized = image.resize((size_w, size_h))
pixels = torch.tensor(bytearray(resized.tobytes()), dtype=torch.float32).view(size_h, size_w, 3)
pixels = pixels.permute(2, 0, 1).div_(255).unsqueeze(0).to(dev)
p2_in = rescale_p2(p2, (width, height), (size_w, size_h))
preds = decode_arch_b(model, feature_fn, proposal_fn, pixels, p2_in, classes,
                      (size_h, size_w), args.score_thr, feature_mode)
```
(`decode_arch_b` itself is unchanged — it already treats `image_size` as an opaque `(h, w)`-ish tuple it forwards to `model.predict`.)

- [ ] **Step 8: Run test to verify it passes**

Run: `.venv/bin/python -m unittest tests.test_eval_3d -v`
Expected: PASS

- [ ] **Step 9: Re-add `infer_3d.py`'s arch dispatch**

Rewrite `infer_3d.py` to dispatch on `state.get("arch", "a")`, exactly mirroring `eval_3d.py`'s pattern:
- `_predict_arch_a(args, state, selected_device, image, p2, image_width, image_height)`: the current (approach-A) body of `main()`, moved out unchanged, returning a list of `(dims, location, yaw, score, name)` tuples instead of drawing directly.
- `_predict_arch_b(args, state, selected_device, image, p2, image_width, image_height)`: builds `MonoDetr3D` from checkpoint meta (mean_dims dict-or-list normalized to a classes-ordered list, same as `eval_3d._images_b`), resolves `image_size` the same tuple-or-int way as Step 7, resizes the image to `(size_w, size_h)`, rescales `p2`, and calls `eval_3d._make_b_fns`/`eval_3d.decode_arch_b` (import both from `eval_3d`) so the inference path matches the evaluation path exactly.
- `main()`: loads the checkpoint, dispatches to whichever `_predict_arch_*` based on `state.get("arch", "a")`, then runs the existing `project_cuboid`/`draw_cuboid`/save loop over the returned uniform tuples (unchanged from the pre-regression version already proven to work).

- [ ] **Step 10: Write the failing arch-b tests**

Re-add the three tests previously written for this feature: `test_predict_arch_b_returns_dims_location_yaw_score_name`, `test_predict_arch_b_normalizes_dict_mean_dims`, `test_main_draws_cuboid_for_arch_b_checkpoint` (monkeypatching `MonoDetr3D.predict` and `eval_3d._make_b_fns`, as in `tests/test_eval_3d.py`'s `TestArchB`). Use a tuple `"image_size"` in each test's checkpoint state.

- [ ] **Step 11: Run tests to verify they fail, then implement until they pass**

Run: `.venv/bin/python -m unittest tests.test_infer_3d -v`
Expected: FAIL, then PASS once Step 9's implementation is in place.

- [ ] **Step 12: Run the full suite and commit**

```bash
git add train_mono3d_detr.py eval_3d.py infer_3d.py tests/test_train_mono3d_detr.py tests/test_eval_3d.py tests/test_infer_3d.py
git commit -m "feat: non-square (height, width) resolution through train/eval/infer; re-add infer_3d arch dispatch"
```

---

### Task 11: Letterbox wrapper for the frozen RF-DETR/DINOv2 branch (always-on, no-op when square)

RF-DETR/DINOv2 only accepts square input. Since `image_size` defaults to the
non-square `(384, 1280)` (Task 10), the very first call into the frozen
backbone — even the feature-grid discovery in `run_training` — crashes
without this wrapper. There is no flag and no "if it fails" branch: the
wrapper is applied unconditionally at the two places the frozen adapter and
proposal source are constructed, and it is mathematically a no-op whenever
`H == W` (top=left=0, scale=1), so every existing square-resolution
checkpoint, test, and code path is unaffected.

**Files:**
- Create: `mono3d_letterbox.py`
- Modify: `eval_3d.py` (`_make_b_fns`, `eval_3d.py:60-67` — this is the single choke point `_images_b` and, via Task 10, `infer_3d.py`'s `_predict_arch_b` both call, so wrapping here covers eval and inference automatically)
- Modify: `train_mono3d_detr.py` (`main`, `train_mono3d_detr.py:149-152` — its own separate adapter/source construction)
- Test: `tests/test_mono3d_letterbox.py`

**Interfaces:**
- Produces: `letterbox_to_square(images: Tensor[B,3,H,W]) -> (padded: Tensor[B,3,S,S], orig_hw: tuple[int,int,int,int])` where `orig_hw = (top, left, H, W)` and `S = max(H, W)`; `crop_from_letterbox(feature_map: Tensor[B,C,S,S], orig_hw, feature_size: tuple[int,int]) -> Tensor[B,C,fh,fw]`; `unletterbox_boxes(boxes_cxcywh_norm: Tensor[...,4], orig_hw) -> Tensor[...,4]` (same shape, renormalized to the true `(H, W)` frame); `wrap_feature_fn(feature_fn: Callable[[Tensor], Tensor]) -> Callable[[Tensor], Tensor]` (pads to square before calling, crops/resamples the returned feature map back to the true aspect ratio); `wrap_proposal_fn(proposal_fn: Callable[[Tensor], list[dict]]) -> Callable[[Tensor], list[dict]]` (pads to square before calling, un-letterboxes each returned dict's `"boxes2d"`).
- Consumes: nothing new.

- [ ] **Step 1: Write the failing test for `letterbox_to_square`**

```python
class LetterboxTest(unittest.TestCase):
    def test_pads_to_square_centered(self):
        images = torch.ones(1, 3, 4, 10)  # H=4, W=10 -> square side 10
        padded, orig_hw = letterbox_to_square(images)
        self.assertEqual((1, 3, 10, 10), tuple(padded.shape))
        self.assertEqual((3, 0, 4, 10), orig_hw)  # top=(10-4)//2=3, left=0
        self.assertTrue(torch.all(padded[:, :, 3:7, :] == 1.0))
        self.assertTrue(torch.all(padded[:, :, :3, :] == 0.0))
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m unittest tests.test_mono3d_letterbox -v`
Expected: FAIL (module not found)

- [ ] **Step 3: Implement `letterbox_to_square`**

```python
import torch
import torch.nn.functional as F


def letterbox_to_square(images):
    """Pad a [B,3,H,W] batch to a centered square [B,3,S,S] (S=max(H,W)), zero-padded.

    Returns (padded, (top, left, H, W)) so crop_from_letterbox can invert it.
    """
    b, c, h, w = images.shape
    s = max(h, w)
    top, left = (s - h) // 2, (s - w) // 2
    out = images.new_zeros(b, c, s, s)
    out[:, :, top:top + h, left:left + w] = images
    return out, (top, left, h, w)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m unittest tests.test_mono3d_letterbox -v`
Expected: PASS

- [ ] **Step 5: Write the failing test for `crop_from_letterbox`**

```python
def test_crop_from_letterbox_matches_target_feature_size(self):
    feature_map = torch.rand(1, 4, 10, 10)  # square grid from a padded 10x10 image
    out = crop_from_letterbox(feature_map, (3, 0, 4, 10), feature_size=(2, 5))
    self.assertEqual((1, 4, 2, 5), tuple(out.shape))
```

- [ ] **Step 6: Run test to verify it fails**

Run: `.venv/bin/python -m unittest tests.test_mono3d_letterbox -v`
Expected: FAIL (`crop_from_letterbox` not defined)

- [ ] **Step 7: Implement `crop_from_letterbox`**

```python
def crop_from_letterbox(feature_map, orig_hw, feature_size):
    """Crop a square feature map back to the true (H, W) region, then resample to feature_size."""
    top, left, h, w = orig_hw
    s = feature_map.shape[-1]
    scale = s / max(h, w)
    ft, fl = round(top * scale), round(left * scale)
    fh_crop, fw_crop = max(1, round(h * scale)), max(1, round(w * scale))
    cropped = feature_map[:, :, ft:ft + fh_crop, fl:fl + fw_crop]
    return F.interpolate(cropped, size=feature_size, mode="bilinear", align_corners=False)
```

- [ ] **Step 8: Run test to verify it passes**

Run: `.venv/bin/python -m unittest tests.test_mono3d_letterbox -v`
Expected: PASS

- [ ] **Step 9: Write the failing test for `unletterbox_boxes`**

```python
def test_box_at_true_frame_center_round_trips(self):
    # True frame is 4 (H) x 10 (W); its center, as a box, is cx=0.5,cy=0.5,w=0.2,h=0.5 in the TRUE frame.
    orig_hw = (3, 0, 4, 10)  # top=3,left=0,H=4,W=10, S=10
    # Same box expressed normalized to the padded 10x10 square frame:
    # true pixel box: cx=5,cy=2,w=2,h=2 -> padded pixel: cx=5,cy=2+3=5,w=2,h=2 -> normalized /10
    padded_box = torch.tensor([[0.5, 0.5, 0.2, 0.2]])
    out = unletterbox_boxes(padded_box, orig_hw)
    torch.testing.assert_close(out, torch.tensor([[0.5, 0.5, 0.2, 0.5]]), atol=1e-5, rtol=0)
```

- [ ] **Step 10: Run test to verify it fails**

Run: `.venv/bin/python -m unittest tests.test_mono3d_letterbox -v`
Expected: FAIL (`unletterbox_boxes` not defined)

- [ ] **Step 11: Implement `unletterbox_boxes`**

```python
def unletterbox_boxes(boxes_cxcywh_norm, orig_hw):
    """Convert normalized cxcywh boxes from the padded square frame to the true (H, W) frame."""
    top, left, h, w = orig_hw
    s = max(h, w)
    cx, cy, bw, bh = boxes_cxcywh_norm.unbind(-1)
    px, py, pw, ph = cx * s, cy * s, bw * s, bh * s
    out_cx, out_cy = (px - left) / w, (py - top) / h
    out_w, out_h = pw / w, ph / h
    return torch.stack([out_cx, out_cy, out_w, out_h], dim=-1)
```

- [ ] **Step 12: Run test to verify it passes**

Run: `.venv/bin/python -m unittest tests.test_mono3d_letterbox -v`
Expected: PASS

- [ ] **Step 13: Write the failing tests for `wrap_feature_fn`**

```python
class WrapFeatureFnTest(unittest.TestCase):
    def test_square_input_is_a_no_op(self):
        calls = []
        def feature_fn(padded):
            calls.append(tuple(padded.shape))
            return torch.rand(1, 4, 10, 10)
        out = wrap_feature_fn(feature_fn)(torch.rand(1, 3, 20, 20))
        self.assertEqual([(1, 3, 20, 20)], calls)  # already square -> padded == original shape
        self.assertEqual((1, 4, 10, 10), tuple(out.shape))

    def test_non_square_input_pads_square_before_calling_and_crops_proportionally(self):
        calls = []
        def feature_fn(padded):
            calls.append(tuple(padded.shape))
            return torch.rand(1, 4, 10, 10)  # square grid from the padded square image
        out = wrap_feature_fn(feature_fn)(torch.rand(1, 3, 4, 10))  # H=4, W=10 -> S=10
        self.assertEqual([(1, 3, 10, 10)], calls)  # fed a padded square, not the raw 4x10
        self.assertEqual((1, 4, 4, 10), tuple(out.shape))  # cropped back to H:W == 4:10 proportion
```

- [ ] **Step 14: Run tests to verify they fail**

Run: `.venv/bin/python -m unittest tests.test_mono3d_letterbox.WrapFeatureFnTest -v`
Expected: FAIL (`wrap_feature_fn` not defined)

- [ ] **Step 15: Implement `wrap_feature_fn`**

```python
def wrap_feature_fn(feature_fn):
    """Pad to square before calling a frozen square-only feature extractor; crop the
    returned square feature grid back to the input's true (proportional) aspect ratio.
    A no-op whenever the input is already square."""
    def wrapped(images):
        padded, orig_hw = letterbox_to_square(images)
        square_feat = feature_fn(padded)
        top, left, h, w = orig_hw
        s = max(h, w)
        side = square_feat.shape[-1]
        feature_size = (max(1, round(side * h / s)), max(1, round(side * w / s)))
        return crop_from_letterbox(square_feat, orig_hw, feature_size)
    return wrapped
```

- [ ] **Step 16: Run tests to verify they pass**

Run: `.venv/bin/python -m unittest tests.test_mono3d_letterbox.WrapFeatureFnTest -v`
Expected: PASS

- [ ] **Step 17: Write the failing tests for `wrap_proposal_fn`**

```python
class WrapProposalFnTest(unittest.TestCase):
    def test_square_input_is_a_no_op(self):
        calls = []
        def proposal_fn(padded):
            calls.append(tuple(padded.shape))
            return [{"boxes2d": torch.tensor([[0.5, 0.5, 0.2, 0.2]]), "scores": torch.tensor([0.9]),
                    "classes": torch.tensor([0])}]
        out = wrap_proposal_fn(proposal_fn)(torch.rand(1, 3, 20, 20))
        self.assertEqual([(1, 3, 20, 20)], calls)
        torch.testing.assert_close(out[0]["boxes2d"], torch.tensor([[0.5, 0.5, 0.2, 0.2]]))

    def test_non_square_input_unletterboxes_boxes2d(self):
        def proposal_fn(padded):
            return [{"boxes2d": torch.tensor([[0.5, 0.5, 0.2, 0.2]]), "scores": torch.tensor([0.9]),
                    "classes": torch.tensor([0])}]
        out = wrap_proposal_fn(proposal_fn)(torch.rand(1, 3, 4, 10))  # H=4, W=10 -> S=10
        # Same box math as test_box_at_true_frame_center_round_trips in Step 9.
        torch.testing.assert_close(out[0]["boxes2d"], torch.tensor([[0.5, 0.5, 0.2, 0.5]]), atol=1e-5, rtol=0)
```

- [ ] **Step 18: Run tests to verify they fail**

Run: `.venv/bin/python -m unittest tests.test_mono3d_letterbox.WrapProposalFnTest -v`
Expected: FAIL (`wrap_proposal_fn` not defined)

- [ ] **Step 19: Implement `wrap_proposal_fn`**

```python
def wrap_proposal_fn(proposal_fn):
    """Pad to square before calling a frozen square-only proposal source; un-letterbox
    each returned detection's boxes2d back to the input's true frame. A no-op whenever
    the input is already square."""
    def wrapped(images):
        padded, orig_hw = letterbox_to_square(images)
        detections = proposal_fn(padded)
        out = []
        for det in detections:
            det = dict(det)
            det["boxes2d"] = unletterbox_boxes(det["boxes2d"], orig_hw)
            out.append(det)
        return out
    return wrapped
```

- [ ] **Step 20: Run tests to verify they pass**

Run: `.venv/bin/python -m unittest tests.test_mono3d_letterbox.WrapProposalFnTest -v`
Expected: PASS

- [ ] **Step 21: Apply the wrappers unconditionally in `eval_3d._make_b_fns`**

```python
def _make_b_fns(args, dev):
    """Real frozen feature adapter and RF-DETR proposal source (replaceable in tests),
    letterbox-wrapped since RF-DETR/DINOv2 only accepts square input."""
    from mono3d_encoder import RFDETRProposalSource
    from mono3d_letterbox import wrap_feature_fn, wrap_proposal_fn
    from monocular_3d import RFDETRDinoAdapter

    adapter = RFDETRDinoAdapter(args.rfdetr_checkpoint).to(dev).eval()
    source = RFDETRProposalSource(args.rfdetr_checkpoint)
    return wrap_feature_fn(adapter), wrap_proposal_fn(source)
```

Run the existing `tests.test_eval_3d` suite (`_make_b_fns` is monkeypatched/replaced in those tests, so this change should not break anything) to confirm.

- [ ] **Step 22: Apply the wrappers unconditionally in `train_mono3d_detr.py`'s `main()`**

```python
def main() -> None:
    args = parse_args()
    try:
        import torch  # noqa: F401
        from mono3d_encoder import RFDETRProposalSource
        from mono3d_letterbox import wrap_feature_fn, wrap_proposal_fn
        from monocular_3d import RFDETRDinoAdapter
    except ImportError as error:
        raise SystemExit("Install dependencies first: pip install -r requirements.txt") from error
    dev = args.device or device()
    adapter = RFDETRDinoAdapter(args.rfdetr_checkpoint).to(dev).eval()
    source = RFDETRProposalSource(args.rfdetr_checkpoint)
    run_training(args, wrap_feature_fn(adapter), wrap_proposal_fn(source))
```

Note this also fixes `run_training`'s feature-grid discovery call (`f0 = feature_fn(dataset[0]["image"].unsqueeze(0).to(dev))`): because `feature_fn` is now the wrapped version, that very first call already pads/crops correctly instead of handing a `(384, 1280)` tensor straight to the square-only backbone.

- [ ] **Step 23: Run the full suite and commit**

```bash
git add mono3d_letterbox.py eval_3d.py train_mono3d_detr.py tests/test_mono3d_letterbox.py
git commit -m "feat: always-on letterbox wrapper so the square-only frozen RF-DETR/DINOv2 backbone can take (384, 1280) input"
```
