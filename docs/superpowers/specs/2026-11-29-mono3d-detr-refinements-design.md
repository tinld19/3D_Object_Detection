# Mono3D DETR (Approach B) Refinements — Design

## Intent and why

The first end-to-end training run of approach B (MonoDETR-style, RF-DETR-backed
3D detector, see `docs/superpowers/specs/2026-11-15-monodetr-rfdetr-3d-design.md`)
surfaced four real problems once run on actual KITTI data and a real
checkpoint:

1. **Duplicate 3D boxes on the same object** (confirmed from a rendered sample):
   the decoder has no mechanism to suppress near-duplicate high-confidence
   queries at inference.
2. **Pedestrian/Cyclist are not learned well.** 3D detection cannot exceed what
   2D proposals find, and RF-DETR's own proposals are currently trained with 8
   raw KITTI classes (most irrelevant) at a resolution that disadvantages small,
   thin objects.
3. **Training runs the full epoch budget with no early exit**, even once the
   validation loss has clearly plateaued (observed epoch 14→15: valid loss
   barely moves while train loss keeps dropping — early sign of overfit).
4. **Depth embedding does not match the intended MonoDETR mechanism**: the
   current `embed_head` is a plain Conv1x1 on the depth predictor's shared
   trunk, with no architectural link to the predicted depth distribution.

This design fixes all four, restricts the model to the three classes the
thesis actually reports on, and switches the input aspect ratio to match
KITTI's native shape instead of a square crop.

## Goals

- Model predicts and is evaluated on exactly `Car, Pedestrian, Cyclist`.
- No duplicate 3D boxes for the same physical object at inference.
- RF-DETR 2D proposals are retrained to recall Pedestrian/Cyclist better.
- 3D training stops automatically once validation loss plateaus.
- Depth positional embedding is a continuous function of the predicted
  metric depth (MonoDETR-style), not an architecturally-disconnected head.
- Input keeps KITTI's native aspect ratio (no squeeze/stretch distortion).

## Non-goals

- Changing the depth **loss** formula. It stays the existing per-query
  Laplacian NLL on metric (meter) depth, confirmed explicitly: depth stays
  metric, not relative/scale-normalized.
- Oversampling the Mono3D (B) training set itself — oversampling is scoped to
  RF-DETR's COCO export only, since the immediate bottleneck named is 2D
  recall, not B's own set-loss balance (which already normalizes by `num_gt`
  per batch, unlike RF-DETR's internal loss).
- Reworking `kitti_eval.py`'s own metric/AP definition, or its known
  DontCare-suppression limitation (`LIMITATIONS` in `eval_3d.py`) — unrelated
  to this round of fixes.
- Any change to approach A (`monocular_3d.py`, `train.py`, `infer_3d.py`'s
  arch-a path, `eval_3d.py`'s arch-a path) beyond what's unavoidably shared
  (e.g. `prepare_dataset.py`'s class filter/merge, since both approaches
  consume its COCO export).

## Anti-goals

- Don't silently keep training 8 classes "for compatibility" — a class the
  model predicts but the thesis never reports on is wasted capacity and
  confuses the eval story.
- Don't fold the duplicate-box fix into a decoder/training change (e.g. more
  layers, longer training, de-noising queries) when a correctness-level,
  inference-only fix (NMS) solves the observed symptom directly and cheaply.
- Don't make RF-DETR's own training resolution non-square — the library
  enforces square (`resolution` must be an int divisible by
  `patch_size * num_windows`); don't fight that.

## Constraints found while reading the code

- `MonoDetr3D.predict()` (`mono3d_model.py`) has no de-duplication step
  between score-thresholding and top-N selection.
- `_labels()` (`prepare_dataset.py`) only drops `DontCare`; everything else
  (`Van, Truck, Tram, Misc, Person_sitting`) currently reaches both RF-DETR's
  COCO export and `Mono3DDetrDataset.classes` (sorted-unique over all parsed
  labels).
- `rfdetr`'s `RFDETRNano.train(resolution=...)` only accepts a single
  positive int (square); `predict(shape=(h, w))` accepts a rectangular
  `(height, width)` at inference, and the DINOv2 backbone
  (`rfdetr/models/backbone/dinov2.py`) has `interpolate_pos_encoding`, so
  feeding it a non-square tensor for frozen feature/proposal extraction is
  plausible but unverified — this needs a runtime check, not an assumption.
- `384×384` is hard-coded at the following sites and must all change together:
  `mono3d_data.py` (`Mono3DDetrDataset.__getitem__`'s resize, `image_size: int`
  field), `train_mono3d_detr.py` (`args.image_size = 384`, a single int),
  `eval_3d.py`'s `_images_b` (arch-b resize) and checkpoint's stored
  `image_size`, `infer_3d.py`'s `_predict_arch_b`. `MonoDetr3D.forward/predict`
  itself is already resolution-agnostic (`image_size` is already a tuple
  there) — only the data/eval/infer plumbing assumes square.
- `train_mono3d_detr.py` has no early-stopping; it only tracks and saves the
  best-so-far checkpoint by validation loss (`train_mono3d_detr.py:129-137`).
- `rfdetr`'s `train()` exposes no per-class loss weight / focal-alpha kwarg —
  the only practical lever against Pedestrian/Cyclist scarcity is data
  (class filtering + oversampling), not a loss-side knob.
- `_write_split` (`prepare_dataset.py:63-95`) copies each source image once
  under its original filename and emits one COCO `images` entry per copy;
  naively emitting multiple `images` entries pointing at the same
  `file_name` for oversampling is an unverified assumption about the
  training loader — duplicating under a distinct filename is the safe
  default.

## Approaches considered

### Duplicate-box fix
- **A. Post-hoc NMS in `predict()`** (chosen): per-class greedy 2D-IoU NMS on
  the already-decoded boxes, before top-N. Cheap, inference-only, doesn't
  touch training or the loss.
- B. Train longer / deepen the decoder so queries learn to self-suppress the
  way vanilla DETR does over hundreds of epochs. Rejected: our queries are
  proposal-seeded per image (no stable global query identity across images),
  so the mechanism vanilla DETR relies on for implicit dedup doesn't
  transfer; this would be a slow, unreliable fix for what NMS solves
  directly.

### Depth embedding
- **A. Continuous sine positional encoding of the scalar `depth_map`**
  (chosen, settled in conversation): `depth_embed = refine(sine(depth_map))`.
  Exact, consistent with the scalar `d_map` used elsewhere
  (`sample_depth_at`), cheap, and the standard "encode a continuous position"
  construction.
- B. Probability-weighted sum of a per-bin sine table
  (`Σ p_i · sine(bin_value_i)`). Preserves multi-modal uncertainty at
  depth-discontinuity pixels but is inconsistent with the single scalar
  `d_map` used by the ensemble elsewhere (Jensen gap), and multi-modal
  pixels are rare enough in KITTI's foreground masks not to justify it.
- C. Freely-learned per-bin embedding table, no tie to metric depth at all
  (the design's first draft). Rejected: contradicts the explicit requirement
  to keep the depth branch metric throughout; the network would have to
  relearn depth adjacency from scratch with no inductive bias.

### Resolution
- **384×1280** (chosen): closely matches KITTI's native ~1242×375 aspect
  (no distortion), and the RTX 4090's 24GB has ample headroom (RF-DETR
  fusion training measured ~8.5GB at batch 16 square 384).
- B. 288×960 (same aspect, lower VRAM). Rejected given the headroom actually
  observed; kept as the fallback if 384×1280 OOMs in practice.

### Class policy
- **Drop Van/Truck/Tram/Misc; merge Person_sitting → Pedestrian** (chosen):
  Person_sitting is the same physical object class as Pedestrian, just a
  pose variant, so merging recovers otherwise-wasted minority-class data for
  free. Van/Truck/Tram/Misc are geometrically distinct enough (size,
  typical pose) that merging them into Car would corrupt Car's box-size
  statistics (`mean_dims`) rather than help it.
- B. Keep all 8 classes, only change what's *reported*. Rejected: explicitly
  what the user ruled out — "model chỉ cần học và predict 3 classes."

### Oversampling
- **Repeat-factor sampling (RFS-style) on RF-DETR's COCO export**: for each
  image, a repeat factor based on how rare the rarest class it contains is,
  capped to avoid extreme duplication of a handful of images. Left to the
  builder to pick the exact formula/threshold/cap (see below) — the
  direction (data-driven repeat factor, not a single hardcoded multiplier)
  is the decision; the constants are not load-bearing enough to need the
  thesis author's sign-off.

## Decisions made (author, in conversation)

1. **Class set**: train/predict/evaluate exactly `Car, Pedestrian, Cyclist`.
   `Person_sitting` merges into `Pedestrian`; `Van, Truck, Tram, Misc` are
   dropped (treated as absent, not as a DontCare/ignore region — for a
   closed 3-class set-prediction model, an unmatched query over a dropped
   class is correctly pushed to background, which is the wanted behavior).
   Applied identically to RF-DETR's COCO export and `Mono3DDetrDataset`, via
   one shared class-map constant so the two training pipelines can't drift
   apart on class policy.
2. **Reporting**: Car is the headline/primary class in the thesis writeup;
   Pedestrian/Cyclist are reported as secondary. This is a reporting
   convention, not a code change — `eval_3d.py` already produces a
   per-class table.
3. **NMS**: per-class greedy 2D-IoU NMS, threshold 0.6, added in
   `MonoDetr3D.predict()` after score-thresholding and before top-N capping.
4. **Depth loss formula**: unchanged (Laplacian NLL, metric/meters). Explicit
   author call: no relative/SILog-style normalization.
5. **Depth embedding**: replace `embed_head` with a sine positional encoding
   of the scalar `depth_map` plus a small learned `Conv2d(C,C,1)` refinement
   (see Approaches → Depth embedding, option A). No per-bin table, no
   dependency on the full probability distribution.
6. **Early stopping (B training)**: monitor validation total loss, patience
   7 (of up to 30 epochs), on top of the existing best-checkpoint-by-valid-
   loss save logic (unchanged).
7. **Resolution**: switch B's input from square 384×384 to 384×1280
   (height×width), matching KITTI's native aspect ratio. Fallback to
   288×960 only if 384×1280 is infeasible on the 4090 in practice (VRAM).
   Native aspect ratio is a **hard requirement**, not best-effort: if the
   runtime smoke-test shows the frozen RF-DETR/DINOv2 backbone produces
   corrupted/degenerate features on a non-square tensor (an architectural
   failure, not an OOM), the fallback is to **letterbox/pad** the
   384×1280-derived image to a square canvas for the frozen
   feature/proposal-extraction step only (no squeeze/stretch distortion),
   then crop/resample that step's output feature map back to the true
   384×1280-derived feature grid before it reaches the rest of B
   (`TrainableEncoder` onward). Plain square-384 resize (with distortion) is
   explicitly ruled out as a fallback.
8. **RF-DETR 2D retrain**: retrain on the 3-class, merged label set, with
   repeat-factor oversampling favoring images containing Pedestrian/Cyclist.
   Progress must be judged by per-class AP40 from our own `kitti_eval.py`,
   not RF-DETR's internal "Overall" mAP/mAR (which averages across classes
   and would mask a Pedestrian/Cyclist-specific improvement or regression).

## Execution order and scope bounds (author, resolved after builder-check)

- **Sequencing RF-DETR retrain vs. the Mono3D-B retrain**: develop and unit-test
  all four B-side fixes (NMS, depth embedding, resolution plumbing, early
  stopping, 3-class filter) in parallel — they don't depend on a new RF-DETR
  checkpoint to be written or tested. But the *final, full* Mono3D-B training
  run happens only once, **after** the RF-DETR retrain lands: RF-DETR retrain
  → runtime smoke-test of non-square frozen feature/proposal extraction → one
  full Mono3D-B retrain against the new checkpoint. Retraining B against the
  soon-to-be-replaced old RF-DETR checkpoint first would be a wasted run.
- **RF-DETR retrain acceptance bound**: one oversampling pass, judged by
  per-class AP40 (via `kitti_eval.py`) on Pedestrian/Cyclist. This is not an
  open-ended search — if it doesn't move those classes' AP40 meaningfully,
  report that as a limitation (rfdetr's lack of a class-weight knob already
  flagged as the reason) rather than iterating further on the repeat-factor
  formula.
- **Existing committed checkpoint/metrics** (`6ad4ab5`, "Add trained weights
  and training metrics"): kept in git as the pre-refinement baseline for
  before/after comparison in the thesis; not deleted or overwritten. New runs
  from this refinement round land under `runs/` as already the convention.

## What's left to the builder (writing-plans)

- Exact file(s)/constant name for the shared class map (e.g. a small module
  both `prepare_dataset.py` and `mono3d_data.py` import from) — avoid
  duplicating the `{"Van": None, "Truck": None, "Tram": None, "Misc": None,
  "Person_sitting": "Pedestrian"}` mapping in two places.
  - exact 2D NMS implementation (can reuse/adapt an existing IoU helper —
  `mono3d_loss.py`'s `pairwise_giou`/box-xyxy conversion already has the
  pieces) and where exactly it best lives (`mono3d_heads.py` next to
  `decode_boxes`, or inline in `mono3d_model.predict`).
- `image_size` plumbing: how it's represented end-to-end once it's a
  `(height, width)` tuple instead of a single int — in particular the
  checkpoint's stored metadata field, and whether `Mono3DDetrDataset` takes
  it as a tuple param or two separate height/width params.
- The runtime check that frozen RF-DETR/DINOv2 tolerates a non-square
  `384×1280` input for feature/proposal extraction (not just RF-DETR's own
  square-resolution training) — this should be an explicit smoke-test step
  before committing to full retraining, mirroring how the original B design
  gated on a real RF-DETR contract check. If it fails architecturally, the
  letterbox/pad-then-crop fallback above is mandatory (see Decision 7) — the
  exact padding/crop arithmetic (how padding offsets are tracked so
  proposals/features align back to the true 384×1280 grid) is left to the
  builder.
- Oversampling's exact repeat-factor formula, threshold, and cap, and
  whether duplicated images are physically copied under a suffixed filename
  or something else verified safe for RF-DETR's COCO loader.
- Early-stopping default patience is set here (7); whether it's also a CLI
  flag (consistent with `train.py`'s `--early-stopping-patience` for RF-DETR)
  is an implementation choice, not a design one.
- Test coverage for: NMS suppressing a synthetic duplicate pair but keeping
  distinct detections; class filter/merge producing exactly 3 classes with
  `Person_sitting` folded into `Pedestrian` counts; depth embedding's shape
  and its dependence on `depth_map` (e.g. two different depth_map values at
  a pixel produce different embeddings); early stopping actually halting
  before the epoch budget on a non-improving synthetic run; non-square
  `(384, 1280)` tensors flowing correctly through `TrainableEncoder`,
  `DepthPredictor`, `DepthAwareDecoder`, and `rescale_p2`.
