# lab_1 — Depth-Aware RF-DETR for monocular 3D detection

RF-DETR (DINOv2 backbone, two-stage query selection, deformable decoder) extended into a monocular 3D
detector on KITTI. Unlike the parent repo's "frozen RF-DETR proposals" approach, **object queries are
learnable** and RF-DETR is trained end-to-end with the 3D heads. The `rfdetr` library is reused as-is
(no fork): `DepthRFDETR` wraps its `LWDETR` and re-implements only the forward glue.

```
Image (384x1280, native non-square) ──► RF-DETR backbone + projector ──► F [B,256,24,80]
                                                │
                              ┌─────────────────┴──────────────┐
                              ▼                                ▼
                  DepthBranch (LID bins, soft-argmax)      (RGB features)
                              │  depth_feat                    │
                              └────────► fusion ◄──────────────┘      none | add | concat_conv | cross_attn | gated
                                           │ fused memory
                                           ▼
                    RF-DETR two-stage selection + deformable decoder (learnable queries)
                                           │ hidden states, every layer
                                           ▼
          class / 2D box (RF-DETR heads)   +   Heads3D: centre offset, depth(+sigma), dims, multibin yaw
                                           ▼
             depth = inverse-variance ensemble { regressed, geometric (f·H/h), depth-map @ centre }
```

## Layout

```
lab_1/
├── configs/                  one JSON per experimental variant (partial overrides of the defaults)
├── scripts/                  CLI entry points: train.py · evaluate.py · infer.py · benchmark.py
├── src/depth_rfdetr/
│   ├── config.py             dataclass configs (Data / Model / Loss / Train), JSON load/save
│   ├── constants.py          3-class policy, depth-bin and normalisation constants
│   ├── geometry/             calib (P2), orientation (alpha/ry, multibin), LID depth bins
│   ├── data/                 KITTI parsers, dataset (+foreground depth targets), flip, collate
│   ├── models/               rfdetr_builder · depth_branch · fusion · heads · detector (DepthRFDETR)
│   ├── losses/               Hungarian matcher · set criterion (2D + 3D + depth map + encoder)
│   ├── engine/               trainer (resume, early stop, AMP) · inference (decode, NMS)
│   ├── evaluation/           kitti_metrics (IoU, legacy matcher) · devkit_metrics (devkit-style AP40 3D/BEV) · kitti_txt · evaluator · depth_metrics · profiling
│   └── utils/                seed · device · checkpoint
└── tests/                    71 unit/integration tests on synthetic KITTI data
```

## Variants (proposal §9)

| Config | `model.fusion` | Meaning |
| --- | --- | --- |
| `baseline_rgb.json` | `none` | RF-DETR Mono3D baseline: no depth branch |
| `depth_add.json` | `add` | RF-DETR + Depth (depth features added, no dedicated fusion module) |
| `fusion_concat_conv.json` / `fusion_cross_attn.json` / `fusion_gated.json` | `concat_conv` / `cross_attn` / `gated` | RF-DETR + RGB–Depth Fusion strategies (RQ3) |

## Usage

Run from `lab_1/` (paths in the configs are relative to it; the KITTI data lives in `../data`). Use the
repo's `.venv` (rfdetr 1.11.2), or `pip install -e .`.

```bash
python scripts/train.py --config configs/fusion_gated.json --pretrained /path/to/rf-detr-nano.pth
python scripts/evaluate.py --checkpoint runs/fusion-gated/best.pt          # AP40 3D/BEV + depth metrics
python scripts/evaluate.py --compare runs/*/eval.json                       # ablation table
python scripts/evaluate.py --checkpoint runs/x/best.pt --dump-kitti runs/x/kitti_val   # also write KITTI txt results
python scripts/evaluate.py --from-kitti runs/x/kitti_val --label-dir ../data/training/label_2 \
    --split-file ../kitti_imagesets/val.txt                                  # re-score txt results, no model
python scripts/run_official_eval.py --pred-dir runs/x/kitti_val --label-dir ../data/training/label_2 \
    --split-file ../kitti_imagesets/val.txt --cross-check   # official KITTI devkit + diff vs the in-repo evaluator
# (first run downloads and compiles the devkit via tools/kitti_eval/build.sh; needs the Boost headers:
#  conda install -c conda-forge libboost-headers | apt install libboost-dev | brew install boost)
# --matching legacy reproduces the old score-greedy numbers; --dontcare also suppresses detections in DontCare regions
python scripts/infer.py --checkpoint runs/fusion-gated/best.pt --image ../data/data_object_image_2/training/image_2/000010.png --calib ../data/data_object_calib/training/calib/000010.txt --depth-map   # draw 3D cuboids on one image
python scripts/benchmark.py --checkpoint runs/fusion-gated/best.pt --device cuda   # params, FLOPs, ms, FPS, VRAM
python -m unittest discover -s tests -t .                                   # PYTHONPATH=src if not installed
```

Useful flags: `--amp`, `--num-workers N`, `--patience N` (early stopping on validation loss), `--resume runs/<name>/last.pt`
(`--epochs` is the *total*), `--eval-every N [--eval-limit M]` (KITTI AP + depth metrics on val every N epochs; logged only,
model selection stays on validation loss). On CUDA, TF32 and `cudnn.benchmark` are enabled automatically.

Each run writes `best.pt` (lowest val loss), `last.pt` (every epoch, resumable), `config.json` and `metrics.jsonl`
(one JSON per epoch: train/val loss, every loss component, lr, patience counter, epoch time, peak VRAM, optional AP).

`--pretrained` loads every shape-compatible tensor of an RF-DETR `.pth` (class heads are skipped, query tables
are sliced). The repo's fine-tuned 8-class `runs/rfdetr-kitti/checkpoint_best_total.pth` also works as an
initialisation. Smoke test: add `--limit 8 --epochs 1 --batch-size 2`.

## Phase 5: depth-aware decoder

Three switches under `model` in a config; all are zero-initialised, so an untrained model equals RF-DETR:

| Config | `depth_queries` | `depth_reference` | `uncertainty_sampling` |
| --- | --- | --- | --- |
| `phase5_dq` | ✓ | | |
| `phase5_dq_ref` | ✓ | ✓ | |
| `phase5_full` | ✓ | ✓ | ✓ |

All three use `"fusion": "none"`, so depth reaches the queries only through the decoder. Run on a CUDA machine
with `scripts/run_phase5.sh [JOBS] [SEEDS]`, then `scripts/run_phase2.sh eval`.

## Status against the implementation plan

| Phase | State |
| --- | --- |
| 0 Setup / RF-DETR study | ✅ done — built on the library through `LWDETR`/`Transformer` without forking |
| 1 Non-square input + 3D data | ✅ native 384×1280, no letterbox (verified forward + train + eval) |
| 2 Baseline Mono3D | ✅ code + tests; **not trained** |
| 3 Foreground depth branch | ✅ code + tests; **not trained** (LID bins, depth-map loss with warm-up, from 3D-box labels, no LiDAR) |
| 4 RGB–Depth fusion | ✅ four strategies implemented; **not compared yet** |
| 5 Depth Queries · depth-based reference points · uncertainty-aware sampling | ✅ code + tests; **not trained** (forward hooks on RF-DETR's decoder layers, `models/depth_decoder.py`) |
| 6 Ablation / benchmark | 🟡 tooling done (AP, depth metrics, params/FLOPs/latency); no experiments run |
| 7 Thesis | ❌ |

## Known limitations

- **No model has been trained here** (CPU-only machine). Only smoke runs (1 epoch, 8 images) were executed, so
  no AP/latency number from this folder should be quoted; the latency printed by `benchmark.py` on CPU is not
  the GPU figure the proposal needs.
- Without the Phase 5 flags, depth enters the decoder only through the **fused encoder memory**.
- The depth branch is a small conv head, not ZipDepth.
- The two-stage encoder loss uses a single query group (`group_detr=1`); RF-DETR's group-DETR training trick
  is not used.
- `count_flops` uses PyTorch's FLOP counter and may miss custom ops (e.g. a CUDA deformable-attention kernel).
- Evaluation follows the KITTI devkit procedure (per-threshold matching over ground truths, ignored GTs absorb one
  detection, short 2D detections ignored) but is a port, not the devkit: verify it on the KITTI txt results written by
  `--dump-kitti` against the official evaluator. DontCare suppression is off by default (as the devkit does for
  3D/BEV; use `--dontcare` to measure it). It runs on the Chen val split, not the KITTI test server. AP is shown in %.
