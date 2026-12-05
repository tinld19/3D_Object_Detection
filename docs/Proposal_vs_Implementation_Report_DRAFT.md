# Báo cáo draft: Đối chiếu Proposal với Source Code hiện tại

**Đề tài:** Depth-Aware RF-DETR: An Efficient Encoder–Decoder Architecture for Monocular 3D Object Detection
**Tác giả:** Lý Đức Tín
**Nguồn đối chiếu:** `Proposal Document.docx` ↔ repo `3D_Object_Detection` (nhánh `main`, commit `d6b1a7e`)
**Trạng thái:** DRAFT — dựa trên đọc code và metadata của repo; chưa chạy lại test/train/eval trong lần rà soát này.

---

## 1. Tóm tắt điều hành

Repo hiện có **hai hướng tiếp cận**:

- **Approach A** (`monocular_3d.py`, `train_3d.py`): đóng băng RF-DETR Nano, học nhánh depth-bin + hồi quy 3D trên ROI feature. Đây là baseline đơn giản.
- **Approach B – Mono3D DETR** (`mono3d_*.py`, `train_mono3d_detr.py`): kiến trúc theo hướng MonoDETR — encoder trainable, depth predictor foreground, decoder depth-aware seed từ proposal RF-DETR, head 3D tách rời, loss set-prediction với Hungarian matching. Đây là hướng gần nhất với proposal.

**Đánh giá chung:** phần hạ tầng (data pipeline KITTI, split, eval AP3D/APBEV, baseline, depth branch kiểu MonoDETR, depth-guided decoder cơ bản) **đã có và có test**. Các **đóng góp nghiên cứu cốt lõi** của proposal (ZipDepth, 3 chiến lược fusion, Depth Queries tách riêng, reference point theo depth, uncertainty-aware sampling) và **toàn bộ đo hiệu năng** (latency/FPS/FLOPs/Params, depth metrics) **chưa được hiện thực**. Chưa có kết quả AP3D nào được lưu trong repo (không có file `eval-*.json`).

Có một **khác biệt kiến trúc quan trọng** cần xử lý khi viết thesis: RF-DETR hiện được dùng như **bộ trích đặc trưng + nguồn proposal bị đóng băng**, chứ chưa phải là backbone/encoder/decoder được *sửa đổi* như proposal mô tả.

---

## 2. Bảng đối chiếu theo từng hạng mục của proposal

Ký hiệu: ✅ Đã có · 🟡 Một phần / khác proposal · ❌ Chưa có

| # | Hạng mục trong proposal | Trạng thái | Hiện trạng trong code | File chính |
|---|---|---|---|---|
| 1 | Dataset KITTI, 3 lớp Car/Pedestrian/Cyclist | ✅ | Chính sách 3 lớp: gộp Person_sitting→Pedestrian, bỏ Van/Truck/Tram/Misc. Parser giữ truncation/occlusion. | `kitti_classes.py`, `prepare_dataset.py` |
| 2 | Split chuẩn (Chen / theo MonoDETR) | ✅ | `kitti_imagesets/train.txt`, `val.txt`; hai pipeline dùng chung split. | `kitti_imagesets/`, `prepare_dataset.py` |
| 3 | Data pipeline: RGB, nhãn 2D/3D, calib P2 | ✅ | `Mono3DDetrDataset`, collate, flip augmentation (xử lý đúng P2/alpha), cache proposal, đầu vào không vuông (384×1280). | `mono3d_data.py`, `mono3d_targets.py` |
| 4 | RF-DETR Mono3D baseline (không depth) | ✅ | `--feature-mode rgb`: không train nhánh depth; head 3D + depth hồi quy + depth hình học. | `mono3d_model.py`, `mono3d_heads.py` |
| 5 | Sửa RF-DETR encoder để tạo depth-aware features | 🟡 | Dùng bản đồ 256-kênh của DINOv2 đã chiếu từ RF-DETR **đóng băng**; thêm `TrainableEncoder` (2 lớp Transformer) phía trên. RF-DETR encoder gốc **không bị sửa**. | `mono3d_encoder.py` |
| 6 | Foreground-aware depth, train jointly | ✅ | `DepthPredictor`: 80 bin LID (2–60 m) + bin nền, soft-argmax chỉ trên bin foreground; loss CE + L1, chỉ giám sát trong box vật thể. | `mono3d_depth.py`, `mono3d_loss.py`, `monocular_3d.py` |
| 7 | Nhánh depth **dựa trên ZipDepth** | ❌ | Không có ZipDepth. Nhánh depth là 2 conv 3×3 + head 1×1 tự thiết kế. | `mono3d_depth.py` |
| 8 | Không dùng LiDAR làm supervision | ✅ | Depth target được "tô" từ `location.z` của nhãn 3D trong box (không dùng depth map LiDAR) — đúng tinh thần MonoDETR. Cần nêu rõ trong thesis rằng nhãn 3D KITTI vẫn được dùng. | `monocular_3d.py:37` |
| 9 | Fusion RGB–Depth: Concat+Conv / Cross-Attn / Gated | 🟡 | Chỉ có cơ chế **tuần tự**: self-attn → depth cross-attn → visual cross-attn trong từng decoder layer. Không có 3 chiến lược fusion để so sánh. | `mono3d_decoder.py` |
| 10 | Depth Queries tách riêng khỏi Object Queries | ❌ | Chỉ có một loại query: nội dung seed bằng RoI-pool từ proposal 2D RF-DETR, pad bằng learned embedding. | `mono3d_decoder.py` (`seed_queries`) |
| 11 | Reference point được tạo/tinh chỉnh bởi depth | 🟡 | Reference = tâm proposal, tinh chỉnh bởi `ref_delta` MLP từ content. Depth chỉ được **lấy mẫu tại** reference (`sample_depth_at`) để ensemble, **không** dùng để sinh reference. | `mono3d_decoder.py`, `mono3d_depth.py` |
| 12 | Uncertainty-aware sampling offsets | ❌ | Không có sampling offset (dùng `nn.MultiheadAttention` dày đặc, không phải deformable). `d_sigma` có nhưng chỉ dùng cho loss Laplace và trọng số ensemble. | `mono3d_heads.py` |
| 13 | Redesign 3D prediction head | ✅ | Head tách: cls, box2d, center3d, depth (reg + sigma), dims (residual theo lớp), orient (12 bin + residual). Depth cuối = ensemble nghịch phương sai của {reg, geometric, depth-map}. | `mono3d_heads.py` |
| 14 | Loss / matching | ✅ | Hungarian matching + focal + L1/GIoU + Laplace depth NLL + multibin orient + depth-map loss; loss phụ cho từng decoder layer. | `mono3d_loss.py` |
| 15 | Eval AP3D, APBEV (Easy/Mod/Hard) | ✅ | KITTI AP40, IoU 0.7 (Car) / 0.5 (Ped, Cyc), rotated BEV/3D IoU, so sánh ablation. Có hạn chế đã nêu (xem §4). | `kitti_eval.py`, `eval_3d.py` |
| 16 | Depth metrics: Abs Rel, RMSE, δ-threshold | ❌ | Không có code tính. | — |
| 17 | Latency, FPS, VRAM | ❌ | Không có code benchmark. | — |
| 18 | Params, FLOPs, memory overhead từng module | ❌ | Không có. | — |
| 19 | Ablation (depth / fusion / queries / ref / uncertainty) | 🟡 | Chỉ có ablation `rgb` / `depth` / `fusion` (`--feature-mode`) và `--compare`. Chưa có ablation cho 4 thành phần còn lại (do chưa hiện thực). | `eval_3d.py` |
| 20 | Biến thể: Baseline / +Depth / +Fusion / Full | 🟡 | Baseline (`rgb`) và +Depth (`depth`/`fusion`) tương ứng gần đúng; hai biến thể sau chưa có. | — |
| 21 | Suy luận chỉ từ ảnh RGB đơn | ✅ | `infer_3d.py` chỉ cần ảnh + calib P2; không cần LiDAR. | `infer_3d.py` |

---

## 3. Chi tiết các điểm cần lưu ý

### 3.1 Vai trò của RF-DETR khác với proposal
Proposal viết "sửa encoder/decoder của RF-DETR". Code hiện tại **không sửa RF-DETR** mà:
1. Đóng băng RF-DETR Nano (`RFDETRProposalSource`) để lấy proposal 2D (batched).
2. Lấy feature DINOv2 đã chiếu (256 kênh) làm `F0`, đưa qua `TrainableEncoder` mới.
3. Decoder mới (không phải decoder của RF-DETR) seed query từ proposal.

Hệ quả: (a) chất lượng 3D bị chặn trên bởi recall của proposal 2D; (b) latency thực tế = RF-DETR + encoder + decoder (hai pha), cần đo trung thực; (c) cần quyết định: **điều chỉnh proposal** cho đúng thực tế ("RF-DETR-guided Mono3D DETR") hoặc **tích hợp sâu** vào RF-DETR như đã hứa.

### 3.2 Biến thể RF-DETR và độ phân giải
- Proposal nhắc benchmark RF-DETR-S/M/L; code chỉ dùng **RF-DETR Nano** (`RFDETRNano`, resolution 384).
- RF-DETR/DINOv2 yêu cầu đầu vào vuông, nên dùng **letterbox** (`mono3d_letterbox.py`) để nhận ảnh 384×1280 (giữ tỉ lệ KITTI, tương đương cài đặt MonoDETR). Cần ghi rõ trong phần phương pháp.

### 3.3 Trạng thái huấn luyện / kết quả đã có
- **RF-DETR 2D** (`runs/rfdetr-kitti/metrics.csv`, 16 epoch, early stopping): tốt nhất khoảng **mAP50 ≈ 0.426, mAP50:95 ≈ 0.251** (epoch 10, EMA) trên tập valid. Lưu ý: checkpoint này được train với **8 lớp** (Van/Truck/Tram/Misc/Person_sitting còn nằm trong `class_names`), tức **có trước** chính sách 3 lớp + oversampling hiện tại → cần train lại để khớp pipeline mới.
- **Mono3D-B**: có `runs/mono3d-detr/fusion.pt`, `smoke.pt` và một ảnh mẫu; **chưa có file kết quả AP3D/APBEV** (`eval-*.json`). `smoke.pt` chỉ là kiểm tra pipeline.
- Các cải tiến gần đây (NMS 2D theo lớp, sine depth embedding, early stopping, non-square input, `--resume`) **chưa được ghi nhận kết quả định lượng** nào.

### 3.4 Chất lượng kỹ thuật
- Có 18 file test trong `tests/` bao phủ gần như mọi module (`unittest`). **Chưa chạy lại** trong lần rà soát này → cần chạy trước khi đưa vào báo cáo.
- Có nhật ký thiết kế/kế hoạch đầy đủ trong `docs/superpowers/{specs,plans}` (6 spec, 6 plan) — có thể dùng làm tư liệu cho chương phương pháp.
- `README.md` mô tả chủ yếu Approach A; **chưa cập nhật** cho Approach B (`train_mono3d_detr.py`).

---

## 4. Hạn chế đã biết của đánh giá (từ `README.md`)

1. Vùng **DontCare** chưa được loại bằng 2D-IoU → detection nằm trong vùng này bị tính là FP (AP thấp hơn thực tế một chút).
2. Matching là **score-greedy một lượt**, không phải overlap-greedy theo ngưỡng như devkit (sai lệch ước tính < 0.5 AP).
3. Đánh giá trên **Chen val split**, không phải test server KITTI.

→ Số liệu hiện tại **chưa so sánh trực tiếp** được với bảng của MonoDETR/các SOTA; cần ghi chú khi báo cáo, hoặc đối chiếu với devkit chính thức.

---

## 5. Rủi ro / lệch so với phần "Experimental Design" của proposal

| Cam kết trong proposal | Thực tế |
|---|---|
| "Test set cách ly hoàn toàn" | Chỉ có train/val (Chen split); chưa có quy trình test-server. Cần chốt cách báo cáo. |
| "Cùng độ phân giải, batch, phần cứng cho mọi so sánh" | Chưa có script benchmark; cần thêm. |
| "Seed, hyper-param cố định" | Có `--seed`; chưa có cấu hình final cố định. |
| "Profile latency sau mỗi sửa đổi" | Chưa có công cụ profile. |
| Baseline "RF-DETR + 3D head, thuần RGB" | Baseline `rgb` vẫn dùng encoder + depth hình học + proposal RF-DETR; cần mô tả chính xác để so sánh công bằng. |

---

## 6. Đề xuất bước tiếp theo (theo thứ tự ưu tiên)

1. **Chốt định hướng kiến trúc:** giữ RF-DETR đóng băng làm nguồn proposal (sửa lại proposal cho trung thực) hay tích hợp sâu — ảnh hưởng toàn bộ phần còn lại.
2. **Hoàn tất baseline có số liệu:** train lại RF-DETR theo chính sách 3 lớp, train Mono3D-B ở 3 mode (`rgb`/`depth`/`fusion`), chạy `eval_3d.py` + `--compare` để có bảng AP3D/APBEV đầu tiên.
3. **Thêm công cụ đo:** script latency/FPS/VRAM, đếm Params/FLOPs theo module, và depth metrics (Abs Rel, RMSE, δ<1.25ⁿ).
4. **Hiện thực dần các đóng góp còn thiếu** (theo kế hoạch tăng dần của proposal):
   - Fusion: Concat+Conv → Cross-Attn → Gated (đã có skeleton cross-attn tuần tự).
   - Depth Queries tách riêng.
   - Reference point sinh từ depth (hiện chỉ lấy mẫu depth tại reference).
   - Uncertainty-aware sampling (cần decoder dạng deformable hoặc cơ chế offset tương đương).
   - Cân nhắc ZipDepth, hoặc nêu rõ lý do thay thế bằng nhánh nhẹ tự thiết kế.
5. **Cập nhật README** cho Approach B và đồng bộ lại proposal với thực tế (độ phân giải, biến thể RF-DETR, vai trò RF-DETR).

---

## 7. Mapping tiến độ theo Implementation Plan (Mục 13)

| Phase | Nội dung | Tiến độ ước lượng |
|---|---|---|
| 1 | Literature review & setup | Có tài liệu thiết kế; phần review chưa kiểm chứng được từ repo |
| 2 | Data preparation | ✅ Hoàn thành (có test) |
| 3 | Baseline construction | ✅ Có code; ⚠️ chưa có số liệu AP |
| 4 | Depth estimation integration | 🟡 Có nhánh foreground-depth (không phải ZipDepth) |
| 5 | RGB–Depth fusion | 🟡 Chỉ một cơ chế tuần tự, chưa so sánh 3 chiến lược |
| 6 | Query & decoder enhancement | ❌ Chưa bắt đầu (Depth Queries, depth reference, uncertainty sampling) |
| 7 | 3D prediction & ablation | 🟡 Head xong; ablation mới ở mức feature-mode |
| 8 | Optimization & benchmarking | ❌ Chưa bắt đầu |
| 9 | Thesis finalization | ❌ |

---

*Ghi chú phương pháp:* báo cáo này được lập từ việc đọc mã nguồn, `README.md`, `git log`, các spec/plan trong `docs/`, `runs/rfdetr-kitti/metrics.csv` và `training_config.json`. Nội dung trong checkpoint `.pt` (`fusion.pt`, `best.pt`) chưa được mở ra để xác minh cấu hình huấn luyện.
