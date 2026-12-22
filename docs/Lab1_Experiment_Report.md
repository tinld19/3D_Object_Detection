# Báo cáo thực nghiệm: Depth-Aware RF-DETR cho phát hiện đối tượng 3D đơn mắt trên KITTI

> Phạm vi: toàn bộ code trong `lab_1/` và kết quả của 5 biến thể đã huấn luyện/đánh giá.
> Số liệu của RF-DETR-based (mục 4) lấy từ file `runs/*/eval_nms05.json` do người dùng cung cấp.
> Số liệu của SMOKE, MonoPair, MonoDETR (mục 5) do người dùng trích từ paper MonoDETR; chưa được kiểm chứng lại độc lập.

---

## 1. Mục tiêu

Xây dựng bộ phát hiện 3D đơn mắt trên KITTI bằng cách mở rộng RF-DETR (không fork thư viện `rfdetr`), với:

- **Object query học được** (learnable), không seed từ proposal 2D.
- **Nhánh foreground depth** và các chiến lược **hợp nhất RGB–Depth**.
- Các head 3D (tâm 3D, độ sâu có độ bất định, kích thước, hướng) và đánh giá theo KITTI AP40.

Câu hỏi nghiên cứu chính: nhánh depth có cải thiện 3D AP không, và chiến lược fusion nào hiệu quả nhất (RQ3 của proposal).

## 2. Kiến trúc và cài đặt

### 2.1 Luồng xử lý (`src/depth_rfdetr/models/detector.py`)

```
Ảnh 384x1280 (không letterbox) -> backbone DINOv2 + projector (RF-DETR) -> F [B,256,24,80]
   -> DepthBranch (80 bin LID + nền, soft-argmax, sine embedding) -> fusion -> memory đã hợp nhất
   -> two-stage selection + deformable decoder (query học được)
   -> head 2D của RF-DETR + Heads3D -> ensemble độ sâu nghịch phương sai
```

- **Backbone/decoder:** RF-DETR (`rfdetr==1.11.2`), `DepthRFDETR` bao `LWDETR` và chỉ viết lại phần nối forward. Biến thể mặc định là `nano`, 100 query.
- **Đầu vào không vuông:** giữ nguyên 384×1280, không letterbox (đã kiểm tra forward/train/eval).
- **DepthBranch:** đầu conv nhỏ (không dùng ZipDepth), dự đoán phân phối độ sâu theo 80 bin LID cộng bin nền; nhãn độ sâu được vẽ từ z của hộp 3D GT (không dùng LiDAR).
- **Fusion (`models/fusion.py`):** `none` | `add` | `concat_conv` | `cross_attn` | `gated`, áp dụng lên các feature của projector trước transformer.
- **Heads3D (`models/heads.py`):** offset tâm 3D (không gian logit so với tâm hộp 2D), độ sâu + sigma, phần dư kích thước theo lớp, hướng multibin 12 bin.
- **Độ sâu cuối:** ensemble nghịch phương sai của {độ sâu hồi quy, độ sâu hình học f_y·H/h_px, độ sâu lấy mẫu từ depth map tại tâm 3D}.

### 2.2 Hàm mất mát (`losses/`)

Ghép Hungarian (focal class + L1 + GIoU + center3d + depth), loss theo từng lớp decoder, Laplace NLL cho độ sâu, multibin cho hướng, loss 2D của encoder (two-stage), và loss depth map (CE + L1) có warm-up.

### 2.3 Dữ liệu và huấn luyện

- **Lớp:** Car, Pedestrian (gộp Person_sitting), Cyclist; Van/Truck/Tram/Misc bị loại; DontCare bị bỏ qua. Đánh giá dùng nhãn thô.
- **Split:** Chen (`kitti_imagesets/train.txt`, `val.txt`).
- **Huấn luyện:** AdamW + cosine LR, lr backbone ×0.1, AMP, clip gradient 0.1, batch 16, dừng sớm theo **val loss** (patience 10), khởi tạo từ trọng số RF-DETR Nano chính thức. Chọn `best.pt` theo val loss thấp nhất.
- **Đánh giá (`evaluation/`):** KITTI AP40 3D/BEV theo Easy/Moderate/Hard trên toàn bộ tập val, có NMS 2D (IoU 0.5), kèm metric độ sâu (abs_rel, rmse, delta). Cùng cấu hình cho cả 5 biến thể.
- **Kiểm thử:** 73 test đơn vị/tích hợp trên dữ liệu KITTI tổng hợp (CPU).

## 3. Thiết lập thí nghiệm

| Biến thể | `model.fusion` | Ghi chú |
| --- | --- | --- |
| baseline-rgb | none | Không có nhánh depth |
| depth-add | add | Cộng depth feature, không có module fusion riêng |
| fusion-concat-conv | concat_conv | Nối kênh + conv |
| fusion-cross-attn | cross_attn | Cross-attention RGB↔Depth |
| fusion-gated | gated | Cổng học được |

Tất cả: RF-DETR Nano, 100 query, batch 16, `--amp`, mỗi biến thể **một lần chạy (một seed)**. Hai run chạy song song trên một GPU RTX 4090 24GB.

Các điểm dừng đã biết: baseline dừng sớm ở epoch 20 (best val loss 8.4782 ở epoch 10); fusion-gated dừng sớm ở epoch 24 (best val loss 10.0878). Số epoch của ba biến thể còn lại chưa được ghi trong báo cáo này.

## 4. Kết quả

Đơn vị: %, AP40, toàn bộ tập val (Chen), NMS 2D IoU 0.5.

### 4.1 AP 3D

| Biến thể | Car@0.7 E | Car@0.7 M | Car@0.7 H | Car@0.5 E | Car@0.5 M | Car@0.5 H |
| --- | --- | --- | --- | --- | --- | --- |
| baseline-rgb | 7.75 | 6.16 | 5.37 | 39.46 | 31.51 | 28.58 |
| depth-add | 9.77 | 6.75 | 5.68 | 47.94 | 34.70 | 30.64 |
| **fusion-concat-conv** | **11.60** | **8.70** | **7.35** | 47.75 | **36.42** | **32.51** |
| fusion-cross-attn | 8.05 | 5.63 | 4.50 | 39.35 | 30.55 | 26.71 |
| fusion-gated | 3.32 | 3.73 | 3.40 | 19.36 | 21.15 | 19.55 |

| Biến thể | Ped@0.5 E | Ped@0.5 M | Ped@0.5 H | Cyc@0.5 E | Cyc@0.5 M | Cyc@0.5 H |
| --- | --- | --- | --- | --- | --- | --- |
| baseline-rgb | 0.60 | 0.69 | 0.50 | 1.83 | 1.06 | 0.86 |
| depth-add | **5.07** | **3.99** | **3.27** | 6.31 | 3.39 | 3.10 |
| fusion-concat-conv | 4.28 | 3.58 | 2.92 | **7.23** | **3.75** | **3.27** |
| fusion-cross-attn | 3.22 | 2.87 | 2.29 | 4.06 | 2.43 | 2.06 |
| fusion-gated | 1.36 | 1.29 | 0.96 | 1.91 | 1.21 | 0.97 |

### 4.2 AP BEV

| Biến thể | Car@0.7 E | Car@0.7 M | Car@0.7 H | Car@0.5 E | Car@0.5 M | Car@0.5 H |
| --- | --- | --- | --- | --- | --- | --- |
| baseline-rgb | 13.32 | 10.93 | 9.83 | 47.57 | 38.14 | 34.16 |
| depth-add | 17.78 | 13.14 | 10.99 | 56.82 | 41.35 | 35.91 |
| **fusion-concat-conv** | **19.73** | **14.61** | **13.03** | **58.09** | **43.84** | **38.61** |
| fusion-cross-attn | 13.77 | 10.38 | 8.88 | 49.94 | 37.58 | 33.13 |
| fusion-gated | 5.89 | 6.85 | 6.03 | 26.39 | 27.32 | 25.11 |

BEV AP của Pedestrian/Cyclist có cùng xu hướng với AP 3D (depth-add và concat-conv dẫn đầu, gated gần baseline); xem file JSON để lấy đủ số.

### 4.3 Chất lượng depth map

Chỉ có số của fusion-gated được xem trong phiên làm việc: abs_rel 0.1222, rmse 1.954, delta1 0.891, delta2 0.962, delta3 0.982. Số của bốn biến thể còn lại nằm trong `runs/*/eval_nms05.json` (trường depth) và cần bổ sung vào bảng này.

### 4.4 Phân tích

1. **Nhánh depth cải thiện rõ rệt các lớp nhỏ.** Pedestrian moderate tăng từ 0.69 lên 3.99 (depth-add) và 3.58 (concat-conv); Cyclist moderate từ 1.06 lên 3.39 và 3.75. Đây là mức tăng lớn và nhất quán nhất trong thí nghiệm, vượt xa mức nhiễu có thể có.
2. **concat-conv tốt nhất trên Car.** So với baseline: Car@0.7 tăng +3.85 / +2.54 / +1.98 (Easy/Mod/Hard), Car@0.5 moderate +4.91, BEV Car@0.7 moderate +3.68.
3. **depth-add** chỉ tăng nhẹ ở Car@0.7 moderate (+0.59), nhưng tăng mạnh ở Car@0.5 và các lớp nhỏ. Chênh lệch ở Car@0.7 nhỏ đến mức có thể là nhiễu (xem mục 6).
4. **cross-attn không vượt baseline trên Car** (5.63 so với 6.16 ở Car@0.7 moderate) nhưng cải thiện Pedestrian/Cyclist. Giả thuyết: module nặng hơn, cần huấn luyện lâu hơn hoặc tinh chỉnh; chưa được kiểm chứng.
5. **gated kém nhất, thấp hơn cả baseline.** Best val loss 10.09 so với 8.48 của baseline, tức là nó thực sự huấn luyện kém hơn. Kết quả này không nên được diễn giải là "gating không hiệu quả"; nhiều khả năng do khởi tạo cổng hoặc hội tụ chậm. Mã `gated` chưa được rà soát để xác nhận nguyên nhân.
6. **Kết luận sơ bộ cho RQ3:** concat-conv > depth-add ≳ cross-attn > gated trên Car; trên Pedestrian/Cyclist depth-add và concat-conv tương đương nhau. Cần nhiều seed để xác nhận thứ hạng.

## 5. So sánh với các phương pháp tham chiếu

Số liệu tham chiếu (Car, IoU 0.7, AP40, theo bảng trong paper MonoDETR do người dùng cung cấp; không dùng dữ liệu ngoài):

| Phương pháp | Test AP3D E/M/H | Test APBEV E/M/H | Val AP3D E/M/H |
| --- | --- | --- | --- |
| SMOKE | 14.03 / 9.76 / 7.84 | 20.83 / 14.49 / 12.75 | 14.76 / 12.85 / 11.50 |
| MonoPair | 13.04 / 9.99 / 8.65 | 19.28 / 14.83 / 12.89 | 16.28 / 12.30 / 10.42 |
| MonoDETR | 25.00 / 16.47 / 13.58 | 33.60 / 22.11 / 18.60 | 28.84 / 20.61 / 16.38 |
| **Ours: baseline-rgb** | – | – | 7.75 / 6.16 / 5.37 |
| **Ours: fusion-concat-conv** | – | – | **11.60 / 8.70 / 7.35** |

Ours chỉ có cột val (Chen split, Car@0.7 AP40 3D); không có kết quả trên máy chủ test KITTI.

Nhận xét:

- **Chúng ta còn kém đáng kể.** Trên val AP3D, concat-conv (Mod 8.70) bằng khoảng 42% của MonoDETR (20.61), kém 11.9 điểm; kém cả SMOKE (12.85) và MonoPair (12.30) ở cùng cột val.
- **Cách đọc đúng:** đây là kết quả của một pipeline mới huấn luyện ngắn (dừng sớm ở epoch 20–24, chọn theo val loss, một seed), không phải so sánh công bằng với các phương pháp đã được tối ưu nhiều.
- **Hướng có thể thu hẹp khoảng cách:** nâng cấp backbone/biến thể (S/M/L), huấn luyện dài hơn, chọn checkpoint theo AP, bổ sung Phase 5 (Depth Queries, reference point theo độ sâu), tăng cường dữ liệu.

## 6. Hạn chế và mối đe dọa tính hợp lệ

- **Một seed mỗi biến thể.** Chênh lệch dưới khoảng 1 AP (ví dụ baseline và depth-add trên Car@0.7) chưa đủ để kết luận. Kết luận mạnh nhất: tác dụng lên Pedestrian/Cyclist và việc concat-conv dẫn đầu trên Car.
- **Chọn mô hình theo val loss, không theo AP,** và dừng sớm khi AP có thể vẫn đang tăng. Đổi sang AP đòi hỏi huấn luyện lại cả 5 biến thể để so sánh công bằng.
- **Pedestrian/Cyclist rất thấp ở mọi biến thể;** dữ liệu ít, chưa oversample.
- **Đánh giá kế thừa giới hạn của repo gốc:** vùng DontCare không được loại trừ, ghép khớp greedy theo điểm số, dùng split Chen val chứ không phải test server. Không so sánh tuyệt đối với số test của paper.
- **Phase 5 chưa làm:** decoder vẫn là RF-DETR gốc; độ sâu chỉ đi vào qua memory đã hợp nhất. Depth branch là conv nhỏ, không dùng ZipDepth; nhãn độ sâu từ hộp 3D GT.
- **Loss encoder dùng một nhóm query** (`group_detr=1`).
- **Chưa đo độ trễ/FLOPs/VRAM suy luận** bằng `scripts/benchmark.py` cho các biến thể trong báo cáo này.
- **Hai run chạy song song trên một GPU** nên thời gian mỗi epoch không phản ánh chi phí thật.

## 7. Công việc tiếp theo

1. Chạy `scripts/benchmark.py` cho cả 5 biến thể (tham số, FLOPs, độ trễ, FPS, VRAM) để hoàn thành mục đánh đổi độ chính xác/chi phí của proposal.
2. Thêm seed cho baseline, depth-add, concat-conv để ước lượng nhiễu.
3. Rà soát khởi tạo và tốc độ hội tụ của `gated`; cân nhắc huấn luyện `cross_attn` lâu hơn.
4. Chuyển sang chọn checkpoint/dừng sớm theo AP và huấn luyện lại.
5. Thử RF-DETR Small/Medium; oversample Pedestrian/Cyclist; tăng cường dữ liệu.
6. Phase 5: Depth Queries, depth-based reference points, uncertainty-aware sampling (cần sửa bên trong decoder).
7. Bổ sung bảng metric độ sâu của cả 5 biến thể vào mục 4.3.

## 8. Tái lập

Từ `lab_1/`:

```bash
python scripts/train.py --config configs/<variant>.json --amp --batch-size 16 --num-workers 4 --eval-every 5 --eval-limit 500
python scripts/evaluate.py --checkpoint runs/<name>/best.pt --nms-iou 0.5 --output runs/<name>/eval_nms05.json
python scripts/evaluate.py --compare runs/*/eval_nms05.json
```
