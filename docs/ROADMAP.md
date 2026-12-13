# Lộ trình 13/12 → 2/1: Radar rug pull (Web Mining)

Cập nhật 13/12 tối. Bản trước (12/12) liệt kê các thí nghiệm A, B, C, E, F. Hầu hết đã chạy xong; kết quả ở [KET_QUA.md](KET_QUA.md). Người mới đọc [HUONG_DAN.md](HUONG_DAN.md) trước.

## 0. Hiện trạng

| Hạng mục | Trạng thái |
|---|---|
| Dữ liệu, nhãn, đặc trưng 4 mốc (pilot_v3) | Xong |
| Phương pháp chính: GBT + lan điểm k=1 (v3) | Xong. Hơn GBT ở mọi mốc; ví tạo mới tăng gần gấp đôi |
| Baseline: XGB-Graph, GraphSAGE, BWGNN, label propagation, Correct & Smooth, bản có nhãn láng giềng, GNN đã dò tham số | Xong. Phương pháp hơn tất cả |
| Kiểm tra rò rỉ (xáo trộn kết cục), độ vững, tái lập trên hai máy | Xong |
| Khám phá dữ liệu E1–E9 | Xong trên pilot_v2. **E7 cần chạy lại trên v3** |
| Cải tiến A1–A5, B1, B2, C1–C3 | Xong. Không cái nào hơn v3 một cách nhất quán |
| Ablation | Xong |
| GHRN | Chưa làm. Đề xuất bỏ, ghi là hạn chế |
| A2: trọng số cạnh theo lượng SOL và độ sớm | Chưa làm. Tùy chọn |
| Báo cáo tiến độ (≤ 3 trang) | Có bản nháp; **chưa kiểm tra độ dài khi xuất PDF** |

## 1. Lịch còn lại

| Ngày | Việc | Xong khi |
|---|---|---|
| **14/12** | Nhóm đọc, sửa bản nháp báo cáo tiến độ, xuất PDF ≤ 3 trang; làm 5–7 slide | Có PDF và slide |
| **15/12** | **Nhóm trưởng nộp báo cáo tiến độ lên Teams** | Đã nộp |
| **16/12** | **Trình bày tiến độ lần 1** | |
| 16–18/12 | Mở rộng tập test (mục 3.1, nếu nhóm đồng ý); chỉ số thực dụng (mục 3.2) | Bảng kết quả trên test dài |
| **19/12** | **Trình bày tiến độ lần 2** | |
| 19–21/12 | Phân tích lỗi trên v3 (E7), ví dụ minh họa (mục 3.3); demo (mục 3.4) | Hình và ví dụ cho báo cáo |
| **22/12** | **Đóng băng code.** Chạy lại toàn bộ từ đầu theo [HUONG_DAN.md](HUONG_DAN.md) mục 3 để kiểm tra tái lập | Kết quả khớp trong ±0,003 |
| 23–24/12 | Viết báo cáo cuối (≤ 20 trang) | Bản đầy đủ |
| **25/12** | **Nộp báo cáo BTL** | Đã nộp |
| **26/12, 2/1** | **Trình bày BTL**, có demo | |

## 2. Quyết định đang chờ nhóm

1. **Mở rộng tập test sang 28/8–10/9.** Đề xuất: **có**. Test 4 ngày quá ngắn so với mức chênh 0,002–0,01.
2. **GHRN.** Đề xuất: **bỏ**, ghi là hạn chế. Hai GNN đã có đều thua GBT không đồ thị ở 300 s, thêm một GNN nữa khó đổi kết luận.
3. **Demo bằng web nhỏ hay notebook.** Đề xuất: web nhỏ đọc dữ liệu đã lưu, phát lại điểm của token theo thời gian, kèm giải thích ví nào kéo điểm lên hoặc xuống.

## 3. Việc còn lại

Mỗi việc dưới đây làm độc lập được, có thể giao cho một người.

### 3.1 Mở rộng tập test (ưu tiên 1, chờ quyết định)

- **Mục tiêu:** chạy lại các mô hình chính trên test 28/8–10/9, giữ nguyên train/val, để thu hẹp khoảng tin cậy.
- **Cách làm:**
  - Thêm preset mới trong `src/config.py` và `run_all.py` (ví dụ `pilot_long`: test 24/8–10/9), với tag mới, ví dụ `long_v3`.
  - Tải thêm khoảng 25 file trade bằng `build_tables`.
  - Chạy chuỗi lệnh trong [HUONG_DAN.md](HUONG_DAN.md) mục 3, cộng thêm `f4_sage`, `f4_bwgnn`, rồi `evaluate` các cặp chính.
- **Lưu ý:** cửa sổ lịch sử 7 ngày và lịch sử ví tạo 5 ngày vẫn đúng. Kiểm tra `n test` mới và tỉ lệ dương theo ngày.
- **Ước tính:** vài giờ tải dữ liệu, khoảng 2 giờ chạy.
- **Xong khi:** có `eval_long_v3*.md` và bảng chính mới.

### 3.2 Chỉ số thực dụng (ưu tiên 2)

- **Mục tiêu:** bổ sung các chỉ số dễ hiểu với hội đồng hơn PR-AUC.
- **Cách làm:** thêm vào `src/evaluate.py` hai chỉ số, kèm bootstrap như PR-AUC:
  - precision trong top 1% / 5% token có điểm cao nhất;
  - recall của token sống sót tại precision cố định (ví dụ 50%).
- **Xong khi:** bảng chính có thêm cột precision@1% và precision@5%.

### 3.3 Phân tích lỗi và ví dụ minh họa (ưu tiên 2)

- **Mục tiêu:** chạy lại E7 trên v3, và chọn 3–5 token minh họa.
- **Cách làm:**
  - Chạy lại E7 trên v3: `src/explore.py`, phần E7, đổi sang `gbt_graph_k1_v3`.
  - Chọn 3–5 token, ví dụ:
    - một token ví mới được lan điểm cứu (GBT chấm thấp, v3 chấm cao, token sống thật);
    - một token bị chấm sai;
    - một token rug do nhóm ví quen mặt.
  - Với mỗi token, liệt kê các ví người mua sớm và điểm tốt/xấu của từng ví.
- **Xong khi:** có `experiments/examples_pilot_v3.md` và hình dùng được trong báo cáo và slide.

### 3.4 Demo (ưu tiên 3, chờ quyết định)

- **Mục tiêu:** demo cho buổi trình bày 26/12.
- **Cách làm:**
  - Đọc `experiments/preds/` và `graph_feats_*_k1_v3.parquet`.
  - Chọn một ngày test và phát lại theo thời gian: token mới xuất hiện, điểm cập nhật ở 0/30/60/300 s.
  - Bấm vào một token để thấy các ví đóng góp điểm.
  - Không gọi API ngoài, không cần GPU.
- **Xong khi:** chạy được bằng một lệnh trên máy trình bày.

### 3.5 Tùy chọn, chỉ làm nếu còn thời gian

- **A2:** trọng số cạnh theo lượng SOL và độ sớm của lệnh. Giảm trọng số theo tuổi cạnh đã thử trong A3 và không giúp, nên kỳ vọng thấp.
- **Dò thêm hidden=128 cho GNN:** cần GPU ≥ 8 GB. Trên Acer, cấu hình đã chạy xong không hơn hidden=64.

## 4. Hướng mở rộng

Phần này để ghi vào báo cáo cuối, hoặc làm tiếp sau BTL.

| Hướng | Vì sao đáng làm | Cần gì |
|---|---|---|
| **Cạnh dòng tiền SOL thật** (ví nạp tiền cho ví tạo và ví mua sớm) | Là cách duy nhất có thêm thông tin đồ thị ở mốc 0 s cho ví tạo mới. Dataset hiện có không chứa chuyển SOL (B1) | Crawl RPC Solana (Helius), có sẵn bản nháp `feasibility/crawl_funding.py`; giới hạn tốc độ |
| **Học điểm uy tín ví** (embedding ví theo thời gian, GNN trên đồ thị ví–token hai phía có nhãn theo thời gian) | Công thức lan cố định hiện đã bão hòa (A3, B2) | GPU, cẩn thận rò rỉ thời gian |
| **Chạy trên cả 60 ngày** (`--preset full`) | Kiểm tra độ bền theo giai đoạn thị trường | Khoảng 10 GB dữ liệu sau lọc, vài giờ chạy |
| **Nhúng ngữ nghĩa tên token** bằng mô hình đã huấn luyện sẵn | C1 bằng n-gram ký tự không giúp; nhúng ngữ nghĩa có thể bắt được trào lưu meme | Tải mô hình (sentence-transformers), chạy CPU được |
| **Radar thời gian thực** | Đưa vào dùng thật: nghe sự kiện tạo token và lệnh, cập nhật điểm lan theo giờ | Nguồn dữ liệu trực tiếp. Websocket PumpPortal sót khoảng 90% token, nên cần RPC hoặc gRPC |
| **Giải thích cảnh báo bằng LLM** | Tăng tính dùng được của demo | Chỉ làm sau khi xong mọi việc khác |

## 5. Phân công

| Người / máy | Việc |
|---|---|
| Claude (trên Lenovo) | Viết code, giao việc chạy, tổng hợp kết quả, nháp báo cáo và slide |
| Acer (session ChatAcer) | Máy chạy chính: dữ liệu, huấn luyện, đánh giá; push `experiments/` |
| Lenovo | Chỉ chạy các job ghi trong RUN_PLAN, không chạy hết công suất (`scripts/run_lenovo.ps1`); có RTX 4060 8 GB cho GNN |
| Thành viên mới | Nhận trọn một việc ở mục 3 (3.1–3.4 độc lập nhau); ghi đợt chạy vào RUN_PLAN và kết luận vào KET_QUA |
| Nhóm | Sửa nháp, viết tổng quan nghiên cứu, mở đầu và kết luận; nộp bài; trình bày |
