# Tổng hợp kết quả (cập nhật 13/12/2026)

Đây là trang đọc đầu tiên về kết quả. Số liệu chi tiết nằm trong `experiments/` (mỗi file `eval_<tag>_<đợt>.md` có đủ khoảng tin cậy, các tập con và số theo từng ngày). Phân tích chi tiết đợt 8–11: [KET_QUA_DOT8_10.md](KET_QUA_DOT8_10.md).

## 0. Thiết lập chung

- **Bài toán:** chấm điểm khả năng một token Pump.fun mới **sống sót 24 giờ** tại 4 mốc sau khi tạo: 0 / 30 / 60 / 300 giây. Mỗi mốc chỉ được dùng thông tin có trước thời điểm đó.
- **Nhãn:** token sống sót nếu lên sàn trong 24 giờ, HOẶC (không bị rút cạn trong giờ đầu VÀ từ giờ 1 đến giờ 24 có ≥ 5 lệnh từ ≥ 3 ví khác ví tạo). Token lên sàn trong 5 giây đầu bị loại.
- **Dữ liệu (tag `pilot_v3`):**
  - lịch sử 10–14/8;
  - train 15–21/8 (266 nghìn token);
  - val 22–23/8 (61 nghìn);
  - test 24–27/8 (n = 181.304; 4,4% dương; 20% có ví tạo mới).
- **Chỉ số:** PR-AUC (chính) và MCC (ngưỡng chọn trên val). Báo riêng cho toàn bộ token và cho nhóm **ví tạo mới** (cold-start: ví tạo không tạo token nào trong 5 ngày trước).
- **Độ tin cậy:**
  - Mỗi mô hình chạy 3 seed.
  - Mức chênh giữa hai mô hình có khoảng tin cậy 95% tính bằng bootstrap ghép cặp theo khối 1 giờ, B = 300 (`src/evaluate.py`).
  - Hai nơi tính PR-AUC hơi khác nhau, nên số lệch nhau khoảng 0,001–0,003:
    - `summary_*.md` tính PR-AUC cho từng seed rồi lấy trung bình;
    - `eval_*.md` lấy trung bình điểm của 3 seed rồi mới tính PR-AUC.
  - Trong báo cáo, khi nói về **mức chênh**, dùng số trong `eval_*.md`.

## 1. Kết quả chính

PR-AUC trên test, lấy từ `eval_*.md`:

| Mô hình | 0 s | 30 s | 60 s | 300 s |
|---|---|---|---|---|
| GBT không đồ thị (`gbt_baseline`) | 0,263 | 0,497 | 0,566 | 0,745 |
| **GBT + lan điểm k=1, bản v3 (`gbt_graph_k1_v3`, phương pháp của nhóm)** | **0,268** | **0,505** | **0,578** | **0,748** |
| XGB-Graph + nhãn láng giềng (baseline mạnh nhất) | 0,265 | 0,503 | 0,572 | 0,743 |
| GraphSAGE + nhãn láng giềng, đã dò tham số | 0,261 | 0,500 | 0,562 | 0,718 |
| BWGNN + nhãn láng giềng, đã dò tham số | 0,261 | 0,495 | 0,560 | 0,714 |
| Stacking (v3 + tên + GRU + XGB-Graph có nhãn) | 0,270 | 0,509 | 0,578 | 0,747 |

Mức tăng của v3 so với GBT không đồ thị (KTC 95% đều > 0):

| | 0 s | 30 s | 60 s | 300 s |
|---|---|---|---|---|
| Toàn bộ | +0,005 | +0,008 | +0,012 | +0,004 |
| Ví tạo mới | +0,011 | +0,016 | +0,023 | +0,010 |

**Kết luận chính:**
1. Lan điểm TrustRank/BadRank trên đồ thị ví–token giúp ở mọi mốc. Mức tăng dương ở từng ngày test (riêng mốc 0 s có một ngày âm nhẹ). Ở nhóm ví tạo mới, mức tăng gần gấp đôi.
2. Phương pháp hơn mọi baseline đồ thị, kể cả khi các baseline được dùng cùng lượng nhãn láng giềng và GNN đã dò tham số. So với XGB-Graph có nhãn, phần hơn chỉ có ý nghĩa thống kê ở 60 s và 300 s.
3. Mức tăng tuyệt đối nhỏ: khoảng 1–2% tương đối trên toàn bộ, khoảng 4% ở nhóm ví tạo mới tại 60 s.

## 2. Kiểm tra độ tin cậy

| Kiểm tra | Kết quả | File |
|---|---|---|
| Rò rỉ (F3): xáo trộn kết cục của các token hạt giống trong từng ngày | Mức tăng gần như biến mất (KTC chứa 0 ở 7/8 ô). Bản thật hơn bản xáo trộn +0,010 đến +0,014 | `eval_pilot_v2_f3.md` |
| Độ vững | Mức tăng giữ nguyên khi bỏ token 0 lệnh, hoặc bỏ token nghi tự đẩy lên sàn | mọi `eval_*.md` |
| Tái lập trên hai máy | Acer và Lenovo lệch ≤ 0,002 (v3), ≤ 0,009 (GNN pilot_v2) | `eval_pilot_v3_f4.md`, `eval_pilot_v2_f2b_gnn.md` |
| Nhạy với tham số (A3) | 15 cấu hình trên val (cửa sổ, ngưỡng hub, suy giảm theo tuổi cạnh, k = 2 với α) đều không hơn cấu hình đặt tay quá 0,002 | `a3_grid_pilot_v3.md`, `eval_pilot_v3_a3.md` |

## 3. Ablation: lợi ích đến từ đâu

Δ = PR-AUC(biến thể) − PR-AUC(v3), toàn bộ token, ở 0 / 30 / 60 / 300 s. Dấu * nghĩa là KTC không chứa 0. Chi tiết: `eval_pilot_v3_abl.md`.

| Bỏ hoặc đổi | Δ | Đọc là |
|---|---|---|
| Bỏ điểm tốt | −0,003\* / −0,005\* / −0,004\* / −0,005\* | Phía "tốt" (TrustRank) mang phần lớn tín hiệu |
| Bỏ điểm xấu | 0,000 / −0,003\* / −0,002\* / −0,002\* | Phía "xấu" giúp từ 30 s |
| Bỏ cạnh ví tạo | ≈ 0 ở mọi mốc | Tín hiệu đến từ **ví người mua sớm**, không phải ví tạo |
| k = 2, k = 3 | −0,001 đến −0,003 | Lan 1 bước là đủ |
| Giữ ví hub | +0,002\* ở 30 s, −0,002\* ở 300 s | Giữ ngưỡng 2000 |
| Bỏ phân vai sniper (A1), bỏ bundle (A4) | ≈ 0 (bundle −0,002\* ở 60 s) | Hai cải tiến này không thêm gì |

## 4. Các hướng đã thử nhưng không giúp

Các kết quả âm này cần ghi trung thực trong báo cáo, kèm lý do.

| # | Hướng | Kết quả so với v3 | Lý do (đã kiểm tra) | File |
|---|---|---|---|---|
| A3 | Dò tham số lan điểm | Không hơn quá 0,002 | Kết quả không nhạy với tham số | `eval_pilot_v3_a3.md` |
| A5 | Nhóm người mua lặp lại | Không giúp, 300 s −0,002 | Tín hiệu đã nằm trong điểm lan | `eval_pilot_v3_v3.md` |
| B1 | Cạnh dòng tiền từ bảng `other/transfer` | \|Δ\| ≤ 0,002 | Bảng chỉ có chuyển token pump, **không có SOL**; chỉ 18% ví tạo có liên kết (4,9% ví mới) | `b1_profile_pilot_v3.md`, `eval_pilot_v3_b1.md` |
| B2 | Lịch sử ví dạng đếm để GBT tự học | +0,001 đến −0,002 | Điểm trung bình cố định đã đủ | `eval_pilot_v3_b2.md` |
| C1 | Độ giống tên token (n-gram ký tự) | −0,001 đến −0,003 | 81% token có tên giống một token đã rug, nên đặc trưng không phân biệt được | `eval_pilot_v3_c1.md` |
| C2 | GRU trên chuỗi lệnh sớm | PR-AUC 0,20 / 0,40 / 0,45 / 0,57 | Chuỗi quá ngắn (trung vị 1–10 lệnh); đặc trưng thủ công mạnh hơn | `eval_pilot_v3_c23.md` |
| C3 | Stacking | +0,004\* ở 30 s, các mốc khác ≈ 0 | Meta-learner chỉ học trên 2 ngày val | `eval_pilot_v3_c23.md` |
| F4 | Dò tham số GNN | GNN vẫn thua 0,007–0,034 | GNN thua không phải vì chưa tinh chỉnh | `eval_pilot_v3_f4.md` |

Một cải tiến **có** giúp: thống nhất định nghĩa mốc 0 (gồm mọi lệnh trong giây tạo token). Thay đổi này nâng mọi mô hình ở 0 s (GBT từ 0,227 lên 0,259) và là lý do có bản pilot_v3.

## 5. Khám phá dữ liệu (E1–E9, `explore_pilot_v2.md`)

- **E2, bundle:** 37% token có ví khác mua ngay trong slot tạo. Ngược với giả thuyết ban đầu, các token này sống **nhiều hơn** (2,3% khi không có bundle, 19,6% khi có ≥ 8 ví).
- **E3, sniper:** lịch sử sniper càng xấu thì tỉ lệ sống càng thấp (10% → 4,3%). Token không có sniper sống rất thấp (1,1%).
- **E4, người mua lặp lại:** token có ≥ 4 người mua sớm chung với một token trong 24 giờ trước sống 12,5%, so với 2,3% khi không có người mua chung.
- **E5, tên trùng:** tên trùng nhiều thì sống ít (6,6% → 2,3%). Tín hiệu này đã có trong đặc trưng nền, nên C1 không thêm được gì.
- **E6, trôi theo ngày:** tỉ lệ sống 3,7–5,3% theo ngày, không có xu hướng.
- **E7, phân tích lỗi (pilot_v2):** mô hình bỏ sót phần lớn token sống mà không có bundle (recall 17%, so với 63% khi có bundle).
- **E8, đồ thị:** bậc ví có đuôi rất dài (trung vị 3, max 87 nghìn). Ngưỡng hub 2000 bỏ 333 ví, tương ứng 19% số cạnh.
- **E9, thời điểm rút cạn:** trung vị 46 giây; 32% token bị rút trong 30 giây, 58% trong 5 phút. Đây là lý do mốc 30–60 giây quan trọng.

## 6. Hạn chế đã biết

- Tập test chỉ có 4 ngày. Các khác biệt cỡ 0,002 chưa chắc bền (xem hướng mở rộng test trong ROADMAP).
- E7 mới chạy trên pilot_v2, chưa chạy lại trên v3.
- GHRN chưa làm.
- Dataset không có chuyển SOL, nên không xây được cạnh dòng tiền thật cho mốc 0 s.
