# Lộ trình 13/12 → 2/1: Radar rug pull (Web Mining)

Cập nhật 12/12. Bổ sung cho [PLAN.md](../PLAN.md), mục 4 (lịch) và mục 9 (tiến độ).

**Nguyên tắc chạy:** viết code trên Lenovo (chỉ sửa code và dùng git), mọi bước chạy dữ liệu giao Acer qua session ChatAcer. Kaggle để dự phòng: dùng khi GNN hết VRAM hoặc cần dò nhiều tham số.

---

## 0. Hiện trạng (12/12)

| Hạng mục | Trạng thái |
|---|---|
| Dữ liệu, nhãn, đặc trưng 4 mốc (pilot: train 15–21/8, val 22–23/8, test 24–27/8) | Xong |
| Phương pháp lan điểm k=1, k=2 + GBT | Xong. Tăng có ý nghĩa ở 30 s, 60 s, 300 s; ví tạo mới tăng gần gấp đôi; 0 s không tăng |
| Kiểm tra dữ liệu (audit), khoảng tin cậy bootstrap (evaluate) | Xong |
| Baseline SOTA: XGB-Graph, GraphSAGE, BWGNN | Đang chạy trên Acer. GraphSAGE và BWGNN đến giờ thấp hơn GBT không đồ thị |
| GHRN | Chưa làm. Có thể bỏ, ghi rõ trong báo cáo |

---

## 1. Lịch

| Ngày | Việc (người làm) | Xong khi |
|---|---|---|
| **13/12 (CN)** | Claude: nháp báo cáo tiến độ 3 trang. Acer: xong SOTA. Khám phá E1, E2, E9 (mục 3) | Có nháp báo cáo, bảng SOTA |
| **14/12** | Nhóm: đọc, sửa nháp, làm slide tiến độ (5–7 slide). Claude: baseline công bằng F1–F3 (mục 2). Acer: chạy F1–F3 | Bản PDF cuối, slide |
| **15/12** | **Nhóm trưởng nộp báo cáo tiến độ lên Teams.** Claude: viết nhóm A (A1, A2, A4, A5). Acer: khám phá E3–E6 | Đã nộp |
| **16/12** | **Trình bày tiến độ lần 1.** Acer: chạy nhóm A. Claude: A3 (chọn tham số trên val) | Có kết quả nhóm A trên val |
| **17/12** | **Quyết định B1** (cạnh dòng tiền), dựa trên E1. Claude: C1 (nhúng tên token). Acer: chạy A3, C1 | Bảng nhóm A + C1 |
| **18/12** | Claude: B1 nếu khả thi, hoặc C2 (GRU chuỗi lệnh). Acer: chạy | |
| **19/12** | **Trình bày tiến độ lần 2.** Claude: C2 hoặc B1 (phần còn lại). Quyết định có mở rộng tập test không (mục 5) | |
| **20/12** | Claude: stacking + Correct & Smooth (C3). Acer: chạy bản cuối với 3 seed | Bảng kết quả chính |
| **21/12** | Ablation đầy đủ (mục 4), phân tích lỗi E7, ví dụ minh họa. Nhóm: tổng quan nghiên cứu | Toàn bộ bảng và hình |
| **22/12** | **Đóng băng code.** Chạy lại toàn bộ từ đầu trên Acer để kiểm tra tái lập | Kết quả khớp |
| **23–24/12** | Viết báo cáo cuối (≤ 20 trang): Claude nháp phần phương pháp và thí nghiệm, nhóm viết phần tổng quan, mở đầu, kết luận | Bản đầy đủ |
| **25/12** | **Nộp báo cáo BTL** | Đã nộp |
| **26/12, 2/1** | **Trình bày BTL.** Slide và demo: radar chấm token kèm giải thích | |

**Điểm dừng an toàn:**
- Đến 19/12 mà nhóm A không cải thiện trên val: giữ phương pháp hiện tại, dồn sức cho ablation và phân tích.
- Đến 20/12 mà B1 hoặc C2 chưa xong: bỏ, ghi vào hướng phát triển.

---

## 2. Danh sách thí nghiệm

### F. Baseline công bằng và kiểm tra (ưu tiên cao nhất, trước 16/12)

| # | Thí nghiệm | Câu hỏi trả lời |
|---|---|---|
| F1 | Label propagation thuần (không GBT) trên đồ thị ví–token | Chỉ riêng lan nhãn đạt bao nhiêu? |
| F2 | Correct & Smooth trên dự đoán GBT; GNN có nhãn láng giềng làm đầu vào (label trick) | Nếu baseline cũng được dùng nhãn láng giềng thì phương pháp còn hơn không? |
| F3 | Nhãn xáo trộn ngẫu nhiên khi lan điểm | Kiểm tra rò rỉ: mức tăng phải biến mất |
| F4 | Dò nhẹ tham số GNN (hidden, lr, dropout) trên val | GNN thua có phải do chưa tinh chỉnh? |

### A. Cải tiến lõi link analysis (15–17/12)

| # | Ý tưởng | Giả thuyết | Mốc kỳ vọng tăng |
|---|---|---|---|
| A1 | Phân vai cạnh: ví tạo / sniper (cùng slot với lúc tạo) / mua sớm / bán sớm; mỗi vai một điểm | Người trong cuộc mang tín hiệu mạnh hơn người mua thường | 30 s, 60 s |
| A2 | Trọng số cạnh theo SOL và độ sớm; suy giảm theo thời gian cho kết cục cũ | Ví lớn và mua sớm quan trọng hơn; chiêu lừa thay đổi theo thời gian | mọi mốc |
| A3 | Chọn alpha, ngưỡng hub, cửa sổ, hệ số suy giảm trên val | Tham số đặt tay chưa tối ưu | mọi mốc |
| A4 | Đặc trưng bundle: số ví mua trong cùng slot hoặc cùng giao dịch lúc tạo | Bundle là dấu hiệu tự bơm. *E2 (13/12): ngược lại, bundle đi kèm tỉ lệ sống sót cao hơn (2,3% → 19,6%); vẫn là đặc trưng mạnh, giữ A4 nhưng không giả định chiều* | 0 s, 30 s |
| A5 | Đặc trưng nhóm người mua: tỉ lệ ví có lịch sử xấu, số ví rug quen mặt, độ trùng người mua với các token trước của cùng ví tạo | Nhóm lừa đảo quay lại cùng nhau | 30 s, 60 s |

### B. Dữ liệu mới (quyết định 17/12)

| # | Ý tưởng | Điều kiện |
|---|---|---|
| B1 | Cạnh dòng tiền: ví nạp SOL cho ví tạo và ví mua sớm trước khi token ra đời | E1 cho thấy HF có dữ liệu chuyển SOL; nếu không có thì dùng RPC (chậm, có thể giới hạn tốc độ) |
| B2 | Học điểm uy tín ví (hồi quy hoặc embedding theo thời gian) thay cho công thức cố định | Sau A, nếu còn thời gian |

### C. Thành phần AI bổ trợ (17–20/12)

| # | Thành phần | Loại | Ghi chú |
|---|---|---|---|
| C1 | Nhúng tên và ký hiệu token, đo độ giống với token đã rug trong 24 giờ trước | NLP | Rẻ; giúp được **mốc 0 s** |
| C2 | GRU hoặc Transformer trên chuỗi lệnh 30–300 giây đầu | DL tuần tự | Chạy trên GTX 1650 của Acer |
| C3 | Stacking (meta-learner học trên val) + Correct & Smooth | Ensemble | Làm cuối cùng |

---

## 3. Kế hoạch khám phá dữ liệu (trả lời trước khi viết code cải tiến)

Mỗi câu hỏi do Acer chạy. Kết quả ghi vào `experiments/explore_<tên>.md`.

| # | Câu hỏi | Cách kiểm tra | Dùng cho | Hạn |
|---|---|---|---|---|
| E1 | Dataset HF có giao dịch chuyển SOL giữa các ví không (bảng txmeta / other / program)? | Đọc schema và vài nghìn dòng mẫu từ xa qua DuckDB; tìm cột from/to/lamports | B1 | 13/12 |
| E2 | Bundle phổ biến đến đâu, và tỉ lệ sống sót khác thế nào? | Đếm số ví mua trong slot tạo token; so sánh tỉ lệ sống sót theo nhóm | A4 | 13/12 |
| E3 | Sniper có lịch sử xấu xuất hiện ở bao nhiêu % token, và liên quan thế nào đến nhãn? | Gắn vai cho cạnh, tính tỉ lệ sống sót theo vai | A1 | 15/12 |
| E4 | Người mua sớm có trùng lặp giữa các token của cùng ví tạo, hoặc giữa các ví tạo khác nhau không? | Chỉ số Jaccard giữa tập người mua sớm của các token liên tiếp | A5 | 15/12 |
| E5 | Bao nhiêu % token có tên gần trùng với một token đã rug trong 24 giờ, và tỉ lệ sống sót ra sao? | So khớp tên đã chuẩn hóa, sau đó dùng độ giống nhúng | C1 | 15/12 |
| E6 | Tỉ lệ sống sót và độ quan trọng đặc trưng có trôi theo ngày không? | So theo ngày trong audit; độ quan trọng GBT theo cửa sổ | A2 | 15/12 |
| E7 | Mô hình sai ở những kiểu token nào? | Xem top sai dương và sai âm: sống sót nhờ hoạt động muộn, tự lên sàn, token 0 lệnh… | Phân tích lỗi trong báo cáo | 21/12 |
| E8 | Đồ thị ví–token: phân phối bậc, tỉ lệ ví hub, số thành phần liên thông | Thống kê trên snapshot | Chọn ngưỡng hub; mô tả dữ liệu trong báo cáo | 13/12 |
| E9 | Phân bố thời gian từ lúc tạo đến khi bị rút cạn | Biểu đồ rug_ts − created_ts | Giải thích vì sao mốc 30–60 s quan trọng | 13/12 |

---

## 4. Ablation bắt buộc trong báo cáo cuối

| Biến thể | Bỏ hoặc đổi gì |
|---|---|
| Đầy đủ | — |
| − lan điểm | chỉ GBT với đặc trưng nền |
| − điểm tốt / − điểm xấu | chỉ dùng một phía (BadRank hoặc TrustRank) |
| − bỏ hub | giữ ví hub |
| − cạnh ví tạo | chỉ cạnh người mua |
| − phân vai cạnh (A1), − trọng số (A2), − bundle (A4), − nhóm người mua (A5) | từng cải tiến nhóm A |
| − cạnh dòng tiền (B1) | nếu có B1 |
| − nhúng tên (C1), − GRU (C2), − stacking (C3) | từng thành phần AI |
| k = 1 / 2 / 3 | số bước lan |

Mọi dòng đều báo PR-AUC, MCC, nhóm ví tạo mới, khoảng tin cậy bootstrap so với "đầy đủ", và 3 seed.

---

## 5. Câu hỏi mở cần quyết định

1. **Mở rộng tập test (19/12):** giữ pilot (test 4 ngày), hay mở rộng test sang 28/8–10/9 để kết quả chắc hơn? Cần thêm khoảng 25 file trade, tức vài giờ tải trên Acer.
2. **GHRN:** làm thêm hay ghi là hạn chế?
3. **Demo:** web nhỏ chấm điểm token theo thời gian thực từ dữ liệu đã lưu, hay chỉ notebook?

---

## 6. Ai làm gì

| Người / máy | Việc |
|---|---|
| Claude (Lenovo) | Viết code, giao Acer chạy, tổng hợp kết quả, viết nháp báo cáo và slide |
| Acer (ChatAcer) | Chạy mọi bước dữ liệu, huấn luyện, khám phá; đẩy kết quả lên GitHub |
| Nhóm | Chia mảng A–E (PLAN.md mục 5); đọc và sửa nháp; viết tổng quan nghiên cứu; nộp bài; trình bày |
