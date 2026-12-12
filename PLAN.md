# Kế hoạch Web Mining: Radar rug pull trên Pump.fun

Cập nhật: 12/12/2026

| Mốc | Ngày | Nội dung |
|---|---|---|
| Nộp báo cáo tiến độ | **15/12** | PDF tối đa 3 trang, nhóm trưởng nộp lên Teams |
| Trình bày tiến độ | **16/12, 19/12** | |
| Nộp báo cáo BTL | **25/12** | PDF tối đa 20 trang, nhóm trưởng nộp lên Teams |
| Trình bày BTL | **26/12, 2/1** | |

Nguồn: [đề xuất gốc](docs/De_xuat_de_tai_Radar_rug_pull.pdf), [báo cáo khả thi 10/12](feasibility/BAO_CAO_KHA_THI.md), và các kết luận đã chốt trong lần trao đổi trước.

## 1. Đề tài đã chốt

**Topic:** Link analysis kết hợp AI, dạng method. Thầy chỉ yêu cầu đề tài liên quan Web Mining/AI, nên đề tài này hợp. Retrieval chỉ dùng ở mức phụ.

**Câu hỏi nghiên cứu:** Lan điểm kiểu TrustRank/BadRank trên đồ thị ví–token có giúp phát hiện sớm rug pull không? Giúp nhiều nhất ở đâu?

**Câu chuyện chính, ở nhóm cold-start:** Ví tạo mới (~33% số token) chưa có lịch sử, nên đặc trưng theo từng ví không dùng được. Lúc này chỉ còn thông tin từ link: ví nạp tiền và các ví mua sớm.

| Thành phần | Nội dung |
|---|---|
| Bài toán | Chấm điểm "khả năng sống sót" của mỗi token mới ở 4 mốc: 0 s, 30 s, 1 phút, 5 phút. Chỉ dùng thông tin có trước mốc chấm |
| Nhãn | Giữ nguyên định nghĩa trong đề xuất (24 giờ). Bỏ các token tự lên sàn trong 5 giây đầu. **Bổ sung:** bỏ các token lên sàn chủ yếu nhờ ví tạo hoặc cụm của ví tạo mua (nhiễu nhãn do bot) |
| Phương pháp của nhóm | Personalized PageRank / TrustRank–BadRank trên đồ thị nhiều loại đỉnh, tôn trọng thời gian và bỏ hub, cộng embedding tên token. Điểm lan được đưa làm đặc trưng vào GBT |
| Baseline | (0) GBT không dùng đồ thị · (1) XGB-Graph [GADBench] · (2) BWGNN · (3) GHRN. Nếu kịp thì thêm GraphSAGE |
| Metric | PR-AUC (chính) và MCC. Chạy 3 seed, báo trung bình ± độ lệch |
| Chia dữ liệu | Theo thời gian: train 15–31/8, val 1–10/9 (**chọn tham số ở đây**), test 11/9–7/10. Bản gọn nếu thiếu thời gian: train 7 ngày, val 3 ngày, test 7 ngày |
| Báo cáo kết quả | Hai nhóm: (a) toàn bộ token, (b) token có ví tạo mới |

Phương pháp không cần thắng cả ba baseline. Ngang XGB-Graph mà rẻ hơn và dễ giải thích hơn, hoặc thắng ở nhóm cold-start, đều là kết luận hợp lệ.

## 2. Phương pháp chi tiết

### 2.1 Đồ thị

| Đỉnh | Cạnh | Có từ mốc |
|---|---|---|
| Token, ví tạo | ví tạo → token | 0 s |
| Ví mua sớm | ví → token (mua trong cửa sổ đến mốc chấm, trọng số theo SOL) | 30 s trở đi |
| Ví nạp tiền *(tùy chọn)* | ví nạp → ví tạo (1–2 bước, crawl RPC) | 0 s |

- **Bỏ hub:** ví có số token vượt ngưỡng (bot sniper, sàn) bị loại. Ngưỡng chọn trên val, ví dụ từ phân vị 99 của độ.
- **Đặc trưng đỉnh token:** embedding tên và ký hiệu token (sentence-transformers nhỏ, chạy CPU).

**Lưu ý quan trọng:** ở mốc 0 s, token của ví tạo mới chưa có cạnh mua. Nếu không có cạnh dòng tiền, thông tin duy nhất từ link lẫn từ nội dung là embedding tên. Vì vậy cạnh dòng tiền quyết định độ mạnh của câu chuyện cold-start ở mốc 0 s. Nếu bỏ cạnh này thì câu chuyện chuyển sang mốc 30 s và 1 phút.

### 2.2 Lan điểm theo thời gian (chống rò rỉ)

1. Chụp snapshot theo **mỗi giờ**. Seed của snapshot giờ *h* là các token có kết cục đã xảy ra trước *h*. Kết cục gồm thời điểm bị rút cạn và thời điểm lên sàn, lấy từ timestamp của kết cục, không phải nhãn 24 giờ.
2. Lan 2 vector trên ma trận kề thưa (scipy): điểm xấu từ seed rug, điểm tốt từ seed sống sót. Bước lan k ∈ {1, 2, 3}, hoặc PPR với hệ số α. Có thể giảm trọng số theo tuổi cạnh.
3. Khi chấm token *x* ở mốc *t*: ghép điểm lan của ví tạo, ví nạp và các ví mua đến *t* (lấy mean, max, tổng có trọng số), cộng thêm cạnh mua của chính *x* đến *t*.
4. Đặc trưng = điểm lan gộp + đặc trưng baseline → GBT. Toàn bộ tham số (k, α, ngưỡng hub, cách gộp) chọn trên val.

### 2.3 Ablation bắt buộc

- Chỉ cạnh ví tạo · thêm cạnh mua sớm · thêm cạnh dòng tiền · thêm embedding tên.
- Có và không bỏ hub; k = 1, 2, 3.
- Điểm xấu riêng, điểm tốt riêng, cả hai.

### 2.4 Thành phần AI (theo mức ưu tiên)

1. **Embedding tên token:** làm chắc, rẻ, đóng góp vào phương pháp chính.
2. **LLM giải thích cảnh báo trên demo:** làm nếu còn 1 ngày, chỉ để tăng điểm demo.
3. **LLM tóm tắt hồ sơ ví (kiểu UniDetect):** không làm, chỉ đưa vào related work.

## 3. Dữ liệu

**Nguồn:** [Slinky21/Pumpfun_v2_dataset](https://huggingface.co/datasets/Slinky21/Pumpfun_v2_dataset) trên Hugging Face.
- Giấy phép CC-BY-4.0. Phải ghi nguồn: *Data provided by [Slink21]. Pumpfun Solana Dataset (2026).*
- Dữ liệu là file Parquet, mỗi file 12 giờ, từ 10/8 đến khoảng 10/2026.

| Bảng | Dung lượng | Dùng cho Web Mining |
|---|---|---|
| `create` | 0,6 GB | ✅ Token, ví tạo, tên và ký hiệu |
| `trade` | 36,3 GB | ✅ Lệnh mua bán trên quỹ (bonding curve) |
| `graduate` | < 0,1 GB | ✅ Thời điểm lên sàn |
| `swap` | 277,5 GB | ❌ Giao dịch sau khi lên sàn, không cần |
| `txmeta`, `program`, `other` | 49 GB | ❌ Không cần, trừ khi muốn thêm đặc trưng phí ưu tiên |

**Chỉ cần khoảng 37 GB, không phải 363 GB.** Không tải cả bảng `trade`: dùng `src/data/build_tables.py` đọc từng file 12 giờ, lọc chỉ giữ 24 giờ đầu của mỗi token và các cột cần, rồi lưu Parquet nhỏ vào `data/processed/`.

Lưu ý từ README:
- `is_buy` là `NULL` với lệnh bán, không phải `false`.
- Token có thể lên sàn chỉ vài giây sau khi tạo; đề xuất đã có quy tắc bỏ các token này.

| Việc | Ghi chú |
|---|---|
| Crawl nguồn tiền của ví tạo *(tùy chọn)* | Script có sẵn: `feasibility/crawl_funding.py`. Mỗi người một key Helius free, lưu cache theo ví nguồn. Chỉ crawl ví tạo **mới**. **Hạn chót 18/12**, chưa xong thì bỏ |

Các bảng xử lý (`data/processed/`, Parquet):

- `tokens`: mint, creator, created_at, name, symbol, label, rug_at, graduated_at, is_new_creator
- `trades_24h`: mint, wallet, ts, offset_s, is_buy, sol, real_sol_reserves
- `features_{0s,30s,60s,300s}`: đặc trưng baseline tại từng mốc chấm

## 4. Lịch

> **Lịch cập nhật 12/12, thí nghiệm cải tiến và kế hoạch khám phá dữ liệu: xem [docs/ROADMAP.md](docs/ROADMAP.md).** Bảng dưới là lịch ban đầu.

| Ngày | Việc | Xong khi |
|---|---|---|
| **12–13/12** | Dựng repo, loader, nhãn. Chạy thử trên vài ngày. Báo bạn về lỗi websocket và tx v1 | Có bảng `tokens` có nhãn và PR-AUC baseline đầu tiên |
| **14/12** | Baseline 4 mốc và bản lan điểm đầu tiên trên dữ liệu nhỏ. Viết báo cáo tiến độ | Có số liệu sơ bộ cho báo cáo tiến độ |
| **15/12** | **Nộp báo cáo tiến độ** (3 trang): bài toán, dữ liệu, phương pháp, kết quả sơ bộ, kế hoạch | Đã nộp |
| **15–16/12** | Xử lý toàn bộ cửa sổ thí nghiệm (train 15–31/8, val 1–10/9, test 11/9–7/10). **16/12: trình bày tiến độ lần 1** | Có bảng xử lý đầy đủ |
| **16–18/12** | Lan điểm theo snapshot, gộp đặc trưng, chọn tham số trên val. Cài GADBench. Crawl nguồn tiền song song | Kết quả val của phương pháp, tách nhóm cold-start. **18/12: quyết định giữ hay bỏ cạnh dòng tiền** |
| **19/12** | **Trình bày tiến độ lần 2**: kết quả chính so với baseline | |
| **19–21/12** | Chạy XGB-Graph, BWGNN, GHRN. Thêm embedding tên token | Bảng kết quả chính ở 4 mốc, cả hai nhóm |
| **21–22/12** | Ablation, 3 seed, phân tích lỗi. Đóng băng code | Toàn bộ bảng và hình |
| **23–25/12** | Viết báo cáo (tối đa 20 trang). **25/12: nộp** | Đã nộp |
| **26/12, 2/1** | Trình bày. Chuẩn bị slide và demo (giải thích cảnh báo bằng LLM nếu kịp) | |

**Điểm dừng an toàn:** nếu đến 20/12 các GNN baseline vẫn chưa chạy được, chỉ nộp với baseline 0 + XGB-Graph + GraphSAGE, và ghi rõ hạn chế trong báo cáo.

## 5. Chia việc (Web Mining)

| Mảng | Việc | Phụ thuộc |
|---|---|---|
| A. Dữ liệu và nhãn | Tải, lọc, bảng `tokens` và `trades_24h`, timestamp kết cục, lọc nhiễu nhãn | Không; làm đầu tiên |
| B. Baseline và đánh giá | Đặc trưng 4 mốc, GBT, khung đánh giá chung (PR-AUC, MCC, nhóm cold-start, seed) | A |
| C. Phương pháp đồ thị | Snapshot, PPR/BadRank, bỏ hub, gộp đặc trưng, ablation | A; dùng khung đánh giá của B |
| D. Baseline SOTA và AI | GADBench (XGB-Graph, BWGNN, GHRN), embedding tên, crawl nguồn tiền | A |
| E. Báo cáo và demo | Related work, viết báo cáo, slide, demo | Kết quả của B, C, D |

**Quy tắc chung:** mọi mô hình đều dùng cùng split, cùng bộ đặc trưng nền và cùng hàm đánh giá (`eval.py`), để phép so sánh công bằng.

## 6. Cấu trúc repo đề xuất

```
Web Mining/
├── PLAN.md
├── docs/                   # đề xuất, ghi chú
├── feasibility/            # script và kết quả kiểm tra khả thi 10/12
├── data/                   # (gitignore) raw/, interim/, processed/
├── src/
│   ├── data/               # đọc HF, lọc, nhãn, split
│   ├── features/           # đặc trưng baseline theo mốc
│   ├── graph/              # snapshot, ma trận kề, PPR/BadRank
│   ├── models/             # gbt.py, gadbench_adapter.py, text_embed.py
│   └── eval.py             # PR-AUC, MCC, nhóm cold-start
├── crawl/                  # nguồn tiền (từ feasibility/crawl_funding.py)
├── experiments/            # config và kết quả từng lần chạy
└── report/
```

## 7. Rủi ro

| Rủi ro | Xử lý |
|---|---|
| Rò rỉ thời gian trong lan điểm | Seed lấy theo timestamp kết cục, snapshot theo giờ, có unit test: không cạnh nào xuất hiện sau mốc chấm |
| Mức cải thiện nhỏ trên toàn bộ token (như bản thử: 0,35 → 0,37) | Đã đóng khung trước câu chuyện cold-start, báo cáo cả hai nhóm một cách trung thực |
| DGL không tương thích với PyTorch mới | Cài thử ngay 13–14/12. Lỗi thì dùng bản PyG của BWGNN/GHRN, hoặc môi trường conda riêng |
| Dữ liệu quá lớn so với máy cá nhân | Lọc 5 phút và 24 giờ, chỉ giữ các cột cần; mỗi người xử lý một khoảng ngày |
| Phần dùng chung (vai 3) không xong trước 20/12 | Web Mining tự làm bảng nhãn và đặc trưng tối thiểu (mảng A, B), không chờ |
| Crawl nguồn tiền chậm | Hạn chót 17/12, sau đó bỏ. Câu chuyện chuyển sang mốc 30 s và 1 phút |

## 8. Việc cần làm ngay (hôm nay và ngày mai)

1. Hỏi thầy: báo cáo tiến độ 15/12 cần những mục gì, có cần demo không.
2. Xin bạn đề xuất các script `badrank_check.py`, `graphsage_check.py` (để đối chiếu).
3. Báo bạn: websocket PumpPortal sót khoảng 90% token; code giải mã cần `maxSupportedTransactionVersion: 1`.
4. Mỗi người tạo key Helius free nếu làm cạnh dòng tiền.
5. Chạy `python -m src.data.build_tables` cho cửa sổ thí nghiệm, chia các khoảng ngày cho nhiều người.

## 9. Tiến độ

**12/12: pipeline chạy được từ đầu đến cuối trên 9 ngày dữ liệu (10–18/8).** Chạy thử nhanh: 1 seed, train 13–15/8, val 16/8, test 17–18/8, không tinh chỉnh tham số lan điểm.

Kiểm tra dữ liệu và nhãn:
- 340 nghìn token, trong đó 4,24% sống sót và 1,63% lên sàn trong 24 giờ. Khớp với đề xuất (4–6% và 1,6%).
- Ví tạo mới chiếm 21,9% số token. Tỉ lệ sống sót của nhóm này là 10,3%, cao hơn hẳn ví cũ (3,7%).

PR-AUC trên test (tỉ lệ dương 4,5%). "Cold" là nhóm token có ví tạo mới:

| Mốc | GBT | GBT + lan điểm k=1 | GBT + lan điểm k=2 | GBT (cold) | + k=1 (cold) | + k=2 (cold) |
|---|---|---|---|---|---|---|
| 0 s | 0,249 | 0,251 | 0,249 | 0,204 | 0,212 | 0,206 |
| 30 s | 0,507 | 0,522 | 0,523 | 0,522 | 0,550 | 0,547 |
| 60 s | 0,566 | 0,581 | 0,579 | 0,581 | 0,607 | 0,606 |
| 300 s | 0,750 | 0,755 | 0,754 | 0,737 | 0,746 | 0,746 |

Nhận xét ban đầu:
- Lan điểm giúp rõ nhất ở mốc 30 s và 60 s: tăng khoảng 0,015 trên toàn bộ token và khoảng 0,027 ở nhóm cold-start. Đúng như câu chuyện đã đặt ra.
- Ở mốc 0 s gần như không tăng, vì lúc đó chưa có cạnh mua sớm. Đây là lý do nên thêm cạnh dòng tiền.
- k=2 chưa hơn k=1. Cần chọn k, alpha và ngưỡng hub trên tập val.

Việc tiếp theo:
1. Chạy `build_tables` cho toàn bộ 15/8–7/10 (khoảng 10 GB sau khi lọc).
2. Tăng tốc `propagate.py`: hiện mất khoảng 5 phút cho mỗi 6 ngày với snapshot theo giờ.
3. Chọn tham số trên val, chạy 3 seed.

### Kết quả pilot (12/12, chạy trên Acer)

> **Lưu ý (12/12):** bản này dùng lịch sử ví tạo không cố định và chưa khử trùng lệnh. Lệnh trùng hóa ra chỉ tập trung ở hai file chồng nhau ngày 10/8 (ngoài khoảng chấm điểm). Trên 15–28/8 chỉ trùng 0,01%, nên ảnh hưởng không đáng kể. Số liệu cho báo cáo lấy từ `pilot_v2` bên dưới.

### Kết quả pilot_v2 (12/12, Acer): số liệu dùng cho báo cáo

Khử trùng lệnh, lịch sử ví tạo cố định 5 ngày, bootstrap ghép cặp theo khối 1 giờ (B = 500). Chi tiết: [experiments/eval_pilot_v2.md](experiments/eval_pilot_v2.md), [experiments/audit_pilot_v2.md](experiments/audit_pilot_v2.md).

Δ PR-AUC (GBT + lan điểm k=1 trừ GBT) trên test 24–27/8 (181 nghìn token), kèm KTC 95%:

| Mốc | Toàn bộ | Ví tạo mới (20%) |
|---|---|---|
| 0 s | +0,001 [−0,002; +0,003] | +0,002 [−0,001; +0,004] |
| 30 s | +0,009 [+0,006; +0,013] | +0,017 [+0,010; +0,024] |
| 60 s | +0,015 [+0,012; +0,018] | +0,025 [+0,018; +0,031] |
| 300 s | +0,005 [+0,004; +0,007] | +0,010 [+0,007; +0,015] |

- Mức tăng ở 30 s, 60 s và 5 phút có ý nghĩa thống kê: KTC không chứa 0, dương ở cả 4 ngày test. Kết quả vẫn giữ khi bỏ token 0 lệnh hoặc bỏ token nghi tự lên sàn.
- Ở nhóm ví tạo mới, mức tăng gần gấp đôi.
- Mốc 0 s: k=1 không có ý nghĩa; k=2 có ý nghĩa nhưng rất nhỏ (+0,003).
- k=2 không hơn k=1 ở các mốc sau.
- Dữ liệu: không có giờ trống, sống sót 4,4%, 11,7% token không có lệnh nào, 147/8.416 token lên sàn nghi do ví tạo tự đẩy.

Train 15–21/8 (266 nghìn token), val 22–23/8 (61 nghìn), test 24–27/8 (181 nghìn token, 4,4% sống sót, 20,9% có ví tạo mới). Trung bình 3 seed, độ lệch giữa các seed ≤ 0,004. Chi tiết: [experiments/summary_pilot.md](experiments/summary_pilot.md).

PR-AUC trên test:

| Mốc | GBT | + lan điểm k=1 | Tăng | GBT (cold) | + k=1 (cold) | Tăng (cold) |
|---|---|---|---|---|---|---|
| 0 s | 0,233 | 0,234 | +0,001 | 0,170 | 0,170 | 0 |
| 30 s | 0,495 | 0,504 | +0,009 | 0,445 | 0,461 | +0,016 |
| 60 s | 0,562 | 0,574 | +0,012 | 0,509 | 0,532 | +0,023 |
| 300 s | 0,741 | 0,747 | +0,006 | 0,681 | 0,692 | +0,011 |

Nhận xét:
- Lan điểm giúp ở mốc 30 s, 60 s và 5 phút. Ở nhóm ví tạo mới, mức tăng gần gấp đôi so với toàn bộ token, khớp với câu chuyện cold-start. Mức tăng lớn nhất ở 60 s.
- Ở mốc 0 s không tăng, vì chưa có cạnh mua sớm; lịch sử ví tạo thì baseline đã có. Muốn cải thiện mốc 0 s phải thêm cạnh dòng tiền.
- k=2 không hơn k=1: bước lan thứ hai không mang thêm thông tin.
- Mức tăng tuyệt đối nhỏ (khoảng 2–4% tương đối). Độ lệch giữa các seed chưa phản ánh dao động của dữ liệu, nên cần thêm khoảng tin cậy bootstrap trên tập test.

Việc tiếp theo:
1. Khoảng tin cậy bootstrap cho mức tăng.
2. Chọn alpha, ngưỡng hub, cửa sổ thời gian trên val.
3. Baseline SOTA: XGB-Graph (CPU), GraphSAGE / BWGNN / GHRN bằng PyG trên GTX 1650.
4. Cạnh dòng tiền cho mốc 0 s (tùy chọn, hạn 18/12).

### Chạy trên máy Acer (tập pilot)

Mặc định chạy tập pilot 18 ngày: lịch sử 10–14/8, train 15–21/8, val 22–23/8, test 24–27/8. Bản đầy đủ 60 ngày dùng `--preset full`.

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_acer.ps1
```

Một lệnh chạy hết các bước: lấy dữ liệu (~38 file trade, ~3 GB sau khi lọc), nhãn, đặc trưng, lan điểm k=1 và k=2, GBT (baseline, + k=1, + k=2; 4 mốc, 3 seed), bảng kết quả, đẩy `experiments/` lên GitHub. Ước tính 1,5–2 giờ. Bị ngắt thì chạy lại đúng lệnh đó, các bước đã xong được bỏ qua. Kết quả: `experiments/summary_pilot.md`.
