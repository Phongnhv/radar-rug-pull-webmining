# Kiểm tra khả thi: link analysis trên đồ thị dòng tiền (Pump.fun)

Ngày đo: 10/12/2026. Dữ liệu: Solana mainnet qua RPC công khai, không dùng key trả phí.

## Mẫu

- Lấy mẫu **trực tiếp trên chain**, qua tài khoản mint authority của Pump.fun. Không dùng websocket, vì websocket sót nhiều token (xem mục 1).
- Khung thời gian: 144 phút, kết thúc khoảng 2 giờ trước lúc đo. Lấy 1/6 số lệnh tạo, được **437 token** từ **190 ví tạo**.
- Kết cục đọc từ trạng thái quỹ (bonding curve) **2–4 giờ sau khi tạo**.
- Lưu ý: kết cục chỉ là xấp xỉ "bị rút cạn" (quỹ còn dưới 0,01 SOL), **không phải** nhãn 24 giờ của đề tài.

## Kết quả

### 1. Nguồn dữ liệu

| Hạng mục | Kết quả |
|---|---|
| Tốc độ tạo token thật | ~26–40 nghìn/ngày (đo hai lần, ở hai khung giờ khác nhau) |
| Websocket PumpPortal miễn phí | chỉ bắt được **~8–12%** số token (86 token / 25 phút, so với ~700 trên chain). Kiểm tra trên mẫu: 4/49 lệnh CreateV2 có trong websocket |
| Giao dịch version 1 | Solana đã có tx v1. Code phải truyền `maxSupportedTransactionVersion: 1`, nếu không sẽ lỗi `-32015` |
| Giải mã lệnh tạo | Lệnh `CreateV2` của Pump.fun: tài khoản [0] là mint, [2] là bonding curve, [5] là ví tạo |

**Hệ quả:** nếu chương trình thu luồng tháng 12 của nhóm dùng websocket PumpPortal miễn phí thì có thể đang **mất khoảng 90% token**. Cần kiểm tra lại ngay. Nên thu từ chain, qua `logsSubscribe` hoặc RPC/websocket của Helius free.

### 2. Crawl nguồn tiền

| Hạng mục | Kết quả |
|---|---|
| Request trung bình / ví tạo (cả 2 bước) | 2,5 |
| Thời gian / ví (RPC công khai) | ~1,2 s (bước 1), ~1,7 s (bước 2) |
| Lỗi 429 (vượt giới hạn tốc độ) | từ 4% (lúc thưa) đến ~30% (lúc dồn dập) |
| Tìm được nguồn tiền | 51% ví tạo; 49% còn lại là ví cũ có hơn 1.000 giao dịch, không cần lần nguồn tiền |

**Khả thi về kỹ thuật.** Với 3–5 key Helius free (10 request/giây mỗi key), crawl khoảng 100 nghìn ví tạo mất vài giờ.

### 3. Tín hiệu: phát hiện chính

| Nhóm token theo ví tạo | Tỉ lệ token |
|---|---|
| Ví cũ (hơn 1.000 giao dịch, bot tạo hàng loạt **dùng lại cùng một ví**) | **67%** |
| Ví mới, nguồn tiền là ví thường → **đồ thị dòng tiền dùng được** | **17%** |
| Ví mới, nguồn tiền là hub (sàn giao dịch/bot, từ 1.000 giao dịch trở lên) → không nối được | 16% |

- 10 ví tạo nhiều nhất làm ra 32% số token trong mẫu, có ví tạo 22 token trong 1/6 mẫu.
- Cụm cùng nguồn tiền tìm thấy trong mẫu: 2 cụm, gồm 6 ví và 6 token, cả 6 token đều bị rút cạn. Mẫu nhỏ nên số cụm bị đánh giá thấp.
- Tỉ lệ bị rút cạn:

| Nhóm | Bị rút cạn |
|---|---|
| Toàn mẫu | 86% |
| Ví tạo dưới 1 giờ tuổi | 78% |
| Ví tạo từ 24 giờ tuổi trở lên, hoặc ví cũ | 88% |
| Ví tạo có hơn 1 token trong mẫu | 92% |

- Ví mới **không** rug nhiều hơn ví cũ, nên giả thuyết "kẻ rug liên tục đổi ví" **không phải hiện tượng chính** ở thời điểm đo.
- 3 trong 6 token lên sàn đến từ cùng một ví tạo hàng loạt, nhiều khả năng là bot tự đẩy cho lên sàn. Đây là **nhiễu nhãn**, cần xử lý.

## Kết luận

1. **Crawl được.** Chi phí hợp lý nếu có key free. Không cần dịch vụ trả phí.
2. **Đồ thị dòng tiền chỉ giúp được khoảng 17% số token** (ví mới có nguồn tiền truy được). Phần lớn token đến từ ví cũ dùng lại, và lịch sử của chính ví tạo đã nắm được nhóm này. Vì vậy, nếu đo trên **toàn bộ** token thì mức tăng có thể nhỏ, giống bản BadRank cũ.
3. **Đề xuất đóng khung lại:** làm **link analysis cho bài toán "người tạo mới" (cold-start)**.
   - Ở mốc 0 giây, với ví tạo mới (~33% token), đặc trưng lịch sử người tạo gần như trống. Link qua dòng tiền và qua các ví mua sớm là nguồn thông tin duy nhất.
   - Đánh giá chính trên tập con này, cộng thêm kết quả trên toàn bộ token.
   - Phương pháp: đồ thị nhiều loại đỉnh (ví tạo – ví nguồn – token – ví mua sớm), lan điểm TrustRank/BadRank có thời gian, bỏ hub.
4. **Việc cần làm tiếp trên dữ liệu lịch sử (HF):**
   - Đo PR-AUC ở mốc 0 giây cho tập ví tạo mới, có và không có đặc trưng nhóm nguồn tiền.
   - Nếu tăng rõ thì chốt hướng. Nếu không thì chuyển sang đồ thị các ví mua sớm (vòng sniper) để hỗ trợ mốc 30 giây và 1 phút.

## Tài liệu tham khảo chính

- Szwajcok et al., *Meme Coin Factories: Uncovering Large-Scale Manipulations on pump.fun*, CCS'26, arXiv:2609.10246. Dựng đồ thị nguồn tiền 1–3 bước cho 5,8 triệu ví tạo; 1% nhóm tạo 58,6% số token. **Chỉ đo đạc mô tả, không dự đoán.** Khoảng trống mà nhóm có thể lấp.
- Kamat, *Coordinated Sniper Cohorts on Pump.fun*, arXiv:2607.02795. Vòng ví mua sớm; số liệu đã bị tác giả rút lại (10/2026).
- Gyöngyi, Garcia-Molina, Pedersen, *Combating Web Spam with TrustRank*, VLDB 2004.
- SolRugDetector, arXiv:2603.24625; Catching the Rug, arXiv:2608.20271. Phát hiện rug trên Solana bằng học máy.
- Helius: gói free 1 triệu credit/tháng, 10 request/giây. Endpoint `funded-by` cần gói trả phí.

## Script

Nằm cùng thư mục với báo cáo này: `build_sample.py` (lấy mẫu từ chain), `crawl_funding.py` (nguồn tiền 2 bước), `check_outcome.py` (đọc quỹ), `analyze.py`, `factory_probe.py`, `collect_new_tokens.py` (websocket, dùng để so độ phủ).
