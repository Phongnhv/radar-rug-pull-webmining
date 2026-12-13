# Kế hoạch chạy 13/12 → 17/12

Phạm vi người dùng chốt ngày 13/12: **F1, F2a, F2b**, rồi **toàn bộ nhóm E (E1–E9)**, sau đó **cải tiến nhóm A**. F4 chưa chạy. B, C, Z để sau.

## Hai máy

| Máy | Phần cứng | Giao việc |
|---|---|---|
| Acer (ChatAcer) | GTX 1650 4 GB, RAM thấp, DuckDB 4 GB / 4 luồng | Việc CPU tuần tự: nhóm E, F1, F2a, nhóm A |
| Lenovo (phiên này) | i9-13900HX 32 luồng, RAM 16 GB, RTX 4060 8 GB | Việc GPU: F2b. Sau đó chia lưới A3 với Acer |

**Cài đặt trên Lenovo không đụng ổ C:**
- venv ở `D:\envs\webmining` (Python 3.12 có sẵn chỉ dùng để tạo venv).
- `PIP_CACHE_DIR=D:\pip-cache`, `TMP`/`TEMP` của job trỏ về `D:\tmp-wm`.
- torch cu126, duckdb 2.0.1 (giống Acer), sklearn, pandas, pyarrow.
- **Không chạy hết công suất** (người dùng yêu cầu giữ máy mới): `scripts/run_lenovo.ps1` đặt DuckDB 20/32 luồng, RAM 10 GB, `OMP_NUM_THREADS=16`; GPU dùng bình thường nhưng người dùng để chế độ Balanced trong Lenovo Vantage. Máy đang rảnh nên Lenovo nhận F2b và một nửa lưới A3.
- Lệnh trades đã lọc của pilot đã có ở ổ E (78 file), nhưng `features_*` là bản cũ (còn `cr_prev_all`). Lenovo dựng lại `labels features audit graph_k1 gbt_base gbt_k1 token_graph` (kiêm kiểm tra tái lập): `git diff experiments/audit_pilot_v2.md experiments/gbt_*_pilot_v2.json` phải không đổi số.

## Các đợt chạy

Mỗi đợt là **một lệnh `run_all` với danh sách bước**, chạy nền. Claude chỉ thức dậy khi cả đợt xong hoặc lỗi, không thức giữa các bước.

| Đợt | Máy | Bước | Ước tính | Hẹn giờ dự phòng |
|---|---|---|---|---|
| 0 | Acer | F3 (đang chạy) | ~20 phút | đã đặt |
| 1 | Acer | `explore` (E1–E9) | ~1 giờ | 90 phút |
| 2 | Acer | `f1_labelprop`, `f2a_cs`, `f2b_xgb`, `evaluate_fair` | ~45 phút | 70 phút |
| 2' | Lenovo | `setup_lenovo.ps1` (~15 phút); dựng lại dữ liệu (~30 phút); `f2b_sage`, `f2b_bwgnn`, `evaluate_f2b_gnn` (~40 phút); push chỉ file của mình (`--push-paths`) | ~1,5 giờ | 2 giờ |
| — | Lenovo (Claude) | Đọc kết quả E và F, viết code nhóm A | 3–5 giờ viết code | — |
| 3 | Acer | `--tag pilot_v3`: `features_v3` (mốc 0 gồm cả giây tạo + A4 bundle), `graph_k1_v3` (A1 sniper), `group_feats` (A5), GBT các biến thể, XGB-Graph, C&S, `evaluate_v3` | ~45 phút | 70 phút |
| 4 | Acer + Lenovo | `--tag pilot_v3`. A3 (`src/tune_a3.py`): 15 cấu hình theo từng trục quanh v3 (cửa sổ 1/2/3/5 ngày, hub 200/500/không giới hạn, suy giảm nửa đời 0,5/1/2/4 ngày, k=2 với α 0,2/0,5/0,8), GBT seed 0 với tham số cố định, chấm trên val. Acer `a3_p0` (8 cấu hình), Lenovo `features_v3` rồi `a3_p1` (7 cấu hình); mỗi máy push CSV của mình | ~3 phút/cấu hình trên Acer → ~30 phút mỗi máy | 50 phút |
| 5 | Acer | Kéo CSV Lenovo; `a3_final` (thêm cấu hình ghép, chọn theo từng mốc trên val), `gbt_k1_a3` 3 seed, `evaluate_a3`, `summary`, `push` | ~40 phút | 60 phút |
| 6 | Acer | B1 cạnh dòng tiền (`b1_transfers`, `graph_k1_b1`, `gbt_k1_b1`, `evaluate_b1`). Kết quả 13/12: bảng transfer chỉ có chuyển token pump, không có SOL; không giúp | 21 phút | — |
| 7 | Acer | B2 lịch sử ví (`graph_k1_b2`, `gbt_k1_b2`, bản xáo trộn, `evaluate_b2`). Kết quả 13/12: không hơn v3 | 35 phút | — |
| 8 | Acer | Ablation (mục 4 ROADMAP): `abl_nogood`, `abl_nobad`, `abl_noroles`, `abl_nobundle`, giữ hub, bỏ cạnh ví tạo, k=2, k=3, `evaluate_abl`. Xong 13/12, xem docs/KET_QUA_DOT8_10.md | ~1,5 giờ | — |
| 9 | Acer | C1 độ giống tên: `name_sim`, `gbt_k1_v3_name`, `gbt_base_name`, `evaluate_c1`. Xong 13/12: không giúp | ~35 phút | — |
| 10 | Acer | C2 GRU chuỗi lệnh (`gru_seq`), C3 stacking (`stack`, `stack_all`), `evaluate_c23`. Xong 13/12: GRU kém xa, stacking chỉ +0,001 | ~1 giờ | — |
| 11 | **Lenovo** (xong 13/12, 48 phút, commit 386d76c; xem docs/KET_QUA_DOT8_10.md) | `graph_k1_v3`, `gbt_k1_v3` (dựng lại dự đoán v3 để so sánh, vì thư mục preds không nằm trong git; json không commit), rồi F4 dò tham số GNN có nhãn láng giềng ở mốc 60 s rồi chạy đủ seed (`f4_sage`, `f4_bwgnn`), `evaluate_f4`; push chỉ file của mình (`--push-paths`). Lưới chỉ còn hidden=64 (4 cấu hình): hidden=128 tràn VRAM GTX 1650 của Acer, chậm ~17 lần, và trên val không hơn. Acer đã dừng F4 ngày 13/12 | ~1–1,5 giờ | 2 giờ |

Đợt 8–10 chạy trên Acer, xong 13/12 (commit 7a6a736). Đợt 11 (F4) chuyển sang Lenovo theo quyết định của người dùng ngày 13/12. Chưa làm: mở rộng tập test (câu hỏi mở 19/12) và chạy lại toàn bộ để kiểm tra tái lập (22/12, sau khi đóng băng code).

Đợt 1, 2 và 2' chạy song song. Đợt 3 chờ kết quả E2 (bundle), E3 (sniper), E4 (nhóm lặp lại), vì các con số đó quyết định giữ hay bỏ A4, A1, A5. Kết quả (13/12): E2, E3, E4 đều có tín hiệu rõ, nên giữ cả ba. A2 (suy giảm theo thời gian) để sau vì E6 không thấy trôi. Mốc 0 giây của pilot_v2 chỉ dùng ví tạo trong khi đồ thị token–token của baseline dùng mọi lệnh trong giây tạo: pilot_v3 thống nhất cho mọi mô hình.

Kết quả đợt 3 (13/12): sửa mốc 0 nâng mọi mô hình ở 0 s (GBT 0,227 → 0,259). Lan điểm v3 hơn GBT ở mọi mốc (KTC > 0) nhưng từ 30 s trở đi bằng đúng pilot_v2, tức A1 và A4 không thêm gì vào lan điểm; A5 không giúp (300 s còn hại nhẹ), nên bỏ A5 khỏi các đợt sau. So với XGB-Graph có nhãn láng giềng, lan điểm chỉ hơn rõ ở 60 và 300 s. Từ đợt 4, `--only` chạy đúng thứ tự gõ.

## Cách chạy để không phí token

1. **Khởi chạy:** job chạy bằng Bash `run_in_background`. Khi tiến trình thoát, harness tự gọi Claude dậy. Không gọi tool kiểm tra định kỳ, không `sleep`.
2. **Hẹn giờ dự phòng:** một lần duy nhất, bằng 1,5 lần thời gian ước tính (tối thiểu 20 phút), phòng khi job treo mà không thoát. Thức dậy mà job vẫn chạy và log còn tăng thì hẹn thêm một lần, mỗi lần đọc tối đa 20 dòng cuối log.
3. **Log:** mỗi bước in một dòng `[STEP] tên  bắt đầu/xong  thời gian  RAM`. Đọc log chỉ bằng `tail -n 20`, không đọc cả file.
4. **Khi job xong**, máy chạy tự làm theo thứ tự:
   1. Tự kiểm tra (mục dưới). Lỗi code nhỏ (sai tên cột, lỗi API DuckDB 2.x, hết RAM) thì tự sửa, commit, chạy lại bước đó. Tối đa 2 lần, quá thì dừng và báo.
   2. Commit kết quả (`experiments/*.md|json`, không đẩy `preds/`), push.
   3. Nhắn phiên Lenovo **một tin**: tên đợt, commit, 3–5 dòng số liệu chính, các điểm bất thường. Rồi tự khởi chạy đợt kế tiếp đã có trong bảng, nếu code của đợt đó đã có trên GitHub.

## Tự kiểm tra sau mỗi đợt

| Kiểm tra | Điều kiện đạt |
|---|---|
| Số token mỗi tập | Giống audit pilot_v2 (514.079 tổng; test 24–27/8) |
| PR-AUC | Nằm trong [tỉ lệ dương, 1]; baseline GBT không đổi so với `eval_pilot_v2` (±0,001) |
| F3 | `k1_shuf − baseline` có KTC chứa 0 hoặc rất nhỏ; `k1 − k1_shuf` dương |
| F1, F2a | Chỉ dùng nhãn có `outcome_ts < h` (in số hạt giống mỗi giờ để chứng minh) |
| F2b | Nhãn láng giềng làm đầu vào bị che theo thời gian giống lan điểm; token đích không bao giờ thấy nhãn của chính nó |
| Nhóm E | Mỗi câu hỏi có bảng số và một dòng kết luận; đối chiếu ROADMAP, ghi rõ giả thuyết A nào được ủng hộ hay bác bỏ |
| Tài liệu | `PLAN.md`, `ROADMAP.md`, `summary_*.md` khớp với số mới. Sai thì sửa luôn trong cùng commit |

## Code cần viết (Lenovo, theo thứ tự)

1. `src/explore.py`: E1–E9, ghi `experiments/explore_pilot_v2.md`. E1 đọc metadata HF từ xa.
2. `src/models/label_prop.py` (F1) và `src/models/correct_smooth.py` (F2a): trên đồ thị token–token đã có, chỉ dùng nhãn đã biết trước h.
3. `src/models/gnn.py --label-trick` (F2b): thêm hai kênh đầu vào là nhãn láng giềng đã biết và cờ "đã biết".
4. Bước mới trong `run_all.py`: `explore`, `f1_labelprop`, `f2a_cs`, `f2b_sage`, `f2b_bwgnn`, `evaluate_fair`.
5. `scripts/run_lenovo.ps1`: dùng venv ở D:, đặt TMP và pip cache ở D:.
6. Sau đợt 1–2: code nhóm A, rồi lưới A3.

## Mốc

- 13/12 tối: đợt 1, 2, 2' xong.
- 14/12: viết xong nhóm A, chạy đợt 3.
- 15/12 sáng: đợt 4 qua đêm 14→15. Báo cáo tiến độ nộp 15/12 dùng số F1–F3 và nhóm E.
- 16/12: trình bày tiến độ. Đợt 5 xong trước buổi trình bày nếu kịp.
