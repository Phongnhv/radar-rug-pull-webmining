# Hướng dẫn cho người mới vào chạy cùng

Đọc theo thứ tự:
1. File này.
2. [KET_QUA.md](KET_QUA.md): đã biết gì.
3. [ROADMAP.md](ROADMAP.md): còn làm gì.
4. [RUN_PLAN.md](RUN_PLAN.md): nhật ký các đợt chạy.

Kế hoạch gốc và lịch sử quyết định nằm ở [PLAN.md](../PLAN.md).

## 1. Cài đặt

Python 3.12. Trên Windows nên đặt venv và thư mục tạm ở ổ có nhiều chỗ trống.

```powershell
python -m venv D:\envs\webmining
D:\envs\webmining\Scripts\pip install -r requirements.txt
# GNN và GRU cần torch có CUDA (bỏ qua nếu không chạy GNN/GRU):
D:\envs\webmining\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cu126
```

Dữ liệu được đọc từ xa trên Hugging Face qua DuckDB, không cần tải cả dataset (363 GB). Tập pilot sau khi lọc chiếm khoảng 3–4 GB trong `data/processed/`. Thư mục `data/` không nằm trong git: mỗi máy tự dựng.

## 2. Cấu trúc repo

| Đường dẫn | Nội dung |
|---|---|
| `src/config.py` | Đường dẫn, mốc chấm, định nghĩa nhãn, cách chia pilot |
| `src/data/` | `build_tables` (tải trade/create/graduate từ HF), `labels`, `transfers` (B1) |
| `src/features/` | `baseline_features` (đặc trưng nền 4 mốc), `group_feats` (A5), `name_sim` (C1) |
| `src/graph/` | `propagate` (lan điểm, phương pháp chính), `token_graph` (đồ thị token–token cho baseline) |
| `src/models/` | `gbt`, `xgb_graph`, `gnn` (GraphSAGE/BWGNN), `label_prop`, `correct_smooth`, `seq_gru`, `stack` |
| `src/evaluate.py` | Bootstrap ghép cặp theo khối 1 giờ, so sánh từng cặp mô hình |
| `src/run_all.py` | Danh sách mọi bước; đánh dấu bước đã xong; push kết quả |
| `src/tune_a3.py` | Lưới tham số lan điểm (A3) |
| `scripts/run_acer.ps1`, `scripts/run_lenovo.ps1` | Chạy `run_all` với giới hạn RAM và luồng của từng máy, ghi log UTF-8 |
| `experiments/` | Kết quả: json của từng mô hình, `eval_*.md`, `summary_*.md`. **Có trong git** |
| `experiments/preds/` | Điểm dự đoán của từng mô hình. **Không có trong git**, mỗi máy tự sinh |
| `data/run_state/` | File đánh dấu bước đã xong (`<bước>_<tag>.done`) |

## 3. Chạy

Mọi việc chạy qua `run_all`:

```powershell
python -m src.run_all --tag pilot_v3 --only <bước> <bước> ...
```

- Các bước chạy **đúng thứ tự gõ**. Bước đã có file `.done` thì bị bỏ qua: xóa file đó nếu muốn chạy lại.
- `--tag` là hậu tố của mọi file kết quả. Kết quả hiện hành dùng tag `pilot_v3`.
- Bước `push` commit `experiments/` rồi đẩy lên GitHub. Trên máy phụ, dùng `--push-paths <glob> ...` để chỉ commit file của mình, tránh ghi đè kết quả của máy khác.
- Nên chạy qua script của máy (`scripts/run_*.ps1`) để có sẵn giới hạn tài nguyên và log `data/run_*.log`. Máy ít RAM thì đặt `DUCKDB_MEMORY_LIMIT` và `DUCKDB_THREADS` thấp, ví dụ 4GB và 4 luồng.

### Dựng lại kết quả chính pilot_v3 trên máy mới

Mất khoảng 1,5–2 giờ, phần lớn là bước `data`. Lưu ý: chuỗi lệnh dưới đây ghép từ các đợt đã chạy và **chưa được chạy lại liền một mạch**. Đợt chạy lại toàn bộ ngày 22/12 sẽ xác nhận.

```powershell
python -m src.run_all --tag pilot_v3 --only data labels features_v3 graph_k1 graph_k1_v3 token_graph gbt_base gbt_k1_v3 xgb_graph f1_labelprop f2a_cs f2b_xgb evaluate_v3 summary
```

- `features_v3` ghi đè `features_*.parquet` bằng bản v3: mốc 0 gồm mọi lệnh trong giây tạo, có thêm đặc trưng bundle.
- `graph_k1` (bản không hậu tố) vẫn cần, vì `gbt_base` dùng nó để lấy đúng tập token như bản có đồ thị.
- Muốn so sánh với kết quả trong git: so json mới với `git show HEAD:experiments/<file>`. Hai máy đã lệch nhau ≤ 0,002.

## 4. Thêm một thí nghiệm mới

1. Viết code trong `src/`. Nếu là đặc trưng bổ sung cho GBT:
   - ghi `data/processed/<tên>_feats_{t}s.parquet`, khóa `mint`;
   - đăng ký trong `EXTRA` của `src/models/gbt.py`;
   - chạy bằng `--extra <tên>`.
2. Thêm bước vào `steps()` trong `src/run_all.py`. Thêm bước `evaluate_<tên>` với `--pairs mô_hình_mới:gbt_graph_k1_v3`, và nhãn hiển thị trong `write_summary`.
3. Thử trên dữ liệu giả rất nhỏ trước, rồi mới chạy dữ liệu thật.
4. Ghi một dòng vào bảng đợt trong `docs/RUN_PLAN.md` (máy, bước, ước tính thời gian). Sau khi chạy xong, ghi kết luận vào `docs/KET_QUA.md`.

**Quy tắc bắt buộc để so sánh công bằng:**
- Cùng chia dữ liệu, cùng đặc trưng nền.
- Ngưỡng và tham số chỉ chọn trên val, không bao giờ nhìn test.
- Mỗi mô hình chạy 3 seed.
- Báo cả toàn bộ token lẫn nhóm ví tạo mới.

**Chống rò rỉ thời gian:** token tạo trong giờ [h, h+1) chỉ được dùng cạnh, kết cục và bậc ví tính từ dữ liệu **trước h**. Mọi đặc trưng mới dùng nhãn hoặc kết cục phải theo quy tắc này. Nên kèm một bản xáo trộn kết cục để kiểm tra, giống `--shuffle-seeds` trong `propagate`.

## 5. Tự kiểm tra sau mỗi lần chạy

- `n test = 181.304` trong mọi `eval_pilot_v3_*.md`. Khác số này nghĩa là tập token bị lệch.
- Log không có `Traceback`. Bước `--drop` có in danh sách cột bị bỏ: kiểm tra đúng cột mong muốn.
- Mô hình mới chênh với v3 quá ±0,02 thì nghi lỗi trước khi tin kết quả.
- Không commit file kết quả của người khác đã bị ghi đè trong máy mình. Kiểm tra `git status` trước khi push; khôi phục bằng `git checkout -- <file>`.

## 6. Lỗi đã gặp

| Lỗi | Cách xử lý |
|---|---|
| `UnicodeEncodeError` khi in tiếng Việt trên console Windows | `$env:PYTHONIOENCODING = "utf-8"` (đã có trong `scripts/run_*.ps1`) |
| Log bị khóa khi đang theo dõi | Dùng `Get-Content -Tail 20 data\run_all.log`, không dùng `tail -f` qua công cụ khác |
| GNN chạy rất chậm trên GPU 4 GB | Mô hình tràn sang RAM dùng chung. Giữ hidden=64, hoặc chạy trên GPU ≥ 8 GB |
| DuckDB hết RAM khi dựng đồ thị | Giảm `DUCKDB_MEMORY_LIMIT`, đặt `TMP` sang ổ có chỗ trống |
| `pandas` ép cột int thành float khi `iterrows` | Ép kiểu lại (xem `conf()` trong `tune_a3.py`) |

## 7. Quy ước làm việc

- Commit message bằng tiếng Việt, ngắn gọn, nói đợt hoặc mã thí nghiệm (A1, B2, C3...).
- Chạy `git pull --rebase --autostash` trước khi push. Nhiều máy cùng đẩy kết quả vào `experiments/`.
- Không commit `data/`, token, khóa API, hay file `.env`.
- Ghi nguồn dữ liệu: *Data provided by [Slink21]. Pumpfun Solana Dataset (2026).* (CC-BY-4.0).
