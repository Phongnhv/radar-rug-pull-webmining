# Radar rug pull — Web Mining

Phát hiện sớm rug pull trên Pump.fun bằng link analysis (TrustRank/BadRank trên đồ thị ví–token). Kế hoạch: [PLAN.md](PLAN.md).

Dữ liệu: [Slinky21/Pumpfun_v2_dataset](https://huggingface.co/datasets/Slinky21/Pumpfun_v2_dataset) (CC-BY-4.0). *Data provided by [Slink21]. Pumpfun Solana Dataset (2026).*

## Tài liệu (đọc theo thứ tự)

| File | Nội dung |
|---|---|
| [docs/HUONG_DAN.md](docs/HUONG_DAN.md) | Cài đặt, chạy, quy ước, thêm thí nghiệm mới, lỗi đã gặp |
| [docs/KET_QUA.md](docs/KET_QUA.md) | Tổng hợp mọi kết quả và kết luận |
| [docs/ROADMAP.md](docs/ROADMAP.md) | Việc còn lại, quyết định đang chờ, hướng mở rộng, phân công |
| [docs/RUN_PLAN.md](docs/RUN_PLAN.md) | Nhật ký các đợt chạy (máy, bước, thời gian) |
| [docs/KET_QUA_DOT8_10.md](docs/KET_QUA_DOT8_10.md) | Chi tiết ablation, C1–C3, F4 |

Phần dưới đây là pipeline gốc ban đầu. Để dựng lại kết quả hiện hành (tag `pilot_v3`), xem `docs/HUONG_DAN.md` mục 3.

## Cài đặt

```powershell
pip install -r requirements.txt
```

## Chạy pipeline

Mỗi bước đọc kết quả của bước trước trong `data/processed/`.

```powershell
# 1. Lấy dữ liệu từ HF (chỉ các cột cần, 24h đầu của mỗi token). Chạy lại thì bỏ qua file đã xong.
python -m src.data.build_tables --start 2026-08-10 --end 2026-10-07

# 2. Nhãn và thời điểm kết cục
python -m src.data.labels --start 2026-08-10 --end 2026-10-07

# 3. Đặc trưng baseline ở 4 mốc 0s, 30s, 60s, 300s
python -m src.features.baseline_features

# 4. Baseline GBT (split mặc định trong src/config.py)
python -m src.models.gbt
```

Chia việc tải dữ liệu: mỗi người chạy bước 1 với một khoảng ngày khác nhau, rồi gom thư mục `data/processed/trades/` lại.

## Cấu trúc

| Thư mục | Nội dung |
|---|---|
| `src/data/` | Đọc HF, lọc, nhãn |
| `src/features/` | Đặc trưng baseline theo mốc chấm |
| `src/graph/` | Đồ thị, lan điểm PPR/BadRank |
| `src/models/` | GBT, adapter GADBench, embedding tên token |
| `src/eval.py` | PR-AUC, MCC, nhóm cold-start (dùng chung cho mọi mô hình) |
| `feasibility/` | Script và báo cáo kiểm tra khả thi 10/12 |
| `experiments/` | Kết quả từng lần chạy (JSON) |
