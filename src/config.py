"""Cấu hình chung: đường dẫn, nguồn dữ liệu, mốc chấm, định nghĩa nhãn, cách chia dữ liệu."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
PROC = DATA / "processed"
TRADES_DIR = PROC / "trades"
EXPERIMENTS = ROOT / "experiments"

HF_REPO = "Slinky21/Pumpfun_v2_dataset"  # CC-BY-4.0
HF_BASE = f"https://huggingface.co/datasets/{HF_REPO}/resolve/main/"

# Mốc chấm điểm (giây sau khi tạo token)
CHECKPOINTS = [0, 30, 60, 300]

# Nhãn (theo đề xuất): sống sót = lên sàn trong 24h, hoặc
# không bị rút cạn trong giờ đầu VÀ từ giờ 1 đến giờ 24 có >= 5 lệnh từ >= 3 ví khác ví tạo.
LABEL_HORIZON_S = 86_400
DRAIN_WINDOW_S = 3_600
DRAIN_SOL = 0.01          # quỹ còn dưới 0,01 SOL sau một lệnh bán = bị rút cạn
LATE_MIN_TRADES = 5
LATE_MIN_WALLETS = 3
SELF_GRAD_S = 5           # lên sàn trong 5 giây đầu -> bỏ khỏi tập dữ liệu

# Tập pilot (mặc định khi chạy run_all): 5 ngày lịch sử + train 7 ngày + val 2 ngày + test 4 ngày
PILOT = {
    "data_start": "2026-08-10",
    "splits": {
        "train": ("2026-08-15", "2026-08-22"),
        "val": ("2026-08-22", "2026-08-24"),
        "test": ("2026-08-24", "2026-08-28"),
    },
}

# Lịch sử ví tạo / tên token chỉ nhìn lại cố định 5 ngày, để train (đầu kỳ) và test có cùng định nghĩa.
# Cold-start = ví tạo không tạo token nào trong 5 ngày trước đó.
LOOKBACK_S = 5 * 86_400

# Chia theo thời gian tạo token, [start, end) theo UTC (bản đầy đủ)
SPLITS = {
    "train": ("2026-08-15", "2026-09-01"),
    "val": ("2026-09-01", "2026-09-11"),
    "test": ("2026-09-11", "2026-10-07"),
}

# Giới hạn RAM cho DuckDB (máy ít RAM: đặt DUCKDB_MEMORY_LIMIT=4GB, DUCKDB_THREADS=4).
# DuckDB sẽ ghi tạm ra đĩa khi vượt giới hạn.
DUCKDB_MEMORY_LIMIT = os.environ.get("DUCKDB_MEMORY_LIMIT")


def duck(con):
    """Áp cấu hình chung cho một kết nối DuckDB."""
    con.execute("SET TimeZone='UTC'")
    if threads := os.environ.get("DUCKDB_THREADS"):
        con.execute(f"SET threads={int(threads)}")
    if DUCKDB_MEMORY_LIMIT:
        con.execute(f"SET memory_limit='{DUCKDB_MEMORY_LIMIT}'")
        (DATA / "duckdb_tmp").mkdir(parents=True, exist_ok=True)
        con.execute(f"SET temp_directory='{(DATA / 'duckdb_tmp').as_posix()}'")
        con.execute("SET preserve_insertion_order=false")
    return con


def trades_src() -> str:
    """Nguồn lệnh mua bán đã khử trùng. Các file 12 giờ của HF có đoạn chồng lên nhau,
    nên một lệnh có thể xuất hiện ở hai file. Phần chồng chủ yếu ở đầu dữ liệu: hai file
    trade_20260810T013618 và T030530 cùng bắt đầu một giờ, ~8,7% lệnh 10-19/8; còn trên 15-28/8 chỉ 0,01%."""
    path = (TRADES_DIR / "*.parquet").as_posix()
    return (f"(SELECT DISTINCT ON (mint, wallet, slot, tx_index, is_buy, sol) * "
            f"FROM read_parquet('{path}'))")
