# Chạy toàn bộ thí nghiệm Web Mining liên tục trên máy ít RAM (Acer).
# Dùng:  powershell -ExecutionPolicy Bypass -File scripts\run_acer.ps1
# Bị ngắt thì chạy lại đúng lệnh này: các bước đã xong sẽ được bỏ qua.
$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)
# Giữ giá trị đã đặt sẵn nếu có; mặc định 4GB RAM, 4 luồng cho DuckDB
if (-not $env:DUCKDB_MEMORY_LIMIT) { $env:DUCKDB_MEMORY_LIMIT = "4GB" }
if (-not $env:DUCKDB_THREADS) { $env:DUCKDB_THREADS = "4" }
$env:PYTHONIOENCODING = "utf-8"
New-Item -ItemType Directory -Force data | Out-Null
git pull --rebase --autostash
python -m pip install -q -r requirements.txt
python -u -m src.run_all @args *>&1 | Tee-Object -FilePath data\run_all.log -Append
