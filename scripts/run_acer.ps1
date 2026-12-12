# Chạy toàn bộ thí nghiệm Web Mining liên tục trên máy ít RAM (Acer).
# Dùng:  powershell -ExecutionPolicy Bypass -File scripts\run_acer.ps1
# Bị ngắt thì chạy lại đúng lệnh này: các bước đã xong sẽ được bỏ qua.
$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:DUCKDB_MEMORY_LIMIT = "3GB"
$env:PYTHONIOENCODING = "utf-8"
New-Item -ItemType Directory -Force data | Out-Null
git pull --rebase --autostash
python -m pip install -q -r requirements.txt
python -u -m src.run_all @args *>&1 | Tee-Object -FilePath data\run_all.log -Append
