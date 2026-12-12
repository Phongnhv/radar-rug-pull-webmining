# Chạy toàn bộ thí nghiệm Web Mining liên tục trên máy ít RAM (Acer).
# Dùng:  powershell -ExecutionPolicy Bypass -File scripts\run_acer.ps1
# Bị ngắt thì chạy lại đúng lệnh này: các bước đã xong sẽ được bỏ qua.
$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)
# Giữ giá trị đã đặt sẵn nếu có; mặc định 4GB RAM, 4 luồng cho DuckDB
if (-not $env:DUCKDB_MEMORY_LIMIT) { $env:DUCKDB_MEMORY_LIMIT = "4GB" }
if (-not $env:DUCKDB_THREADS) { $env:DUCKDB_THREADS = "4" }
$env:PYTHONIOENCODING = "utf-8"
# PowerShell 5.1 đọc stdout của python theo bảng mã OEM nên chữ có dấu bị hỏng trong log; đọc theo UTF-8
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
New-Item -ItemType Directory -Force data | Out-Null
git pull --rebase --autostash
python -m pip install -q -r requirements.txt
# Ghi log UTF-8 (Tee-Object của PowerShell 5.1 ghi UTF-16, làm lẫn mã hóa trong log)
python -u -m src.run_all @args 2>&1 | ForEach-Object {
    $line = "$_"
    Write-Output $line
    Add-Content -Path data\run_all.log -Value $line -Encoding UTF8
}
