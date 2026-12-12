# Chạy các bước run_all trên Lenovo bằng venv ở ổ D, KHÔNG dùng hết công suất máy.
# Dùng:  powershell -ExecutionPolicy Bypass -File scripts\run_lenovo.ps1 --only labels features ...
# Giới hạn: DuckDB 20/32 luồng và 10 GB RAM; sklearn/torch 16 luồng; tiến trình ưu tiên BelowNormal.
$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "D:\envs\webmining\Scripts\python.exe"
$env:DUCKDB_MEMORY_LIMIT = "10GB"
$env:DUCKDB_THREADS = "20"
$env:OMP_NUM_THREADS = "16"; $env:MKL_NUM_THREADS = "16"; $env:OPENBLAS_NUM_THREADS = "16"
$env:TMP = "D:\tmp-wm"; $env:TEMP = "D:\tmp-wm"
$env:PYTHONIOENCODING = "utf-8"
New-Item -ItemType Directory -Force data, $env:TMP | Out-Null
(Get-Process -Id $PID).PriorityClass = "BelowNormal"   # tiến trình con kế thừa mức ưu tiên
git pull --rebase --autostash
& $py -u -m src.run_all @args 2>&1 | ForEach-Object {
    $line = "$_"
    Write-Output $line
    Add-Content -Path data\run_lenovo.log -Value $line -Encoding UTF8
}
