# Tạo môi trường chạy trên Lenovo, không cài gì vào ổ C (venv, pip cache, thư mục tạm đều ở ổ D).
# Dùng:  powershell -ExecutionPolicy Bypass -File scripts\setup_lenovo.ps1
$ErrorActionPreference = "Stop"
$Env = "D:\envs\webmining"
$env:PIP_CACHE_DIR = "D:\pip-cache"
$env:TMP = "D:\tmp-wm"; $env:TEMP = "D:\tmp-wm"
New-Item -ItemType Directory -Force D:\envs, $env:PIP_CACHE_DIR, $env:TMP | Out-Null
if (-not (Test-Path "$Env\Scripts\python.exe")) { py -3.12 -m venv $Env }
$py = "$Env\Scripts\python.exe"
& $py -m pip install -q --upgrade pip
& $py -m pip install -q -r (Join-Path (Split-Path $PSScriptRoot -Parent) "requirements.txt")
& $py -m pip install -q "duckdb==2.0.1"   # cùng phiên bản với Acer để kết quả khớp
& $py -m pip install -q torch --index-url https://download.pytorch.org/whl/cu126
& $py -c "import duckdb, sklearn, torch; print('duckdb', duckdb.__version__, '| sklearn', sklearn.__version__, '| torch', torch.__version__, '| cuda', torch.cuda.is_available())"
