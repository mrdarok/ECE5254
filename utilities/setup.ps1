$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    throw "Python was not found on PATH. Install Python 3.11 or newer and rerun this script."
}

$pythonVersion = python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
Write-Host "Using Python $pythonVersion"

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    python -m venv .venv
}

$env:Path = "$ProjectRoot\.venv\Scripts;$env:Path"
& ".venv\Scripts\python.exe" -m pip install --upgrade pip
& ".venv\Scripts\python.exe" -m pip install "cmake>=3.29"
if ($LASTEXITCODE -ne 0) {
    throw "Failed to install CMake, which is required to build YOLOX dependencies."
}
& ".venv\Scripts\python.exe" -m pip install --index-url https://download.pytorch.org/whl/cu126 --force-reinstall torch torchvision
if ($LASTEXITCODE -ne 0) {
    throw "Failed to install the CUDA-enabled PyTorch packages."
}
& ".venv\Scripts\python.exe" -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) {
    throw "Failed to install the YOLOX environment. Review the pip output above."
}
& ".venv\Scripts\python.exe" -m pip install --no-deps "git+https://github.com/Megvii-BaseDetection/YOLOX.git"
if ($LASTEXITCODE -ne 0) {
    throw "Failed to install YOLOX. Review the pip output above."
}

Write-Host ""
Write-Host "Environment ready. Activate it with:"
Write-Host "  .\.venv\Scripts\Activate.ps1"
Write-Host ""
Write-Host "Next, prepare the DUST labels:"
Write-Host "  python prepare_dataset.py --dust-root ..\DUST --output prepared\dust_single"
