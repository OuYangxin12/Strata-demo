<#
.SYNOPSIS
    One-click Windows 11 environment setup for Strata-Edu on Ryzen 9 9950X + RTX 4090D (sm_89).
.DESCRIPTION
    Creates a Python virtual environment, installs PyTorch with CUDA 12.4/12.8 support,
    installs `triton-windows` for native Triton GPU kernels on Windows 11, and runs the test suite.
#>
param(
    [string]$Python = "python",
    [string]$CudaTag = "cu124",
    [switch]$SkipTests
)

$ErrorActionPreference = "Stop"

Write-Host "=== Strata-Edu Windows 11 (9950X + RTX 4090D) Setup ===" -ForegroundColor Cyan

if (-not (Test-Path ".venv")) {
    Write-Host "[1/4] Creating virtual environment .venv ..."
    & $Python -m venv .venv
}

$VenvPy = ".\.venv\Scripts\python.exe"
$VenvPip = ".\.venv\Scripts\pip.exe"

Write-Host "[2/4] Upgrading pip and installing PyTorch ($CudaTag) ..."
& $VenvPy -m pip install --upgrade pip
& $VenvPip install torch --index-url "https://download.pytorch.org/whl/$CudaTag"

Write-Host "[3/4] Installing triton-windows, pytest, numpy, and strata-edu (editable) ..."
& $VenvPip install triton-windows pytest numpy
& $VenvPip install -e .

Write-Host "[4/4] Checking CUDA & Triton availability ..."
& $VenvPy -c "import torch, triton; print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available(), 'GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A', 'Triton:', triton.__version__)"

if (-not $SkipTests) {
    Write-Host "`nRunning pytest + RTX 4090D Triton parity verification ..." -ForegroundColor Green
    & $VenvPy -m pytest
    & $VenvPy examples\bench_win11_4090d.py
}

Write-Host "`nSetup complete! Run the walkthrough via: .\.venv\Scripts\python.exe examples\demo_walkthrough.py" -ForegroundColor Cyan
