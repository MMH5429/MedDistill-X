@echo off
REM Demo MVP setup — installs PyTorch with CUDA + project requirements.
REM Detects CUDA via nvidia-smi and installs the matching torch wheel.

setlocal

echo ================================================================
echo MedAlmighty Mini — environment setup
echo ================================================================

where nvidia-smi >nul 2>&1
if errorlevel 1 (
    echo [WARN] nvidia-smi not found. Installing CPU-only torch.
    echo        GPU training will not work. Install an NVIDIA driver and re-run.
    pip install --upgrade pip
    pip install torch torchvision
) else (
    echo [INFO] nvidia-smi found. Installing torch with CUDA 12.1 wheels.
    echo        If your driver is older, edit setup.bat to use cu118.
    pip install --upgrade pip
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
)

if errorlevel 1 (
    echo [ERROR] torch install failed.
    exit /b 1
)

echo.
echo [INFO] Installing remaining requirements...
pip install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] requirements install failed.
    exit /b 1
)

echo.
echo [INFO] Verifying torch + CUDA...
python -c "import torch; print('torch', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"

echo.
echo ================================================================
echo Setup complete. Next: python scripts\00_install_check.py
echo ================================================================
endlocal
