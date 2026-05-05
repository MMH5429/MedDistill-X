@echo off
REM One-click launch for the live demo. Activates venv if present, installs fastapi/uvicorn if missing.
cd /d %~dp0

if exist .venv\Scripts\activate.bat (
  call .venv\Scripts\activate.bat
) else if exist venv\Scripts\activate.bat (
  call venv\Scripts\activate.bat
)

python -c "import fastapi, uvicorn" 2>nul
if errorlevel 1 (
  echo [setup] installing fastapi + uvicorn + python-multipart...
  python -m pip install --quiet fastapi "uvicorn[standard]" python-multipart
)

python serve.py
