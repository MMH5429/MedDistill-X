@echo off
REM End-to-end pipeline. Each step is idempotent; re-run to resume from where you stopped.
setlocal

cd /d %~dp0

echo === 00 install check ===
python scripts\00_install_check.py
if errorlevel 1 exit /b 1

echo === 01 cache teacher (DINOv2 features + linear probe) ===
python scripts\01_cache_teacher.py
if errorlevel 1 exit /b 1

echo === 02 train baseline ===
python scripts\02_train_baseline.py
if errorlevel 1 exit /b 1

echo === 03 train distilled student ===
python scripts\03_train_distill.py
if errorlevel 1 exit /b 1

echo === 04 verify teacher probe ===
python scripts\04_train_teacher_probe.py
if errorlevel 1 exit /b 1

echo === 05 evaluate all ===
python scripts\05_eval_all.py
if errorlevel 1 exit /b 1

echo === 06 grad-cam gallery ===
python scripts\06_gradcam_gallery.py
if errorlevel 1 exit /b 1

echo === 07 build PDF report ===
python scripts\07_make_report.py
if errorlevel 1 exit /b 1

echo.
echo ============================================================
echo Done. Open results\report.pdf
echo ============================================================
endlocal
