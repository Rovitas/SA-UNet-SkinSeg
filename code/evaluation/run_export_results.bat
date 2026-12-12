@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo [INFO] Exporting all experiment results excluding model weights...
python -X utf8 export_results_without_models.py
if errorlevel 1 (
    echo [ERROR] Export failed!
    pause
    exit /b 1
)
echo [SUCCESS] Export complete!
pause
