@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Python environment .venv not found. See README.md.
    pause
    exit /b 1
)
rem Проверяем наличие и точные размеры ВСЕХ файлов моделей (Zipformer и GigaAM-v4).
".venv\Scripts\python.exe" download_model.py --check >nul 2>nul
if errorlevel 1 goto download
goto run

:download
echo Models not found or incomplete. Downloading...
".venv\Scripts\python.exe" download_model.py
if errorlevel 1 (
    pause
    exit /b 1
)

:run
".venv\Scripts\python.exe" main.py %*
if errorlevel 1 pause
