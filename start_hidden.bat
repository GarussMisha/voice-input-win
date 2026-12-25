@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Python environment .venv not found. See README.md.
    pause
    exit /b 1
)
if not exist ".venv\Scripts\pythonw.exe" (
    echo [ERROR] Pythonw not found in .venv. See README.md.
    pause
    exit /b 1
)
rem Проверяем наличие и точные размеры ВСЕХ файлов моделей, а не только двух.
".venv\Scripts\python.exe" download_model.py --check >nul 2>nul
if errorlevel 1 (
    echo Models not found or incomplete. Run start.bat once to download them.
    pause
    exit /b 1
)
start "" ".venv\Scripts\pythonw.exe" main.py %*
