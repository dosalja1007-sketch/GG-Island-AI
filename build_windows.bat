@echo off
setlocal
cd /d "%~dp0"

where py >nul 2>nul
if not errorlevel 1 (
    set "PYTHON=py -3"
) else (
    where python >nul 2>nul
    if errorlevel 1 (
        echo Python 3.10 or newer was not found.
        echo Install Python from https://www.python.org/downloads/ and enable Add Python to PATH.
        pause
        exit /b 1
    )
    set "PYTHON=python"
)

echo [1/3] Installing required packages...
%PYTHON% -m pip install --upgrade pip
if errorlevel 1 goto error
%PYTHON% -m pip install -r requirements.txt
if errorlevel 1 goto error

echo [2/3] Building Windows executable...
%PYTHON% -m PyInstaller --noconfirm --clean --onefile --windowed --name GGIslandAI --add-data "config.json;." --collect-all cv2 --collect-all mss --collect-all pyautogui --collect-all pynput main.py
if errorlevel 1 goto error

echo [3/3] Build complete.
echo Executable: dist\GGIslandAI.exe
pause
exit /b 0

:error
echo.
echo Build failed. Check the error messages above.
pause
exit /b 1
