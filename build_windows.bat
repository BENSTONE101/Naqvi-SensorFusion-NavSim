@echo off
setlocal enabledelayedexpansion

echo ==============================================================
echo Multi-Sensor Fusion Autonomous Navigation Simulator - Build
echo ==============================================================

set VENV_PY=.venv\Scripts\python.exe
if not exist "%VENV_PY%" (
    echo [ERROR] Virtual environment not found at %VENV_PY%.
    exit /b 1
)

echo [1/3] Running automated test suite...
"%VENV_PY%" -m pytest -q
if errorlevel 1 (
    echo [ERROR] Tests failed. Aborting Windows EXE build.
    exit /b 1
)

echo [2/3] Building one-folder Windows distribution via PyInstaller...
"%VENV_PY%" -m PyInstaller ^
    --noconfirm ^
    --clean ^
    --windowed ^
    --onedir ^
    --name MultiSensorFusionSimulator ^
    --icon "assets\icons\simulator.ico" ^
    --add-data "config;config" ^
    --add-data "assets;assets" ^
    --add-data "documentation;documentation" ^
    --exclude-module PySide6.QtWebEngineCore ^
    --exclude-module PySide6.QtWebEngineWidgets ^
    --exclude-module PySide6.QtWebEngineQuick ^
    --exclude-module PySide6.QtPdf ^
    --exclude-module PySide6.QtPdfWidgets ^
    --exclude-module PySide6.QtQuick ^
    --exclude-module PySide6.QtQml ^
    --exclude-module PySide6.Qt3DCore ^
    --exclude-module PySide6.Qt3DRender ^
    --exclude-module PySide6.QtMultimedia ^
    --exclude-module tkinter ^
    main.py

if errorlevel 1 (
    echo [ERROR] PyInstaller build failed.
    exit /b 1
)

echo [3/3] Build complete: dist\MultiSensorFusionSimulator\MultiSensorFusionSimulator.exe
endlocal
