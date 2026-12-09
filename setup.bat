@echo off
setlocal

rem ==================================================
rem Program: Room Planner Setup Launcher
rem Author: Jinju Kim
rem Date: 2026. 12. 09
rem Version: 1.0
rem Description: Automate environment and model setup.
rem ==================================================

title Room Planner - Environment Setup

rem Step 1. Move to the project root directory.
cd /d "%~dp0"

echo.
echo ==================================================
echo          ROOM PLANNER - ENVIRONMENT SETUP
echo ==================================================
echo.

rem Step 2. Locate the Conda executable.
set "CONDA_PATH="

if defined CONDA_EXE (
    if exist "%CONDA_EXE%" set "CONDA_PATH=%CONDA_EXE%"
)

if not defined CONDA_PATH (
    for /f "delims=" %%I in ('where conda.exe 2^>nul') do (
        if not defined CONDA_PATH set "CONDA_PATH=%%I"
    )
)

if not defined CONDA_PATH (
    if exist "%USERPROFILE%\miniconda3\Scripts\conda.exe" (
        set "CONDA_PATH=%USERPROFILE%\miniconda3\Scripts\conda.exe"
    )
)

if not defined CONDA_PATH (
    if exist "%USERPROFILE%\anaconda3\Scripts\conda.exe" (
        set "CONDA_PATH=%USERPROFILE%\anaconda3\Scripts\conda.exe"
    )
)

if not defined CONDA_PATH (
    if exist "%USERPROFILE%\miniforge3\Scripts\conda.exe" (
        set "CONDA_PATH=%USERPROFILE%\miniforge3\Scripts\conda.exe"
    )
)

rem Step 3. Handle missing Conda installation.
if not defined CONDA_PATH (
    echo [ERROR] Conda was not found.
    echo Please install Miniconda or Anaconda first.
    echo.
    pause
    exit /b 1
)

echo [OK] Conda found.
echo %CONDA_PATH%
echo.

rem Step 4. Check the setup script.
if not exist "scripts\setup_app.py" (
    echo [ERROR] scripts\setup_app.py was not found.
    pause
    exit /b 1
)

rem Step 5. Run the automated Python setup.
set "CONDA_EXE=%CONDA_PATH%"

"%CONDA_PATH%" run --no-capture-output -n base python scripts\setup_app.py

rem Step 6. Check the setup result.
if errorlevel 1 (
    echo.
    echo ==================================================
    echo                 SETUP FAILED
    echo ==================================================
    echo Please review the error messages above.
    pause
    exit /b 1
)

echo.
echo ==================================================
echo                 SETUP COMPLETE
echo ==================================================
echo.
echo The Room Planner environment is ready.
echo Python dependencies and model assets are prepared.
echo.

pause
endlocal
exit /b 0