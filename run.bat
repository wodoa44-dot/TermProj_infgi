@echo off
setlocal

rem ==================================================
rem Program: Room Planner Application Launcher
rem Author: Jinju Kim
rem Date: 2026. 12. 09
rem Version: 1.0
rem Description: Launch the local AI application.
rem ==================================================

title Room Planner - Application

rem Step 1. Move to the project root directory.
cd /d "%~dp0"

echo.
echo ==================================================
echo              ROOM PLANNER - START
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

rem Step 3. Verify Conda availability.
if not defined CONDA_PATH (
    echo [ERROR] Conda was not found.
    echo Please install Miniconda or Anaconda.
    echo Then run setup.bat.
    pause
    exit /b 1
)

echo [OK] Conda found.

rem Step 4. Verify the application environment.
"%CONDA_PATH%" run -n roomplanner python --version >nul 2>&1

if errorlevel 1 (
    echo [ERROR] The roomplanner environment is not available.
    echo Please run setup.bat first.
    pause
    exit /b 1
)

echo [OK] Room Planner environment found.

rem Step 5. Verify the application entry point.
if not exist "dev_server.py" (
    echo [ERROR] dev_server.py was not found.
    pause
    exit /b 1
)

rem Step 6. Start the local AI server and browser.
echo.
echo Starting Room Planner...
echo Keep this window open while using the application.
echo Press Ctrl+C to stop the application.
echo.

"%CONDA_PATH%" run --no-capture-output -n roomplanner python dev_server.py

rem Step 7. Handle unexpected server termination.
if errorlevel 1 (
    echo.
    echo [ERROR] Room Planner stopped unexpectedly.
    echo Check the error messages above.
    echo Run setup.bat if the environment is incomplete.
    pause
    exit /b 1
)

echo.
echo Room Planner has been closed.

pause
endlocal
exit /b 0