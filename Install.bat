@echo off

if not exist "%~dp0\venv\Scripts" (
    echo Creating venv...
    python -m venv venv
)
echo checked the venv folder. now installing requirements..

call "%~dp0\venv\scripts\activate"

python -m pip install -U pip
rem The Whisper fork's setup.py imports pkg_resources, removed in setuptools 81
echo setuptools^<81> "%~dp0\venv\build-constraints.txt"
set "PIP_BUILD_CONSTRAINT=%~dp0\venv\build-constraints.txt"
pip install -r requirements.txt

if errorlevel 1 (
    echo.
    echo Requirements installation failed. please remove venv folder and run install.bat again.
) else (
    echo.
    echo Requirements installed successfully.
)
pause