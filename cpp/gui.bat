@echo off
REM gui.bat -- open the bf2d solver window (needs Python 3 with matplotlib).
cd /d "%~dp0"
if not exist "build\bf2d_run.exe" call run.bat --help >nul
start "" pythonw "%~dp0gui\bf2d_gui.py" || python "%~dp0gui\bf2d_gui.py"
