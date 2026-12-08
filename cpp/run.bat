@echo off
REM ---------------------------------------------------------------------------
REM  run.bat -- build (if needed) and run bf2d, from a double-click or a prompt.
REM
REM  Usage:   run.bat                 reference case, 24x60
REM           run.bat --pci 180       any bf2d_run flag is passed straight through
REM           run.bat --help          full flag list
REM ---------------------------------------------------------------------------
setlocal
cd /d "%~dp0"

set "MSYS_BASH=C:\msys64\usr\bin\bash.exe"

if not exist "build\bf2d_run.exe" call :build || goto :fail_build

if "%~1"=="" goto :run_default
build\bf2d_run.exe %*
goto :done

:run_default
echo [run.bat] Running reference case, 24x60, output to cpp\output
build\bf2d_run.exe --nr 24 --nz 60 --max-iter 15000 --output output
goto :done

REM ---------------------------------------------------------------------------
:build
echo [run.bat] bf2d_run.exe not found -- building it first.
if not exist "%MSYS_BASH%" goto :no_msys
REM MSYS2 bash accepts a C:/... path, so just flip the backslashes.  Nothing
REM here may contain an escaped quote: cmd parses a whole if-block before it
REM runs any of it, so a stray \" breaks the script even on the branch that is
REM never taken.
set "UDIR=%CD:\=/%"
set MSYSTEM=UCRT64
"%MSYS_BASH%" -lc "cd '%UDIR%' && ./build.sh"
exit /b %ERRORLEVEL%

:no_msys
echo [run.bat] ERROR: MSYS2 not found at %MSYS_BASH%
echo [run.bat] Install it, then install the toolchain:
echo [run.bat]   winget install --id MSYS2.MSYS2 -e
echo [run.bat]   C:\msys64\usr\bin\bash.exe -lc "pacman -S --noconfirm --needed mingw-w64-ucrt-x86_64-gcc"
exit /b 1

:fail_build
echo [run.bat] Build failed.
call :maybe_pause
endlocal
exit /b 1

REM ---------------------------------------------------------------------------
:done
set "RC=%ERRORLEVEL%"
echo.
if "%RC%"=="0" echo [run.bat] Converged. See report.txt in the output directory.
if "%RC%"=="4" echo [run.bat] Ran, but did not converge in the iteration limit (exit 4).
if "%RC%"=="5" echo [run.bat] Paused. Continue with: run.bat --resume ^<output folder^>  (exit 5)
if "%RC%"=="2" echo [run.bat] Bad input (exit 2).
if "%RC%"=="1" echo [run.bat] Solver failure (exit 1).
call :maybe_pause
endlocal & exit /b %RC%

REM Pause only when double-clicked, so a console run is not left hanging.
:maybe_pause
echo %CMDCMDLINE% | find /i "/c" >nul && pause
exit /b 0
