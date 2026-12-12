@echo off
setlocal
cd /d "%~dp0"

set "EXE=target\release\music-m.exe"
set "MODEL=models\Music-M.rs"
set "PORT=7383"

if not exist "%EXE%" (
  echo  [!] %EXE% not found. Run install.bat first.
  pause
  exit /b 1
)
if not exist "%MODEL%\q8" (
  echo  [!] Weights not found in %MODEL%. Run install.bat first.
  pause
  exit /b 1
)

echo.
echo  Music-M.rs live accompaniment
echo  Opening http://127.0.0.1:%PORT%/ when the model is loaded...
echo  Close this window to stop the engine.
echo.

rem Wait for the port, then open the page once the engine answers.
start "" /b cmd /c "for /l %%i in (1,1,60) do (timeout /t 1 >nul & curl -s -o nul http://127.0.0.1:%PORT%/health && (start "" http://127.0.0.1:%PORT%/ & exit))"

"%EXE%" serve --model "%MODEL%" --quant q8 --port %PORT%
pause
