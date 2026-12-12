@echo off
chcp 65001 >nul
:: 一键启动：先起服务，再起原生客户端
setlocal
if "%MODEL_DIR%"=="" set MODEL_DIR=%~dp0models\Music-M.rs
set MUSIC_M_DECODE_HALF=0
set MUSIC_M_TRACE=1
start "music-m serve" "%~dp0music-m.exe" serve --model "%MODEL_DIR%" --quant q8 --port 7383
timeout /t 6 /nobreak >nul
if "%~1"=="" (
  start "" python "%~dp0tools\live_native.py"
) else (
  start "" python "%~dp0tools\live_native.py" --file "%~1"
)
endlocal
