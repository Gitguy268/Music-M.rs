@echo off
:: 启动原生客户端；参数是伴奏用的 WAV 文件
setlocal
if "%~1"=="" (
  start "" python "%~dp0tools\live_native.py"
) else (
  start "" python "%~dp0tools\live_native.py" --file "%~1"
)
endlocal
