@echo off
:: 启动 Music-M 实时伴奏服务（q8 权重，单声道解码）
setlocal
if "%MODEL_DIR%"=="" set MODEL_DIR=%~dp0models\Music-M.rs
set MUSIC_M_DECODE_HALF=0
set MUSIC_M_TRACE=1
start "music-m serve" "%~dp0music-m.exe" serve --model "%MODEL_DIR%" --quant q8 --port 7383
endlocal
