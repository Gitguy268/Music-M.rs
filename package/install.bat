@echo off
chcp 65001 >nul
:: 一键安装：在桌面创建「Music-M Live」启动快捷方式和「Music-M GitHub」主页快捷方式
setlocal
set "HERE=%~dp0"
set "REPO=https://github.com/superalp1985/Music-M.rs"

powershell -NoProfile -ExecutionPolicy Bypass -File "%HERE%mkshortcut.ps1" -Here "%HERE%"

echo.
echo 桌面快捷方式已创建：
echo   Music-M Live    - 一键启动实时伴奏（服务 + 原生客户端）
echo   Music-M GitHub  - 打开项目主页
echo.
echo 项目主页：%REPO%
echo.
pause
endlocal
