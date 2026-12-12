@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

echo.
echo  Music-M.rs - one-click install
echo  ==============================
echo.

where cargo >nul 2>nul
if errorlevel 1 (
  echo  [!] Rust toolchain not found.
  echo      Install it from https://rustup.rs and run this again.
  echo      ^(cargo is required to build the engine from source^)
  echo.
  pause
  exit /b 1
)

echo  [1/3] Building the release binary - this takes a few minutes...
cargo build --release -p music-m
if errorlevel 1 (
  echo  [!] Build failed. Scroll up for the compiler message.
  pause
  exit /b 1
)

echo.
echo  [2/3] Downloading weights, about 3.3 GB. Ctrl+C is safe; rerun to resume.
set "MIRROR=https://hf-mirror.com/Lucasgitguy-co/Music-M.rs/resolve/main"
set "ROOT=models\Music-M.rs"
if not exist "%ROOT%\q8" mkdir "%ROOT%\q8"
if not exist "%ROOT%\spectrostream" mkdir "%ROOT%\spectrostream"
if not exist "%ROOT%\musiccoca" mkdir "%ROOT%\musiccoca"

for %%F in (config.json model.safetensors.index.json model-00001-of-00006.safetensors ^
model-00002-of-00006.safetensors model-00003-of-00006.safetensors model-00004-of-00006.safetensors ^
model-00005-of-00006.safetensors model-00006-of-00006.safetensors) do (
  call :get "q8/%%F" "%ROOT%\q8\%%F"
)
call :get "spectrostream/codec.safetensors" "%ROOT%\spectrostream\codec.safetensors"
for %%F in (audio_preprocessor.tflite mapper.tflite music_encoder.tflite ^
pretrained_vector_quantizer.tflite spm.model text_encoder.tflite) do (
  call :get "musiccoca/%%F" "%ROOT%\musiccoca\%%F"
)

echo.
echo  [3/3] Copying the interface next to the binary...
xcopy /E /I /Y "web\live" "target\release\ui" >nul

echo.
echo  Done. Start it with start.bat
echo  The page opens at http://127.0.0.1:7383/
echo.
pause
exit /b 0

:get
if exist "%~2" (
  echo    skip  %~1
  exit /b 0
)
echo    get   %~1
curl -L --fail --retry 3 -C - -o "%~2" "%MIRROR%/%~1"
if errorlevel 1 echo    [!] failed: %~1
exit /b 0
