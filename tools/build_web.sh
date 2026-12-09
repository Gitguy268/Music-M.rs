#!/usr/bin/env bash
# Builds web/pkg (the wasm engine) from crates/music-m-web.
set -euo pipefail
cd "$(dirname "$0")/.."
cargo build --release --target wasm32-unknown-unknown -p music-m-web
target="${CARGO_TARGET_DIR:-target}"
wasm-bindgen --target web --out-dir web/pkg "$target/wasm32-unknown-unknown/release/music_m_web.wasm"
if command -v wasm-opt >/dev/null; then
  wasm-opt -O3 --enable-simd --enable-bulk-memory --enable-nontrapping-float-to-int --enable-sign-ext \
    --enable-mutable-globals --enable-reference-types --enable-multivalue \
    web/pkg/music_m_web_bg.wasm -o web/pkg/music_m_web_bg.wasm
fi
rm -f web/pkg/._* web/pkg/.gitignore
ls -la web/pkg
