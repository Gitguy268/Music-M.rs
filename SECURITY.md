# Security

## Reporting a vulnerability

Please don't open a public issue. Use GitHub's [private vulnerability reporting](https://github.com/Gitguy268/Music-M.rs/security/advisories/new) instead. You'll get an answer within a week.

## What Music-M.rs protects

- `music-m serve` listens on `127.0.0.1` only and refuses other addresses. It answers only requests whose `Host` is local (so a website can't reach it through DNS rebinding) and whose `Origin`, if any, is local too.
- The browser build runs in the tab. Prompts and tracks never leave the computer; only the weights are downloaded.
- Weight files are read as safetensors (a header and raw numbers), never as code. The MusicCoCa `.tflite` files are read by a small interpreter that runs a fixed list of math operations.

## What it doesn't protect

- Weights and tflite files from someone else can still make the program use a lot of memory or fail. Use files from the official model repo.
- Generated music can resemble existing music. Google's terms of use on the model card apply to what you make.
