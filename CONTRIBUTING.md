# Contributing

Thanks for helping. Issues and pull requests are welcome.

## Set up

```sh
git clone https://github.com/Gitguy268/Music-M.rs
cd Music-M.rs
cargo build --release
```

The parity tests compare against Google's reference implementation. They need
Google's download in `.cache/google-mrt3` and golden data made with
`tools/golden*.py` in `.cache/golden`; without them they skip. See
[docs/PROGRESS.md](docs/PROGRESS.md) for how the golden data was made.

## Before a pull request

- `cargo fmt --all` and `cargo clippy --workspace --all-targets` are clean.
- `cargo test --workspace` passes.
- `tools/build_web.sh` builds if you touched `music-m-core`, `music-m-gpu` or `music-m-web`.
- A change to the math keeps the parity tests passing; say which ones you ran.
- No secrets, personal data or model weights in the diff.

By contributing you agree that your work is licensed under Apache-2.0.
