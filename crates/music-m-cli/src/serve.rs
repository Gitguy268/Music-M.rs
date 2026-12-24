//! `music-m serve`: live mode over a WebSocket on 127.0.0.1.
//!
//! - `GET /v1/models` lists one model (so launchers can tell it is up).
//! - `GET /v1/music/live` upgrades to a WebSocket:
//!   - text in: `{"type":"config","prompt":["..."],"role":"bass","settings":{...},"seed":42}`
//!     (any field may be left out; may be sent while playing), `{"type":"start"}`, `{"type":"stop"}`
//!   - binary in: the input track, little-endian f32, interleaved stereo at 48 kHz
//!   - binary out: 40 ms of music per message, little-endian f32, interleaved stereo at 48 kHz
//!     (1920 frames; range about -2..2, halve for the original loudness)
//!   - text out: `{"type":"ready",...}`, `{"type":"style","tokens":[...]}`,
//!     `{"type":"stats","frame":n,"ms_per_frame":x}`, `{"type":"error","message":"..."}`
//!
//! Frames are made at most `LEAD` frames ahead of the clock, so the delay from the
//! input track to the music stays near `LEAD` x 40 ms plus the encoder's 50 ms.

use crate::generate::{DecodeThread, style_tokens_with};
use anyhow::{Context, Result};
use music_m_core::config::{self, IN_RVQ, MASKED, STYLE_RVQ, Settings};
use music_m_core::encoder::{Encoder, STFT_HOP, STFT_N};
use music_m_core::musiccoca::MusicCoca;
use music_m_core::store::Store;
use music_m_gpu::{Engine, Gpu, GpuStft};
use serde_json::{Value, json};
use std::io::{Read, Write};

use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tungstenite::Message;

/// 模型领先输入多少帧（每帧 40 ms）。越小延迟越低，但留给抖动的余量也越少。
/// `MUSIC_M_LEAD` 可覆盖，默认 3 帧 = 120 ms。
fn lead() -> usize {
    std::env::var("MUSIC_M_LEAD")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|n: &usize| (1..=8).contains(n))
        .unwrap_or(3)
}

/// 是否已有会话占着模型。页面用它解释「为什么连不上」，
/// 而不是只显示一个离线状态。
static BUSY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Bumped by a client that asks to take the model over. A running session
/// notices that its own number went stale and lets go of the engine.
static EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

struct BusyGuard;
impl BusyGuard {
    fn take() -> Self {
        BUSY.store(true, std::sync::atomic::Ordering::Relaxed);
        Self
    }
}
impl Drop for BusyGuard {
    fn drop(&mut self) {
        BUSY.store(false, std::sync::atomic::Ordering::Relaxed);
    }
}

pub fn run(model: PathBuf, quant: String, host: String, port: u16) -> Result<()> {
    anyhow::ensure!(
        host == "127.0.0.1" || host == "localhost" || host == "::1",
        "serve listens on this computer only (127.0.0.1)"
    );
    let mut eng = pollster::block_on(Engine::open(&model.join(&quant), 42))?;
    // No window means Windows treats this process as background work and
    // throttles it whenever a foreground window is busy. Raise it before the
    // first frame is due, not after the first stutter.
    if crate::rt::boost_process() {
        println!("process priority: high");
    }
    // 先跑几步把管线热起来。第一步要编译着色器，实测要 2.5 秒；如果等到
    // 会话开始才做，那 2.5 秒的输入会被白白吃掉，之后的排期全部错位。
    {
        let t = std::time::Instant::now();
        for _ in 0..4 {
            pollster::block_on(eng.step(None))?;
        }
        eng.reset(42);
        println!("warmed up in {:.1} s", t.elapsed().as_secs_f64());
    }
    let id = format!("music-m-{quant}");
    let listener =
        TcpListener::bind((host.as_str(), port)).with_context(|| format!("bind {host}:{port}"))?;
    println!(
        "music-m serve: {id} ({}) on {}, http://{host}:{port}/v1/music/live",
        eng.format,
        eng.llm_adapter()
    );
    // A live session runs for minutes and needs the engine for all of it. Handling
    // connections on the accept thread meant that while a session was open, the
    // page, the health probe and every other request waited behind it -- so the
    // interface could not be loaded while the interface was playing.
    let eng = Arc::new(Mutex::new(eng));
    for stream in listener.incoming() {
        let Ok(stream) = stream else { continue };
        let eng = Arc::clone(&eng);
        let model = model.clone();
        let id = id.clone();
        std::thread::spawn(move || {
            if let Err(e) = handle(stream, eng, &model, &id, port) {
                eprintln!("connection ended: {e:#}");
            }
        });
    }
    Ok(())
}

/// Reads the request head without consuming it, so tungstenite can still do the handshake.
fn peek_head(s: &TcpStream) -> Result<String> {
    let mut buf = vec![0u8; 8192];
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let n = s.peek(&mut buf)?;
        let text = String::from_utf8_lossy(&buf[..n]).to_string();
        if text.contains("\r\n\r\n") || n == buf.len() || Instant::now() > deadline {
            return Ok(text);
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn header<'a>(head: &'a str, name: &str) -> Option<&'a str> {
    head.lines().skip(1).find_map(|l| {
        let (k, v) = l.split_once(':')?;
        k.trim().eq_ignore_ascii_case(name).then(|| v.trim())
    })
}

/// Only pages on this computer: the Host must be local (no DNS rebinding) and so must any Origin.
fn local(head: &str) -> bool {
    let is_local = |h: &str| {
        let h = h
            .trim_start_matches("http://")
            .trim_start_matches("https://");
        let name = if h.starts_with('[') {
            h.split(']').next().unwrap_or("").trim_start_matches('[')
        } else {
            h.split(':').next().unwrap_or("")
        };
        matches!(name, "127.0.0.1" | "localhost" | "::1")
    };
    header(head, "host").is_some_and(is_local)
        && header(head, "origin").is_none_or(|o| o == "null" || is_local(o))
}

fn reply(mut s: TcpStream, status: &str, body: &str) -> Result<()> {
    write!(
        s,
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )?;
    Ok(())
}

/// Static UI, taken from the first of these that exists: `$MUSIC_M_UI`, `./ui`
/// beside the working directory, `ui` next to the executable, or the repository
/// checkout this binary was built from.
fn ui_dir() -> Option<std::path::PathBuf> {
    let mut tried: Vec<std::path::PathBuf> = Vec::new();
    if let Some(dir) = std::env::var_os("MUSIC_M_UI") {
        tried.push(std::path::PathBuf::from(dir));
    }
    // The repo's web/live comes before the copy next to the exe: that copy is
    // made at install time, so editing the source and still serving the stale
    // copy is exactly how a page ends up looking like nothing ever changed.
    tried.push(std::path::PathBuf::from("web/live"));
    tried.push(std::path::PathBuf::from("ui"));
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        tried.push(dir.join("ui"));
        tried.push(dir.join("../../web/live"));
    }
    tried.into_iter().find(|p| p.join("index.html").is_file())
}

fn content_type(path: &Path) -> &'static str {
    match path.extension().and_then(|e| e.to_str()) {
        Some("html") => "text/html; charset=utf-8",
        Some("js" | "mjs") => "text/javascript; charset=utf-8",
        Some("css") => "text/css; charset=utf-8",
        Some("json") => "application/json",
        Some("svg") => "image/svg+xml",
        Some("png") => "image/png",
        Some("ico") => "image/x-icon",
        Some("wav") => "audio/wav",
        _ => "application/octet-stream",
    }
}

/// Serves the page and its assets. Returns whether the request was handled.
fn serve_ui(s: &mut TcpStream, path: &str) -> Result<bool> {
    let Some(dir) = ui_dir() else {
        return Ok(false);
    };
    let rel = match path {
        "/" | "/live" | "/live/" | "/index.html" => "index.html",
        p => match p.strip_prefix("/live/") {
            Some(rest) => rest,
            None => return Ok(false),
        },
    };
    // Refuse anything that could escape the UI directory.
    if rel
        .split('/')
        .any(|c| c.is_empty() || c == "." || c == "..")
    {
        return Ok(false);
    }
    let file = dir.join(rel);
    let Ok(body) = std::fs::read(&file) else {
        return Ok(false);
    };
    write!(
        s,
        "HTTP/1.1 200 OK\r\nContent-Type: {}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
        content_type(&file),
        body.len()
    )?;
    s.write_all(&body)?;
    Ok(true)
}

fn handle(
    stream: TcpStream,
    eng: Arc<Mutex<Engine>>,
    model: &Path,
    id: &str,
    _port: u16,
) -> Result<()> {
    let head = peek_head(&stream)?;
    let target = head.split_whitespace().nth(1).unwrap_or("/").to_string();
    let path = target.split('?').next().unwrap_or("/").to_string();
    // `?takeover=1` is sent by a player who pressed Start: it may bump the
    // running session out. A tab that merely reconnects on its own must not,
    // or two windows would keep kicking each other.
    let takeover = target
        .split('?')
        .nth(1)
        .is_some_and(|q| q.split('&').any(|kv| kv == "takeover=1"));
    if !local(&head) {
        let mut s = stream;
        let mut sink = [0u8; 8192];
        let _ = s.read(&mut sink);
        return reply(
            s,
            "403 Forbidden",
            r#"{"error":"only pages on this computer may connect"}"#,
        );
    }
    let upgrade = header(&head, "upgrade").is_some_and(|u| u.eq_ignore_ascii_case("websocket"));
    if !upgrade {
        let mut s = stream;
        if path == "/v1/record" && head.starts_with("POST") {
            let want: usize = header(&head, "content-length")
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(0);
            let mut body = vec![0u8; want];
            let mut got = 0usize;
            while got < want {
                match s.read(&mut body[got..]) {
                    Ok(0) => break,
                    Ok(n) => got += n,
                    Err(_) => break,
                }
            }
            body.truncate(got);
            let dir = std::env::var("MUSIC_M_REC").unwrap_or_else(|_| ".".to_string());
            std::fs::create_dir_all(&dir).ok();
            let stamp = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            let out = std::path::Path::new(&dir).join(format!("rec-{stamp}.wav"));
            if got == 0 {
                return reply(s, "400 Bad Request", r#"{"error":"empty body"}"#);
            }
            std::fs::write(&out, &body)?;
            println!("recording saved: {} ({} bytes)", out.display(), got);
            return reply(
                s,
                "200 OK",
                &json!({"path": out.display().to_string(), "bytes": got}).to_string(),
            );
        }
        let mut sink = [0u8; 8192];
        let _ = s.read(&mut sink);
        if serve_ui(&mut s, &path)? {
            return Ok(());
        }
        return match path.as_str() {
            "/v1/models" => reply(
                s,
                "200 OK",
                &json!({"object":"list","data":[{"id":id,"object":"model","owned_by":"music-m"}]})
                    .to_string(),
            ),
            "/health" => reply(s, "200 OK", r#"{"ok":true}"#),
            "/v1/status" => reply(
                s,
                "200 OK",
                &json!({"busy": BUSY.load(std::sync::atomic::Ordering::Relaxed)}).to_string(),
            ),
            _ => reply(s, "404 Not Found", r#"{"error":"not found"}"#),
        };
    }
    if path != "/v1/music/live" {
        return reply(stream, "404 Not Found", r#"{"error":"not found"}"#);
    }
    // Only one session can drive the model. A plain second connection is told
    // so; a takeover bumps the epoch, which makes the running session let go,
    // and then waits for the lock instead of queueing behind it forever.
    let epoch = if takeover {
        EPOCH.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1
    } else {
        EPOCH.load(std::sync::atomic::Ordering::Relaxed)
    };
    let deadline = Instant::now() + Duration::from_secs(if takeover { 5 } else { 0 });
    let mut guard = loop {
        match eng.try_lock() {
            Ok(g) => break g,
            Err(_) => {
                if Instant::now() >= deadline {
                    return reply(
                        stream,
                        "409 Conflict",
                        r#"{"error":"a session is already running"}"#,
                    );
                }
                std::thread::sleep(Duration::from_millis(50));
            }
        }
    };
    let _busy = BusyGuard::take();
    let mut ws = tungstenite::accept(stream).map_err(|e| anyhow::anyhow!("handshake: {e}"))?;
    ws.get_ref()
        .set_read_timeout(Some(Duration::from_millis(2)))?;
    ws.get_ref().set_nodelay(true)?;
    live(&mut ws, &mut guard, model, id, epoch)
}

/// Background helpers for one connection: the encoder (input track to codes)
/// and MusicCoCa (prompts to style tokens), so neither stalls the frame loop.
fn spawn_encoder(codec: PathBuf) -> (mpsc::Sender<Option<Vec<f32>>>, mpsc::Receiver<Vec<i32>>) {
    let (tx, rx) = mpsc::channel::<Option<Vec<f32>>>();
    let (tx_codes, rx_codes) = mpsc::channel();
    std::thread::spawn(move || {
        let mut s = Store::new();
        if s.add_file(&codec, "").is_err() {
            return;
        }
        let Ok(mut enc) = Encoder::load(&s, "", IN_RVQ) else {
            return;
        };
        // The encoder thread has a 40 ms deadline too; without MMCSS it gets
        // throttled behind whatever window is in the foreground.
        crate::rt::pro_audio_thread();
        // The STFT is a 480x960 DFT with no state: the heaviest, cleanest part
        // of the encoder to keep off the CPU. It gets a device of its own so
        // it runs beside the transformer instead of queueing behind it.
        // `MUSIC_M_CPU_STFT=1` restores the original path for A/B checks.
        let gpu_stft = if std::env::var("MUSIC_M_CPU_STFT").as_deref() == Ok("1") {
            None
        } else {
            pollster::block_on(Gpu::new())
                .ok()
                .map(|g| GpuStft::new(Arc::new(g), 8))
        };
        let mut buf: Vec<f32> = Vec::new();
        for msg in rx {
            // `None` starts a new session. The encoder keeps the samples it has
            // not framed yet and the convolution history behind them, so reusing
            // it would feed the previous take into the new one and grow the
            // backlog every time the player presses Start. Reloading is cheaper
            // than threading a reset through every streaming layer below it.
            let Some(pcm) = msg else {
                if let Ok(fresh) = Encoder::load(&s, "", IN_RVQ) {
                    enc = fresh;
                }
                buf.clear();
                continue;
            };
            let codes = match &gpu_stft {
                Some(gs) => {
                    buf.extend_from_slice(&pcm);
                    let mut off = 0usize;
                    let mut starts = Vec::new();
                    while buf.len() - off >= STFT_N * 2 {
                        starts.push(off);
                        off += STFT_HOP * 2;
                    }
                    if starts.is_empty() {
                        Vec::new()
                    } else {
                        let spec = {
                            let windows: Vec<&[f32]> =
                                starts.iter().map(|&o| &buf[o..o + STFT_N * 2]).collect();
                            gs.frames(&windows)
                        };
                        let spec = match spec {
                            Ok(v) => v,
                            Err(_) => starts
                                .iter()
                                .map(|&o| enc.stft_frame(&buf[o..o + STFT_N * 2]))
                                .collect(),
                        };
                        buf.drain(..off);
                        enc.push_frames(spec)
                    }
                }
                None => enc.push(&pcm),
            };
            for c in codes {
                if tx_codes.send(c).is_err() {
                    return;
                }
            }
        }
    });
    (tx, rx_codes)
}

fn spawn_style(
    model: PathBuf,
) -> (
    mpsc::Sender<Vec<String>>,
    mpsc::Receiver<Result<[i32; STYLE_RVQ]>>,
) {
    let (tx, rx) = mpsc::channel::<Vec<String>>();
    let (tx_out, rx_out) = mpsc::channel();
    std::thread::spawn(move || {
        // One MusicCoCa for the whole session. `style_tokens` reopened the
        // model per prompt, so a preset click took seconds to reach the engine
        // (measured: only the first of 12 presets came back within 7 s).
        let coca = MusicCoca::open(&model.join("musiccoca"));
        for prompts in rx {
            let r = match coca.as_ref() {
                Ok(c) => style_tokens_with(c, &prompts),
                Err(e) => Err(anyhow::anyhow!("{e:#}")),
            };
            if tx_out.send(r).is_err() {
                return;
            }
        }
    });
    (tx, rx_out)
}

fn send_json(ws: &mut tungstenite::WebSocket<TcpStream>, v: Value) -> Result<()> {
    ws.send(Message::text(v.to_string()))?;
    Ok(())
}

fn live(
    ws: &mut tungstenite::WebSocket<TcpStream>,
    eng: &mut Engine,
    model: &Path,
    id: &str,
    epoch: u64,
) -> Result<()> {
    let codec = model.join("spectrostream/codec.safetensors");
    let (enc_tx, codes_rx) = spawn_encoder(codec.clone());
    let (style_tx, style_rx) = spawn_style(model.to_path_buf());
    let dec = DecodeThread::spawn(codec.clone())?;
    send_json(
        ws,
        json!({"type":"ready","model":id,"format":eng.format,"adapter":eng.llm_adapter(),"roles":config::ROLE_NAMES}),
    )?;

    let mut playing = false;
    let mut started = false;
    let connected_at = Instant::now();
    let mut start = Instant::now();
    let mut made = 0usize;
    let mut sent = 0usize;
    // 输入按顺序排队，每生成一帧消费一帧。以前只留最后一帧，
    // 一次到多帧时中间的就被覆盖掉了——模型听到的演奏是有洞的。
    let mut input_q: std::collections::VecDeque<Vec<i32>> = std::collections::VecDeque::new();
    let mut gpu_ms = 0.0f64;
    let mut in_recv = 0usize;
    let mut in_used = 0usize;
    let mut seed = 42u64;
    let mut skipping = false;
    // Per-section timing of the frame loop. The loop only makes one frame per
    // turn, so anything that pushes a turn past 40 ms costs throughput for
    // good: `made` never catches `due` again and the page schedules every
    // frame in the past. `MUSIC_M_TRACE=1` prints the breakdown every 25 frames.
    let trace = std::env::var("MUSIC_M_TRACE").as_deref() == Ok("1");
    // The frame loop itself: one transformer step per turn, 40 ms budget.
    let mmcss = crate::rt::pro_audio_thread();
    if trace {
        eprintln!("trace: frame loop MMCSS Pro Audio = {mmcss}");
    }
    let mut t_read = 0.0f64;
    let mut t_step = 0.0f64;
    let mut t_send = 0.0f64;
    let mut t_turn = 0.0f64;
    let mut turns = 0usize;
    let mut all_turns = 0usize;
    let mut slow_turns = 0usize;
    let mut worst_turn = 0.0f64;
    let mut dec_ms = 0.0f64;
    let mut dec_n = 0usize;
    let mut worst_dec = 0.0f64;
    let mut dec_sent_at: std::collections::VecDeque<Instant> = std::collections::VecDeque::new();
    eng.reset(seed);
    loop {
        let turn_start = Instant::now();
        all_turns += 1;
        // 1. Messages from the page.
        loop {
            match ws.read() {
                Ok(Message::Binary(b)) => {
                    let pcm: Vec<f32> = b
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect();
                    enc_tx.send(Some(pcm)).ok();
                }
                Ok(Message::Text(t)) => {
                    let v: Value = serde_json::from_str(t.as_str()).unwrap_or(Value::Null);
                    match v["type"].as_str() {
                        Some("config") => {
                            if let Some(p) = v.get("prompt") {
                                let prompts: Vec<String> = match p {
                                    Value::String(s) if !s.trim().is_empty() => vec![s.clone()],
                                    Value::Array(a) => a
                                        .iter()
                                        .filter_map(|x| x.as_str().map(String::from))
                                        .collect(),
                                    _ => Vec::new(),
                                };
                                if prompts.is_empty() {
                                    eng.style = [MASKED; STYLE_RVQ];
                                } else {
                                    style_tx.send(prompts).ok();
                                }
                            }
                            if let Some(r) = v.get("role") {
                                eng.role = r.as_str().and_then(config::role_index);
                            }
                            if let Some(s) = v.get("settings") {
                                let mut st: Settings = eng.settings;
                                let f = |k: &str, d: f32| {
                                    s.get(k).and_then(|x| x.as_f64()).map_or(d, |x| x as f32)
                                };
                                st.temperature = f("temperature", st.temperature);
                                st.top_k = (f("top_k", st.top_k as f32) as usize).clamp(1, 1024);
                                st.cfg_style = f("cfg_musiccoca", st.cfg_style);
                                st.cfg_audio = f("cfg_audio", st.cfg_audio);
                                st.cfg_role = f("cfg_role", st.cfg_role);
                                st.style_levels = (f("style_levels", st.style_levels as f32)
                                    as usize)
                                    .min(STYLE_RVQ);
                                eng.set_settings(st);
                            }
                            if let Some(s) = v.get("seed").and_then(|x| x.as_u64()) {
                                seed = s;
                            }
                        }
                        Some("start") => {
                            started = true;
                            eng.reset(seed);
                            dec.reset();
                            crate::generate::DECODE_US
                                .store(0, std::sync::atomic::Ordering::Relaxed);
                            crate::generate::DECODE_N
                                .store(0, std::sync::atomic::Ordering::Relaxed);
                            crate::generate::DECODE_WORST_US
                                .store(0, std::sync::atomic::Ordering::Relaxed);
                            // Drop the previous take's buffered samples before the drain,
                            // so the codes that come back are all from this session.
                            enc_tx.send(None).ok();
                            skipping = true;
                            while codes_rx.try_recv().is_ok() {}
                            input_q.clear();
                            in_recv = 0;
                            in_used = 0;
                            playing = true;
                            start = Instant::now();
                            made = 0;
                            sent = 0;
                            gpu_ms = 0.0;
                        }
                        Some("stop") => playing = false,
                        _ => {}
                    }
                }
                Ok(Message::Close(_)) => return Ok(()),
                Ok(_) => {}
                Err(tungstenite::Error::Io(e))
                    if matches!(
                        e.kind(),
                        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                    ) =>
                {
                    break;
                }
                Err(tungstenite::Error::ConnectionClosed | tungstenite::Error::AlreadyClosed) => {
                    return Ok(());
                }
                Err(e) => return Err(e.into()),
            }
        }
        // 2. New style tokens and input codes.
        t_read += turn_start.elapsed().as_secs_f64() * 1000.0;
        while let Ok(r) = style_rx.try_recv() {
            match r {
                Ok(t) => {
                    eng.style = t;
                    send_json(ws, json!({"type":"style","tokens":t}))?;
                }
                Err(e) => send_json(ws, json!({"type":"error","message":format!("{e:#}")}))?,
            }
        }
        while let Ok(c) = codes_rx.try_recv() {
            in_recv += 1;
            input_q.push_back(c);
            // 队列太长说明积压了，丢掉最旧的（这是真的落后，不是正常路径）。
            while input_q.len() > 8 {
                input_q.pop_front();
            }
        }
        // 3. Make the next frame when the clock allows.
        let lead = lead();
        let due = (start.elapsed().as_secs_f64() / 0.04) as usize + lead;
        if playing && made < due {
            let t = Instant::now();
            let input = input_q.pop_front();
            if input.is_some() {
                in_used += 1;
            }
            let input = input.as_deref().map(|c| &c[..IN_RVQ]);
            let tokens = pollster::block_on(eng.step(input))?;
            gpu_ms += t.elapsed().as_secs_f64() * 1000.0;
            t_step += t.elapsed().as_secs_f64() * 1000.0;
            dec.push(tokens);
            dec_sent_at.push_back(Instant::now());
            made += 1;
        }
        // 4. Send decoded audio.
        let mut idle = true;
        let t_s = Instant::now();
        while let Ok(pcm) = dec.rx.try_recv() {
            idle = false;
            if let Some(t0) = dec_sent_at.pop_front() {
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                dec_ms += ms;
                dec_n += 1;
                if ms > worst_dec {
                    worst_dec = ms;
                }
            }
            if skipping || pcm.is_empty() {
                skipping &= !pcm.is_empty();
                continue;
            }
            let bytes: Vec<u8> = pcm.iter().flat_map(|s| s.to_le_bytes()).collect();
            ws.send(Message::binary(bytes))?;
            sent += 1;
            if sent.is_multiple_of(25) {
                if trace {
                    let dn = crate::generate::DECODE_N.load(std::sync::atomic::Ordering::Relaxed);
                    let du = crate::generate::DECODE_US.load(std::sync::atomic::Ordering::Relaxed);
                    let dw =
                        crate::generate::DECODE_WORST_US.load(std::sync::atomic::Ordering::Relaxed);
                    eprintln!(
                        "trace frame {sent}: step {:.1} ms/frame | turn {:.1} ms avg (read {:.2}, send {:.2}) | \
                         decoder step {:.1} ms avg, worst {:.1} (n={dn}) | push->recv {:.1} ms avg, worst {:.1} | \
                         turns {} slow(>40ms) {} worst {:.1} | made {made} due {due} q {} in_recv {in_recv} in_used {in_used}",
                        t_step / made.max(1) as f64,
                        t_turn / turns.max(1) as f64,
                        t_read / all_turns.max(1) as f64,
                        t_send / all_turns.max(1) as f64,
                        du as f64 / dn.max(1) as f64 / 1000.0,
                        dw as f64 / 1000.0,
                        dec_ms / dec_n.max(1) as f64,
                        worst_dec,
                        turns,
                        slow_turns,
                        worst_turn,
                        input_q.len(),
                    );
                }
                send_json(
                    ws,
                    json!({"type":"stats","frame":sent,"ms_per_frame":gpu_ms / made.max(1) as f64,
                          "behind":made < due.saturating_sub(lead),
                          "in_recv":in_recv,"in_used":in_used,
                          "decode_ms":dec_ms / dec_n.max(1) as f64, "worst_decode_ms":worst_dec,
                          "queue":input_q.len(), "slow_turns":slow_turns, "worst_turn_ms":worst_turn}),
                )?;
            }
        }
        t_send += t_s.elapsed().as_secs_f64() * 1000.0;
        let turn = turn_start.elapsed().as_secs_f64() * 1000.0;
        t_turn += turn;
        turns += 1;
        if turn > 40.0 {
            slow_turns += 1;
        }
        if turn > worst_turn {
            worst_turn = turn;
        }
        if idle && (!playing || made >= due) {
            std::thread::sleep(Duration::from_millis(2));
        }
        // A stale tab that reconnected on its own never sends `start`, yet it
        // still holds the only engine session. Release it so a fresh window can
        // take over instead of getting a 409 forever.
        if !started && connected_at.elapsed() >= Duration::from_secs(12) {
            return Ok(());
        }
        // A window that pressed Start asked to take the model over.
        if EPOCH.load(std::sync::atomic::Ordering::Relaxed) != epoch {
            let _ = send_json(
                ws,
                json!({"type":"error","message":"another window took over the model"}),
            );
            return Ok(());
        }
    }
}
