//! Times the CPU SpectroStream decoder and encoder per 40 ms frame.
//! Usage: codec_bench <codec.safetensors> [frames]
use music_m_core::codec::Decoder;
use music_m_core::encoder::Encoder;
use music_m_core::store::Store;

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let path = std::path::PathBuf::from(&args[1]);
    let n: usize = args.get(2).and_then(|v| v.parse().ok()).unwrap_or(100);
    let mut s = Store::new();
    s.add_file(&path, "")?;
    let mut dec = Decoder::load(&s, "")?;
    let mut enc = Encoder::load(&s, "", 8)?;
    let codes: Vec<i32> = (0..12).map(|i| (i * 77 + 5) % 1024).collect();
    let mut audio = Vec::new();
    for _ in 0..5 {
        audio.extend(dec.step(&codes));
    }
    let t = std::time::Instant::now();
    for i in 0..n {
        let c: Vec<i32> = codes.iter().map(|c| (c + i as i32 * 13) % 1024).collect();
        audio.extend(dec.step(&c));
    }
    let d = t.elapsed().as_secs_f64() * 1000.0 / n as f64;
    let t = std::time::Instant::now();
    let mut frames = 0;
    for chunk in audio.chunks(1920 * 2) {
        frames += enc.push(chunk).len();
    }
    let e = t.elapsed().as_secs_f64() * 1000.0 / frames.max(1) as f64;
    println!("decoder {d:.1} ms/frame, encoder {e:.1} ms/frame ({frames} frames)");
    Ok(())
}
