//! A fixed-size worker pool per codec stage.
//!
//! Live mode runs two codec stages at the same time: the decoder turns model
//! tokens into audio for the frame just generated, the encoder turns the
//! incoming track into conditioning for the next one. They are independent, but
//! when they share Rayon's global work-stealing queue they steal from each
//! other, and the frame that loses the race misses the 40 ms budget even though
//! neither stage is late on its own.
//!
//! One pool each keeps the queues separate and the thread count honest: the sum
//! of the two is deliberately below the core count, so the thread that submits
//! and drains GPU work always has a core to run on.
//!
//! Sizes are measured, not guessed: six threads for either stage was the knee of
//! the single-stage curve on a 16-core laptop, and ten was 50% slower.

#[cfg(not(target_arch = "wasm32"))]
mod imp {
    use rayon::ThreadPool;
    use std::sync::OnceLock;

    static DECODE: OnceLock<ThreadPool> = OnceLock::new();
    static ENCODE: OnceLock<ThreadPool> = OnceLock::new();

    fn build(name: &'static str, env: &str, default: usize) -> ThreadPool {
        let threads = std::env::var(env)
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|n| *n > 0)
            .unwrap_or(default);
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(move |i| format!("{name}-{i}"))
            .build()
            .expect("codec worker pool")
    }

    /// Pool that decodes generated tokens; `MUSIC_M_DECODE_THREADS` overrides.
    pub fn decode() -> &'static ThreadPool {
        DECODE.get_or_init(|| build("mrt-dec", "MUSIC_M_DECODE_THREADS", 6))
    }

    /// Pool that encodes the input track; `MUSIC_M_ENCODE_THREADS` overrides.
    pub fn encode() -> &'static ThreadPool {
        ENCODE.get_or_init(|| build("mrt-enc", "MUSIC_M_ENCODE_THREADS", 2))
    }

    /// Run `f` on the decode pool, so any GEMM inside it lands there too.
    pub fn with_decode<R: Send>(f: impl FnOnce() -> R + Send) -> R {
        decode().install(f)
    }

    /// Run `f` on the encode pool.
    pub fn with_encode<R: Send>(f: impl FnOnce() -> R + Send) -> R {
        encode().install(f)
    }
}

#[cfg(target_arch = "wasm32")]
mod imp {
    pub fn with_decode<R>(f: impl FnOnce() -> R) -> R {
        f()
    }
    pub fn with_encode<R>(f: impl FnOnce() -> R) -> R {
        f()
    }
}

pub use imp::{with_decode, with_encode};
