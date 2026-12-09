//! Band-limited resampling matching resampy 0.4 (ISC licence) with its
//! `kaiser_best` filter, which MusicCoCa's audio path uses upstream.

/// resampy's `kaiser_best` filter: 50 zero crossings, 8192 steps each.
const NUM_ZEROS: usize = 50;
const PRECISION: usize = 8192;
const ROLLOFF: f64 = 0.917_347_371_260_876_1;
const BETA: f64 = 12.984_585_251_213_234;

fn bessel_i0(x: f64) -> f64 {
    let (mut sum, mut term, q) = (1.0f64, 1.0f64, x * x / 4.0);
    for k in 1..500 {
        term *= q / (k * k) as f64;
        sum += term;
        if term < sum * 1e-17 {
            break;
        }
    }
    sum
}

/// Right half of the interpolation filter, as resampy's `sinc_window`.
fn half_window() -> Vec<f64> {
    let n = PRECISION * NUM_ZEROS;
    let m = (2 * n + 1) as f64;
    let i0b = bessel_i0(BETA);
    (0..=n)
        .map(|i| {
            let t = ROLLOFF * (i as f64 * NUM_ZEROS as f64 / n as f64);
            let sinc = if t == 0.0 {
                1.0
            } else {
                (std::f64::consts::PI * t).sin() / (std::f64::consts::PI * t)
            };
            let k = (n + i) as f64;
            let r = 2.0 * k / (m - 1.0) - 1.0;
            let taper = bessel_i0(BETA * (1.0 - r * r).max(0.0).sqrt()) / i0b;
            ROLLOFF * sinc * taper
        })
        .collect()
}

/// Resamples one channel of f32 audio like `resampy.resample(x, from, to)`
/// (accumulating into f32 as resampy does for f32 input).
pub fn resample(x: &[f32], from: usize, to: usize) -> Vec<f32> {
    if from == to {
        return x.to_vec();
    }
    let ratio = to as f64 / from as f64;
    let n_out = (x.len() as f64 * ratio) as usize;
    let mut win = half_window();
    if ratio < 1.0 {
        win.iter_mut().for_each(|w| *w *= ratio);
    }
    let mut delta = vec![0.0f64; win.len()];
    for i in 0..win.len() - 1 {
        delta[i] = win[i + 1] - win[i];
    }
    let scale = ratio.min(1.0);
    let step = 1.0 / ratio;
    let index_step = (scale * PRECISION as f64) as usize;
    let nwin = win.len();
    let mut y = vec![0.0f32; n_out];
    let mut time = 0.0f64;
    for out in y.iter_mut() {
        let n = time as usize;
        let mut acc = 0.0f32;
        let frac = scale * (time - n as f64);
        let index_frac = frac * PRECISION as f64;
        let offset = index_frac as usize;
        let eta = index_frac - offset as f64;
        let i_max = (n + 1).min((nwin - offset) / index_step);
        for i in 0..i_max {
            let w = win[offset + i * index_step] + eta * delta[offset + i * index_step];
            acc = (acc as f64 + w * x[n - i] as f64) as f32;
        }
        let frac = scale - frac;
        let index_frac = frac * PRECISION as f64;
        let offset = index_frac as usize;
        let eta = index_frac - offset as f64;
        let k_max = (x.len() - n - 1).min((nwin - offset) / index_step);
        for k in 0..k_max {
            let w = win[offset + k * index_step] + eta * delta[offset + k * index_step];
            acc = (acc as f64 + w * x[n + k + 1] as f64) as f32;
        }
        *out = acc;
        time += step;
    }
    y
}
