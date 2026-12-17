//! V4 confirmatory bench. cargo run --release --example bench_v4 [reg|audio]
use riemann_ctt_reservoir::*;
use std::sync::atomic::{AtomicUsize, Ordering};

fn lorenz(seed: u64, n: usize) -> (Vec<Vec<f64>>, Vec<f64>) {
    let mut rng = Rng::new(seed);
    let (mut x, mut y, mut z) = (1.0 + rng.normal() * 0.1, 1.0, 1.0);
    let dt = 0.01;
    let mut xs = Vec::new(); let mut zs = Vec::new();
    for t in 0..(n + 5) * 5 + 2000 {
        let dx = 10.0 * (y - x); let dy = x * (28.0 - z) - y; let dz = x * y - 8.0 / 3.0 * z;
        x += dt * dx; y += dt * dy; z += dt * dz;
        if t >= 2000 && t % 5 == 0 { xs.push(x / 10.0); zs.push(z / 25.0); }
    }
    (xs[..n].iter().map(|&v| vec![v]).collect(), zs[5..5 + n].to_vec())
}
fn memory(seed: u64, n: usize) -> (Vec<Vec<f64>>, Vec<f64>) {
    let mut rng = Rng::new(seed);
    let u: Vec<f64> = (0..n).map(|_| rng.uniform() * 2.0 - 1.0).collect();
    let y: Vec<f64> = (0..n).map(|t| if t >= 15 { u[t - 15] } else { 0.0 }).collect();
    (u.iter().map(|&v| vec![v]).collect(), y)
}
fn task(name: &str, seed: u64, n: usize) -> (Vec<Vec<f64>>, Vec<f64>) {
    match name { "narma" => narma10(seed, n), "mackey" => mackey_glass(seed, n),
                 "lorenz" => lorenz(seed, n), _ => memory(seed, n) }
}
fn cfg_for(variant: &str, seed: u64) -> Option<Config> {
    let base = Config { seed, ..Default::default() };
    Some(match variant {
        "gamma_s1" => Config { coh_stride: 1, ..base },
        "gamma_s24" => Config { coh_stride: 24, ..base },
        "gamma_s25" => Config { coh_stride: 25, ..base },
        "shuffled_s25" => Config { coh_stride: 25, freq_kind: FreqKind::Shuffled, ..base },
        "log_s25" => Config { coh_stride: 25, freq_kind: FreqKind::Log, ..base },
        "randomlog_s25" => Config { coh_stride: 25, freq_kind: FreqKind::RandomLog, ..base },
        "gamma_s25_osc" => Config { coh_stride: 25, mode: Mode::OscOnly, ..base },
        "gamma_s25_field" => Config { coh_stride: 25, mode: Mode::FieldOnly, ..base },
        "gamma_s25_noquad" => Config { coh_stride: 25, quad: false, ..base },
        _ => return None, // esn
    })
}
fn reg_job(variant: &str, task_name: &str, seed: u64) -> f64 {
    let (u, y) = task(task_name, seed, 3700);
    let feats = match cfg_for(variant, seed) {
        Some(cfg) => Reservoir::new(1, cfg).run(&u, 200),
        None => Esn::new(1, 384, seed).run(&u, 200),
    };
    let y = &y[200..];
    let readout = RidgeReadout::fit(&feats[..2500], &y[..2500]);
    let pred = readout.predict(&feats[2500..3500]);
    let yt = &y[2500..3500];
    let mean = yt.iter().sum::<f64>() / yt.len() as f64;
    let std = (yt.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / yt.len() as f64).sqrt();
    (pred.iter().zip(yt).map(|(p, t)| (p - t).powi(2)).sum::<f64>() / yt.len() as f64).sqrt() / std
}

// synthetic formant digit waveform, 8kHz, 0.5s, speaker = formant scale
fn synth_wave(class: usize, speaker: usize, rng: &mut Rng) -> Vec<f64> {
    let sr = 8000.0; let n = 4000;
    let scale = 0.85 + 0.06 * speaker as f64;
    let f0 = (110.0 + 12.0 * class as f64) * scale * (1.0 + rng.normal() * 0.01);
    let formants = [500.0 + 90.0 * ((class * 7) % 10) as f64,
                    1200.0 + 140.0 * ((class * 3) % 10) as f64,
                    2400.0 + 120.0 * ((class * 5) % 10) as f64];
    (0..n).map(|t| {
        let seg = t * 3 / n;
        let env = (std::f64::consts::PI * t as f64 / n as f64).sin().powf(0.5);
        let ph = 2.0 * std::f64::consts::PI * f0 * (1.0 + 0.08 * seg as f64) * t as f64 / sr;
        let mut s = (ph).sin() * 0.5;
        for (i, f) in formants.iter().enumerate() {
            s += (0.35 / (i + 1) as f64)
                * (2.0 * std::f64::consts::PI * f * scale * (1.0 + 0.05 * seg as f64) * t as f64 / sr
                   + i as f64).sin();
        }
        env * s + rng.normal() * 0.03
    }).collect()
}
fn audio_job(variant: &str, input: &str, seed: u64) -> f64 {
    let mut rng = Rng::new(seed + 999);
    let test_sp = [seed as usize % 6, (seed as usize + 1) % 6];
    let (mut xtr, mut ytr, mut xte, mut yte) = (vec![], vec![], vec![], vec![]);
    for speaker in 0..6 { for rep in 0..16 { for class in 0..10 {
        if rep % 2 == 1 { continue; }
        let wave = synth_wave(class, speaker, &mut rng);
        let seq: Vec<Vec<f64>> = match input {
            "logmel" => log_mel_frames(&wave, 8000.0),
            "cmel" => complex_mel_input(&wave, 8000.0, None),
            "cmel_rot" => complex_mel_input(&wave, 8000.0, Some(seed + 4242)),
            _ => waveform_input(&wave, 16),
        };
        let dim = seq[0].len();
        let gain = if dim > 1 { 4.0 } else { 1.0 };
        let feats = match cfg_for(variant, seed) {
            Some(cfg) => Reservoir::new(dim, Config { input_gain: gain, ..cfg }).run(&seq, 2),
            None => Esn::new(dim, 384, seed).run(&seq, 2),
        };
        let pooled = pool(&feats);
        if test_sp.contains(&speaker) { xte.push(pooled); yte.push(class); }
        else { xtr.push(pooled); ytr.push(class); }
    }}}
    let clf = RidgeClassifier::fit(&xtr, &ytr, 10);
    xte.iter().zip(&yte).filter(|(x, &y)| clf.predict_one(x) == y).count() as f64 / yte.len() as f64
}

fn run_parallel<T: Send + Sync>(jobs: Vec<T>, f: impl Fn(&T) -> f64 + Sync) -> Vec<f64> {
    let idx = AtomicUsize::new(0);
    let out: Vec<std::sync::Mutex<Option<f64>>> = jobs.iter().map(|_| std::sync::Mutex::new(None)).collect();
    std::thread::scope(|s| {
        for _ in 0..4 { s.spawn(|| loop {
            let i = idx.fetch_add(1, Ordering::SeqCst);
            if i >= jobs.len() { break; }
            let v = f(&jobs[i]);
            *out[i].lock().unwrap() = Some(v);
        }); }
    });
    out.into_iter().map(|m| m.into_inner().unwrap().unwrap()).collect()
}

fn main() {
    let mode = std::env::args().nth(1).unwrap_or_else(|| "reg".into());
    if mode == "reg" {
        let variants = ["gamma_s1","gamma_s24","gamma_s25","shuffled_s25","log_s25",
                        "randomlog_s25","gamma_s25_osc","gamma_s25_field","gamma_s25_noquad","esn"];
        let tasks = ["narma","mackey","lorenz","memory"];
        let mut jobs = Vec::new();
        for v in variants { for t in tasks { for seed in 81..111u64 { jobs.push((v, t, seed)); } } }
        let vals = run_parallel(jobs.clone(), |&(v, t, s)| reg_job(v, t, s));
        for ((v, t, s), val) in jobs.iter().zip(&vals) { println!("REG {v} {t} {s} {val:.6}"); }
    } else {
        let mut jobs = Vec::new();
        for v in ["gamma_s25","log_s25","esn"] {
            for input in ["logmel","cmel","cmel_rot","waveform"] {
                for seed in 81..91u64 { jobs.push((v, input, seed)); }
            }
        }
        let vals = run_parallel(jobs.clone(), |&(v, i, s)| audio_job(v, i, s));
        for ((v, i, s), val) in jobs.iter().zip(&vals) { println!("AUD {v} {i} {s} {val:.6}"); }
    }
}
