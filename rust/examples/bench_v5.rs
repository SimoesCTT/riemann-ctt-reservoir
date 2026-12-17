//! V5 bench. cargo run --release --example bench_v5 [train|scale|audio|recon]
use riemann_ctt_reservoir::*;
use std::sync::atomic::{AtomicUsize, Ordering};

fn lorenz(seed: u64, n: usize) -> (Vec<Vec<f64>>, Vec<f64>) {
    let mut rng = Rng::new(seed);
    let (mut x, mut y, mut z) = (1.0 + rng.normal() * 0.1, 1.0, 1.0);
    let dt = 0.01; let mut xs = Vec::new(); let mut zs = Vec::new();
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
fn nrmse(pred: &[f64], yt: &[f64]) -> f64 {
    let mean = yt.iter().sum::<f64>() / yt.len() as f64;
    let std = (yt.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / yt.len() as f64).sqrt();
    (pred.iter().zip(yt).map(|(p, t)| (p - t).powi(2)).sum::<f64>() / yt.len() as f64).sqrt() / std
}
fn frozen_job(cfg: Config, task_name: &str, seed: u64) -> f64 {
    let (u, y) = task(task_name, seed, 3700);
    let feats = Reservoir::new(1, cfg).run(&u, 200);
    let y = &y[200..];
    let readout = RidgeReadout::fit(&feats[..2500], &y[..2500]);
    nrmse(&readout.predict(&feats[2500..3500]), &y[2500..3500])
}
fn train_job(kind: FreqKind, task_name: &str, seed: u64) -> (f64, f64) {
    let (u, y) = task(task_name, seed, 3700);
    let us: Vec<f64> = u.iter().map(|r| r[0]).collect();
    let mut net = TrainablePhaseNet::new(kind, 48, seed);
    net.ridge_init_readout(&us[..2700], &y[..2700], 200);
    net.train_early_stop(&us[..2700], &y[..2700], 200, 500, 150, 0.01);
    let pred = net.predict_series(&us);
    let drift = net.frequencies_now().iter().zip(&net.init_freq)
        .map(|(a, b)| (a - b).abs()).sum::<f64>() / 48.0;
    (nrmse(&pred[2700..3700], &y[2700..3700]), drift)
}
fn run_parallel<T: Send + Sync, R: Send>(jobs: Vec<T>, f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let idx = AtomicUsize::new(0);
    let out: Vec<std::sync::Mutex<Option<R>>> = jobs.iter().map(|_| std::sync::Mutex::new(None)).collect();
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

// phase-coded class: identical harmonic magnitudes, class = phase offsets
fn phase_wave(class: usize, scale: f64, rng: &mut Rng) -> Vec<f64> {
    let sr = 8000.0; let n = 4000;
    let f0 = 150.0 * scale * (1.0 + rng.normal() * 0.01);
    let ph0 = rng.uniform() * 2.0 * std::f64::consts::PI;
    (0..n).map(|t| {
        let env = (std::f64::consts::PI * t as f64 / n as f64).sin().powf(0.5);
        let mut s = 0.0;
        for k in 1..=8usize {
            let phase = ph0 + class as f64 * k as f64 * 0.7;
            s += (1.0 / k as f64)
                * (2.0 * std::f64::consts::PI * f0 * k as f64 * t as f64 / sr + phase).sin();
        }
        env * s + rng.normal() * 0.02
    }).collect()
}
fn formant_wave(class: usize, speaker: usize, rng: &mut Rng) -> Vec<f64> {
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
        let mut s = ph.sin() * 0.5;
        for (i, f) in formants.iter().enumerate() {
            s += (0.35 / (i + 1) as f64)
                * (2.0 * std::f64::consts::PI * f * scale * (1.0 + 0.05 * seg as f64) * t as f64 / sr
                   + i as f64).sin();
        }
        env * s + rng.normal() * 0.03
    }).collect()
}
fn audio_feats(input: &str, wave: &[f64], seed: u64) -> Vec<Vec<f64>> {
    match input {
        "logmel" => log_mel_frames(wave, 8000.0),
        "pc_full" => phase_coeff_frames(wave, 8000.0,
            &phase_coeff_freqs(FreqKind::Gamma, 24, seed, 50.0, 3800.0), 256, 128, PhaseFeat::Full),
        "pc_amp" => phase_coeff_frames(wave, 8000.0,
            &phase_coeff_freqs(FreqKind::Gamma, 24, seed, 50.0, 3800.0), 256, 128, PhaseFeat::AmpOnly),
        "pc_phase" => phase_coeff_frames(wave, 8000.0,
            &phase_coeff_freqs(FreqKind::Gamma, 24, seed, 50.0, 3800.0), 256, 128, PhaseFeat::PhaseOnly),
        "pc_log" => phase_coeff_frames(wave, 8000.0,
            &phase_coeff_freqs(FreqKind::Log, 24, seed, 50.0, 3800.0), 256, 128, PhaseFeat::Full),
        _ => phase_coeff_frames(wave, 8000.0,
            &phase_coeff_freqs(FreqKind::Shuffled, 24, seed, 50.0, 3800.0), 256, 128, PhaseFeat::Full),
    }
}
fn classify_job(kind: &str, input: &str, seed: u64) -> f64 {
    let mut rng = Rng::new(seed + 999);
    let (mut xtr, mut ytr, mut xte, mut yte) = (vec![], vec![], vec![], vec![]);
    let test_sp = [seed as usize % 6, (seed as usize + 1) % 6];
    for speaker in 0..6 { for rep in 0..16 { for class in 0..10 {
        if rep % 2 == 1 { continue; }
        let wave = if kind == "phase" {
            phase_wave(class, 0.85 + 0.06 * speaker as f64, &mut rng)
        } else { formant_wave(class, speaker, &mut rng) };
        let seq = audio_feats(input, &wave, seed);
        let dim = seq[0].len();
        let cfg = Config { seed, input_gain: 4.0, ..Default::default() };
        let feats = Reservoir::new(dim, cfg).run(&seq, 2);
        let pooled = pool(&feats);
        if test_sp.contains(&speaker) { xte.push(pooled); yte.push(class); }
        else { xtr.push(pooled); ytr.push(class); }
    }}}
    let clf = RidgeClassifier::fit(&xtr, &ytr, 10);
    xte.iter().zip(&yte).filter(|(x, &y)| clf.predict_one(x) == y).count() as f64 / yte.len() as f64
}

fn main() {
    let mode = std::env::args().nth(1).unwrap_or_else(|| "train".into());
    match mode.as_str() {
        "train" => {
            let variants = ["frozen_full", "frozen_osc", "train_gamma", "train_log", "train_shuffled"];
            let tasks = ["narma", "mackey", "lorenz", "memory"];
            let mut jobs = Vec::new();
            for v in variants { for t in tasks { for seed in 111..131u64 { jobs.push((v, t, seed)); } } }
            let vals = run_parallel(jobs.clone(), |&(v, t, s)| match v {
                "frozen_full" => (frozen_job(Config { seed: s, ..Default::default() }, t, s), 0.0),
                "frozen_osc" => (frozen_job(Config { seed: s, mode: Mode::OscOnly, ..Default::default() }, t, s), 0.0),
                "train_gamma" => train_job(FreqKind::Gamma, t, s),
                "train_log" => train_job(FreqKind::Log, t, s),
                _ => train_job(FreqKind::Shuffled, t, s),
            });
            for ((v, t, s), (val, drift)) in jobs.iter().zip(&vals) {
                println!("TRAIN {v} {t} {s} {val:.6} {drift:.6}");
            }
        }
        "scale" => {
            let mut jobs = Vec::new();
            for n_osc in [24usize, 48, 96] { for t in ["narma", "mackey"] {
                for seed in 111..121u64 { jobs.push((format!("n{n_osc}"), t, seed, n_osc, 6usize)); } } }
            for seed in 111..121u64 { jobs.push(("grid4".to_string(), "narma", seed, 48, 4)); }
            let vals = run_parallel(jobs.clone(), |&(ref v, t, s, n_osc, grid)| {
                let _ = v;
                frozen_job(Config { seed: s, n_osc, grid, coh_stride: 25.min(n_osc - 1), ..Default::default() }, t, s)
            });
            for ((v, t, s, _, _), val) in jobs.iter().zip(&vals) {
                println!("SCALE {v} {t} {s} {val:.6}");
            }
            for n_osc in [24usize, 48, 96] {
                let r = Reservoir::new(1, Config { n_osc, ..Default::default() });
                println!("DIM n{n_osc} {}", r.feature_dim());
            }
        }
        "audio" => {
            let mut jobs = Vec::new();
            for input in ["pc_full", "pc_amp", "pc_phase", "pc_log", "pc_shuffled", "logmel"] {
                for seed in 111..121u64 { jobs.push(("phase", input, seed)); }
            }
            for input in ["pc_full", "logmel"] {
                for seed in 111..121u64 { jobs.push(("formant", input, seed)); }
            }
            let vals = run_parallel(jobs.clone(), |&(k, i, s)| classify_job(k, i, s));
            for ((k, i, s), val) in jobs.iter().zip(&vals) { println!("AUD5 {k} {i} {s} {val:.6}"); }
        }
        "debug" => {
            for lr in [0.01, 0.003, 0.001, 0.0003] {
                for epochs in [20usize, 60, 150] {
                    let (u, y) = task("narma", 999, 3700);
                    let us: Vec<f64> = u.iter().map(|r| r[0]).collect();
                    let mut net = TrainablePhaseNet::new(FreqKind::Gamma, 48, 999);
                    net.ridge_init_readout(&us[..2700], &y[..2700], 200);
                    let pre = nrmse(&net.predict_series(&us)[2700..3700], &y[2700..3700]);
                    net.train(&us[..2700], &y[..2700], 200, epochs, lr);
                    let post = nrmse(&net.predict_series(&us)[2700..3700], &y[2700..3700]);
                    println!("DEBUG lr={lr} epochs={epochs} pre={pre:.4} post={post:.4}");
                }
            }
        }
        "debug2" => {
            for tname in ["narma", "mackey", "lorenz", "memory"] {
                let (u, y) = task(tname, 999, 3700);
                let us: Vec<f64> = u.iter().map(|r| r[0]).collect();
                let mut net = TrainablePhaseNet::new(FreqKind::Gamma, 48, 999);
                net.ridge_init_readout(&us[..2700], &y[..2700], 200);
                let pre = nrmse(&net.predict_series(&us)[2700..3700], &y[2700..3700]);
                let ep = net.train_early_stop(&us[..2700], &y[..2700], 200, 500, 150, 0.01);
                let post = nrmse(&net.predict_series(&us)[2700..3700], &y[2700..3700]);
                println!("DEBUG2 {tname} pre={pre:.4} post={post:.4} best_epoch={ep}");
            }
        }
        _ => { // recon
            let sr = 8000.0;
            let signals: Vec<(&str, Vec<f64>)> = vec![
                ("multitone", (0..8000).map(|t| { let t = t as f64 / sr;
                    (2.0*std::f64::consts::PI*220.0*t).sin()*0.5
                    + (2.0*std::f64::consts::PI*880.0*t+1.0).sin()*0.3
                    + (2.0*std::f64::consts::PI*1760.0*t+2.0).sin()*0.2 }).collect()),
                ("chirp", (0..8000).map(|t| { let tt = t as f64 / sr;
                    (2.0*std::f64::consts::PI*(100.0*tt + 900.0*tt*tt)).sin()*0.6 }).collect()),
                ("formant", formant_wave(3, 2, &mut Rng::new(7))),
            ];
            for (name, wave) in &signals {
                for (kind_name, kind) in [("gamma", FreqKind::Gamma), ("log", FreqKind::Log),
                                          ("shuffled", FreqKind::Shuffled)] {
                    let freqs = phase_coeff_freqs(kind, 24, 0, 50.0, 3800.0);
                    let coeffs = phase_coeffs_raw(wave, sr, &freqs, 256, 64);
                    let rec = phase_coeff_reconstruct(&coeffs, &freqs, sr, 256, 64, wave.len());
                    let hi = wave.len() - 1000; let (a, b) = (&wave[1000..hi], &rec[1000..hi]);
                    let (ma, mb) = (a.iter().sum::<f64>()/a.len() as f64,
                                    b.iter().sum::<f64>()/b.len() as f64);
                    let cov: f64 = a.iter().zip(b).map(|(x,y)| (x-ma)*(y-mb)).sum();
                    let corr = cov / (a.iter().map(|x|(x-ma).powi(2)).sum::<f64>()
                        * b.iter().map(|y|(y-mb).powi(2)).sum::<f64>()).sqrt();
                    let snr = 10.0 * (a.iter().map(|x| x*x).sum::<f64>()
                        / a.iter().zip(b).map(|(x,y)| (x-y).powi(2)).sum::<f64>()).log10();
                    println!("RECON {name} {kind_name} corr={corr:.4} snr_db={snr:.2}");
                }
            }
        }
    }
}
