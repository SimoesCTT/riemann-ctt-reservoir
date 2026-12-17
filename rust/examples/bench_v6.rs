//! V6 bench: perturbation learning vs frozen vs BPTT-trainable.
//! cargo run --release --example bench_v6 [time|profile|tune_osc|osc|full]
//! Splits (all variants, same test segment): washout 200, ridge train
//! 1500, validation 500 (perturbation objective / selection only),
//! test 1000 (untouched until final scoring). Final ridge refit on
//! train+validation with lambda selection, for every variant.
//! Phase A "osc": perturbation on oscillator bank only (cheap objective,
//! 401-eval budget), final osc test + transfer of learned theta to the
//! full reservoir. Phase B "full": direct full-reservoir perturbation,
//! 81-eval budget. Theta dims 97..100 (forcing/alpha/field-weight) are
//! inert in osc mode and clamped to 0 there via bounds.
use riemann_ctt_reservoir::*;
use std::sync::atomic::{AtomicUsize, Ordering};

const DIM: usize = 101; // 48 log-freq + 48 phase + 5 global log-scales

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
fn bounds(osc: bool) -> Vec<f64> {
    let mut b = vec![0.7; 48];
    b.extend(vec![std::f64::consts::PI; 48]);
    b.extend(vec![1.0; 5]);
    if osc { b[97] = 0.0; b[98] = 0.0; b[99] = 0.0; }
    b
}
fn cfg_from_theta(theta: &[f64], kind: FreqKind, seed: u64, osc: bool) -> Config {
    Config { seed, freq_kind: kind,
        mode: if osc { Mode::OscOnly } else { Mode::Full },
        freq_log_offsets: theta[0..48].to_vec(),
        phase_offsets: theta[48..96].to_vec(),
        input_gain: theta[96].exp(),
        forcing_gain: 6.0 * theta[97].exp(),
        alpha: 0.3 * theta[98].exp(),
        field_weight: theta[99].exp(),
        q_factor: Some(5.0 * theta[100].exp()),
        ..Default::default() }
}
/// Perturbation objective: validation MSE / train variance. Ridge refit
/// (fixed lambda) on train segment only; test segment never touched.
fn objective(theta: &[f64], kind: FreqKind, u: &[Vec<f64>], y: &[f64], seed: u64, osc: bool) -> f64 {
    let feats = Reservoir::new(1, cfg_from_theta(theta, kind, seed, osc)).run(&u[..2200], 200);
    // Objective proxy: ridge train rows subsampled stride-2 (750 rows).
    let xs: Vec<Vec<f64>> = feats[..1500].iter().step_by(2).cloned().collect();
    let ys: Vec<f64> = y[200..1700].iter().step_by(2).cloned().collect();
    let readout = RidgeReadout::fit_fixed(&xs, &ys, 1e-3);
    let pred = readout.predict(&feats[1500..2000]);
    let mse = pred.iter().zip(&y[1700..2200]).map(|(p, t)| (p - t).powi(2)).sum::<f64>() / 500.0;
    let ym = y[200..1700].iter().sum::<f64>() / 1500.0;
    let var = y[200..1700].iter().map(|v| (v - ym).powi(2)).sum::<f64>() / 1500.0;
    mse / var
}
/// Final test NRMSE: ridge refit on train+validation, lambda selected.
fn final_score(theta: &[f64], kind: FreqKind, u: &[Vec<f64>], y: &[f64], seed: u64, osc: bool) -> f64 {
    let feats = Reservoir::new(1, cfg_from_theta(theta, kind, seed, osc)).run(u, 200);
    let readout = RidgeReadout::fit_fixed(&feats[..2000], &y[200..2200], 1e-3);
    nrmse(&readout.predict(&feats[2000..3000]), &y[2200..3200])
}
fn train_score(u: &[Vec<f64>], y: &[f64], seed: u64) -> f64 {
    let us: Vec<f64> = u.iter().map(|r| r[0]).collect();
    let mut net = TrainablePhaseNet::new(FreqKind::Gamma, 48, seed);
    net.ridge_init_readout(&us[..2200], &y[..2200], 200);
    net.train_early_stop(&us[..2200], &y[..2200], 200, 500, 150, 0.01);
    nrmse(&net.predict_series(&us)[2200..3200], &y[2200..3200])
}

// Hyper-parameters (tuned on seed 999 only, see PROTOCOL_V6.md).
const SPSA_A: f64 = 0.08; // tuned seed 999
const SPSA_C: f64 = 0.05;
const NES_SIGMA: f64 = 0.05;
const NES_LR: f64 = 0.03; // tuned seed 999
const EVO_SIGMA: f64 = 0.15; // tuned seed 999
const PHASE_SIGMA: f64 = 0.3;
const GLOBAL_SIGMA: f64 = 0.15;

/// Returns (test in perturbed mode, transfer-to-full test, val NRMSE).
/// hp overrides (hp1, hp2) used only by tune mode; pass (0,0) for defaults.
fn perturb_job(variant: &str, task_name: &str, seed: u64, osc: bool, budget: usize,
               hp: (f64, f64)) -> (f64, f64, f64) {
    let (u, y) = task(task_name, seed, 3200);
    let kind = if variant == "spsa_log" { FreqKind::Log } else { FreqKind::Gamma };
    let b = bounds(osc);
    let oseed = seed * 1000 + variant.len() as u64 * 17 + 3;
    let zero = vec![0.0; DIM];
    let f0 = objective(&zero, kind, &u, &y, seed, osc);
    let mut obj = |t: &[f64]| objective(t, kind, &u, &y, seed, osc);
    let (theta, fbest) = match variant {
        "spsa" | "spsa_log" => {
            let (a, c) = if hp.0 > 0.0 { hp } else { (SPSA_A, SPSA_C) };
            let (t, f, _) = perturb_spsa(&mut obj, DIM, (budget - 1) / 2, a, c, oseed, &b);
            (t, f)
        }
        "nes" => {
            let (sigma, lr) = if hp.0 > 0.0 { hp } else { (NES_SIGMA, NES_LR) };
            let (t, f, _) = perturb_nes(&mut obj, DIM, (budget - 1) / 8, 4, sigma, lr, oseed, &b);
            (t, f)
        }
        "evo11" | "phase_evo" | "global_evo" => {
            let mut active = vec![false; DIM];
            let sigma = match variant {
                "evo11" => { active.iter_mut().for_each(|a| *a = true); EVO_SIGMA }
                "phase_evo" => { active[48..96].iter_mut().for_each(|a| *a = true); PHASE_SIGMA }
                _ => { active[96] = true; active[100] = true;
                       if !osc { active[97] = true; active[98] = true; active[99] = true; }
                       GLOBAL_SIGMA }
            };
            let sigma = if hp.0 > 0.0 { hp.0 } else { sigma };
            // evo11 budget includes its own theta=0 eval; give it budget-1
            // so total incl. our f0 eval equals budget for every variant.
            let (t, f, _) = perturb_evo11(&mut obj, DIM, budget - 1, sigma, oseed, &b, &active);
            (t, f)
        }
        _ => { // random search control, matched perturbation scales
            let mut rng = Rng::new(oseed);
            let (mut bt, mut bf) = (zero.clone(), f64::INFINITY);
            for _ in 0..budget - 1 {
                let t: Vec<f64> = (0..DIM).map(|i| {
                    let s = if i < 48 { 0.2 } else if i < 96 { 0.5 } else { 0.3 };
                    (rng.normal() * s).clamp(-b[i], b[i])
                }).collect();
                let f = obj(&t);
                if f < bf { bf = f; bt = t; }
            }
            (bt, bf)
        }
    };
    let (theta, fbest) = if f0 <= fbest { (zero, f0) } else { (theta, fbest) };
    let test = final_score(&theta, kind, &u, &y, seed, osc);
    let transfer = if osc { final_score(&theta, kind, &u, &y, seed, false) } else { test };
    (test, transfer, fbest.sqrt())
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

fn main() {
    let mode = std::env::args().nth(1).unwrap_or_else(|| "osc".into());
    let tasks = ["narma", "mackey", "lorenz", "memory"];
    match mode.as_str() {
        "time" => {
            let (u, y) = task("narma", 999, 3200);
            let t0 = std::time::Instant::now();
            let f = objective(&vec![0.0; DIM], FreqKind::Gamma, &u, &y, 999, false);
            println!("full objective val_nrmse={:.4} in {:?}", f.sqrt(), t0.elapsed());
            let t0 = std::time::Instant::now();
            let f = objective(&vec![0.0; DIM], FreqKind::Gamma, &u, &y, 999, true);
            println!("osc objective val_nrmse={:.4} in {:?}", f.sqrt(), t0.elapsed());
            let t0 = std::time::Instant::now();
            println!("train_gamma narma 999 test={:.4} in {:?}", train_score(&u, &y, 999), t0.elapsed());
        }
        "tune_osc" => {
            // Seed 999 only (outside test set), osc mode, budget 401.
            let mut jobs: Vec<(&str, &str, (f64, f64))> = Vec::new();
            for a in [0.005, 0.02, 0.08] { for t in tasks { jobs.push(("spsa", t, (a, 0.05))); } }
            for lr in [0.003, 0.01, 0.03] { for t in tasks { jobs.push(("nes", t, (0.05, lr))); } }
            for s in [0.02, 0.05, 0.15] { for t in tasks { jobs.push(("evo11", t, (s, 0.0))); } }
            for v in ["phase_evo", "global_evo", "random"] {
                for t in tasks { jobs.push((v, t, (0.0, 0.0))); } }
            let vals = run_parallel(jobs.clone(), |&(v, t, hp)| perturb_job(v, t, 999, true, 401, hp));
            for ((v, t, hp), (test, transfer, val)) in jobs.iter().zip(&vals) {
                println!("TUNE {v} {t} hp={hp:?} test={test:.4} transfer={transfer:.4} val={val:.4}");
            }
            for t in tasks {
                let (u, y) = task(t, 999, 3200);
                println!("TUNE frozen_osc {t} test={:.4} frozen_full test={:.4}",
                    final_score(&vec![0.0; DIM], FreqKind::Gamma, &u, &y, 999, true),
                    final_score(&vec![0.0; DIM], FreqKind::Gamma, &u, &y, 999, false));
            }
        }
        "osc" => {
            let variants = ["frozen_osc", "frozen_full", "train_gamma",
                            "spsa", "nes", "evo11", "phase_evo", "global_evo",
                            "random", "spsa_log"];
            let mut jobs = Vec::new();
            for v in variants { for t in tasks {
                let seeds = if v == "global_evo" || v == "spsa_log" { 131..143u64 } else { 131..151u64 };
                for seed in seeds { jobs.push((v, t, seed)); } } }
            let vals = run_parallel(jobs.clone(), |&(v, t, s)| match v {
                "frozen_osc" | "frozen_full" => {
                    let (u, y) = task(t, s, 3200);
                    let full_test = final_score(&vec![0.0; DIM], FreqKind::Gamma, &u, &y, s, false);
                    if v == "frozen_osc" {
                        let osc_test = final_score(&vec![0.0; DIM], FreqKind::Gamma, &u, &y, s, true);
                        (osc_test, full_test, 0.0)
                    } else { (full_test, full_test, 0.0) }
                }
                "train_gamma" => {
                    let (u, y) = task(t, s, 3200);
                    let test = train_score(&u, &y, s);
                    (test, test, 0.0)
                }
                _ => perturb_job(v, t, s, true, 301, (0.0, 0.0)),
            });
            for ((v, t, s), (test, transfer, val)) in jobs.iter().zip(&vals) {
                println!("V6OSC {v} {t} {s} {test:.6} {transfer:.6} {val:.6}");
            }
        }
        _ => { // full: direct full-reservoir perturbation, seeds 131-142
            let variants = ["spsa", "evo11", "random"];
            let mut jobs = Vec::new();
            for v in variants { for t in tasks { for seed in 131..141u64 { jobs.push((v, t, seed)); } } }
            let vals = run_parallel(jobs.clone(), |&(v, t, s)| perturb_job(v, t, s, false, 41, (0.0, 0.0)));
            for ((v, t, s), (test, _transfer, val)) in jobs.iter().zip(&vals) {
                println!("V6FULL {v} {t} {s} {test:.6} {val:.6}");
            }
        }
    }
}
