//! V7 bench: larger direct full-reservoir Phase B (121 evals), CMA-ES
//! vs (1+1)-ES vs random, theta = 48 log-frequency offsets + 5 global
//! log-scales (phase offsets dropped per Americo / V6 null result).
//! cargo run --release --example bench_v7 [time|tune_cma|full|dump]
//! Splits identical to V6: washout 200, train 1500, validation 500,
//! test 1000. Fresh seeds 151-160. See PROTOCOL_V7.md.
use riemann_ctt_reservoir::*;
use std::sync::atomic::{AtomicUsize, Ordering};

const DIM: usize = 53; // 48 log-freq + 5 global log-scales, NO phase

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
    b.extend(vec![1.0; 5]);
    if osc { b[49] = 0.0; b[50] = 0.0; b[51] = 0.0; } // forcing/alpha/field inert
    b
}
fn cfg_from_theta(theta: &[f64], seed: u64, osc: bool) -> Config {
    Config { seed, freq_kind: FreqKind::Gamma,
        mode: if osc { Mode::OscOnly } else { Mode::Full },
        freq_log_offsets: theta[0..48].to_vec(),
        phase_offsets: Vec::new(), // phase dropped in V7
        input_gain: theta[48].exp(),
        forcing_gain: 6.0 * theta[49].exp(),
        alpha: 0.3 * theta[50].exp(),
        field_weight: theta[51].exp(),
        q_factor: Some(5.0 * theta[52].exp()),
        ..Default::default() }
}
fn objective(theta: &[f64], u: &[Vec<f64>], y: &[f64], seed: u64, osc: bool) -> f64 {
    let feats = Reservoir::new(1, cfg_from_theta(theta, seed, osc)).run(&u[..2200], 200);
    let xs: Vec<Vec<f64>> = feats[..1500].iter().step_by(2).cloned().collect();
    let ys: Vec<f64> = y[200..1700].iter().step_by(2).cloned().collect();
    let readout = RidgeReadout::fit_fixed(&xs, &ys, 1e-3);
    let pred = readout.predict(&feats[1500..2000]);
    let mse = pred.iter().zip(&y[1700..2200]).map(|(p, t)| (p - t).powi(2)).sum::<f64>() / 500.0;
    let ym = y[200..1700].iter().sum::<f64>() / 1500.0;
    let var = y[200..1700].iter().map(|v| (v - ym).powi(2)).sum::<f64>() / 1500.0;
    mse / var
}
fn final_score(theta: &[f64], u: &[Vec<f64>], y: &[f64], seed: u64, osc: bool) -> f64 {
    let feats = Reservoir::new(1, cfg_from_theta(theta, seed, osc)).run(u, 200);
    let readout = RidgeReadout::fit_fixed(&feats[..2000], &y[200..2200], 1e-3);
    nrmse(&readout.predict(&feats[2000..3000]), &y[2200..3200])
}

const EVO_SIGMA: f64 = 0.15; // V6 seed-999 tuned
const CMA_SIGMA: f64 = 0.20; // seed-999 osc tuning, see PROTOCOL_V7 amendment

/// Returns (test NRMSE, val NRMSE, evals used).
fn job(variant: &str, task_name: &str, seed: u64, osc: bool, budget: usize,
       cma_sigma: f64) -> (f64, f64, usize) {
    let (u, y) = task(task_name, seed, 3200);
    let b = bounds(osc);
    let oseed = seed * 1000 + variant.len() as u64 * 17 + 3;
    let zero = vec![0.0; DIM];
    if variant == "frozen_full" {
        let val = objective(&zero, &u, &y, seed, false).sqrt();
        return (final_score(&zero, &u, &y, seed, false), val, 1);
    }
    let mut obj = |t: &[f64]| objective(t, &u, &y, seed, osc);
    let (theta, fbest, used) = match variant {
        "evo11" => perturb_evo11(&mut obj, DIM, budget, EVO_SIGMA, oseed, &b,
                                 &vec![true; DIM]),
        "cma" => perturb_cma(&mut obj, DIM, budget, cma_sigma, oseed, &b),
        _ => { // random control, matched scales, theta=0 first
            let mut rng = Rng::new(oseed);
            let (mut bt, mut bf) = (zero.clone(), obj(&zero));
            for _ in 1..budget {
                let t: Vec<f64> = (0..DIM).map(|i| {
                    let s = if i < 48 { 0.2 } else { 0.3 };
                    (rng.normal() * s).clamp(-b[i], b[i])
                }).collect();
                let f = obj(&t);
                if f < bf { bf = f; bt = t; }
            }
            (bt, bf, budget)
        }
    };
    (final_score(&theta, &u, &y, seed, osc), fbest.sqrt(), used)
}

fn run_parallel<T: Send + Sync, R: Send>(jobs: Vec<T>, f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let idx = AtomicUsize::new(0);
    let out: Vec<std::sync::Mutex<Option<R>>> =
        jobs.iter().map(|_| std::sync::Mutex::new(None)).collect();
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
    let mode = std::env::args().nth(1).unwrap_or_else(|| "full".into());
    let tasks = ["narma", "mackey", "lorenz", "memory"];
    match mode.as_str() {
        "time" => {
            let (u, y) = task("narma", 999, 3200);
            let t0 = std::time::Instant::now();
            let f = objective(&vec![0.0; DIM], &u, &y, 999, false);
            println!("full objective val_nrmse={:.4} in {:?}", f.sqrt(), t0.elapsed());
        }
        "tune_cma" => {
            // Seed 999 only, osc proxy, budget 301, sigma grid.
            let mut jobs = Vec::new();
            for sigma in [0.05, 0.10, 0.20] {
                for t in tasks { jobs.push((sigma, t)); }
            }
            let vals = run_parallel(jobs.clone(),
                |&(sigma, t)| job("cma", t, 999, true, 301, sigma));
            for ((sigma, t), (test, val, used)) in jobs.iter().zip(&vals) {
                println!("TUNE cma sigma={sigma} {t} osc_test={test:.4} val={val:.4} used={used}");
            }
            for t in tasks {
                let (u, y) = task(t, 999, 3200);
                println!("TUNE frozen_osc {t} test={:.4}",
                    final_score(&vec![0.0; DIM], &u, &y, 999, true));
            }
        }
        "dump" => {
            // Series for LSTM/GRU baselines: seed 999 (tuning) + 151-160.
            for seed in std::iter::once(999).chain(151..161) {
                for t in tasks {
                    let (u, y) = task(t, seed, 3200);
                    for i in 0..3200 {
                        println!("{t} {seed} {i} {:.10} {:.10}", u[i][0], y[i]);
                    }
                }
            }
        }
        _ => { // full: direct full-reservoir, budget 121, seeds 151-160
            // optional arg2 = single variant; results stream + flush
            // as each job finishes (restart-safe partial output).
            let only = std::env::args().nth(2);
            let variants = ["frozen_full", "evo11", "cma", "random"];
            let mut jobs = Vec::new();
            for v in variants {
                if let Some(o) = &only { if o != v { continue; } }
                for t in tasks { for seed in 151..161u64 {
                    jobs.push((v, t, seed));
                }}
            }
            let t0 = std::time::Instant::now();
            let idx = AtomicUsize::new(0);
            let (tx, rx) = std::sync::mpsc::channel();
            std::thread::scope(|sc| {
                for _ in 0..4 {
                    let tx = tx.clone();
                    let idx = &idx; let jobs = &jobs;
                    sc.spawn(move || loop {
                        let i = idx.fetch_add(1, Ordering::SeqCst);
                        if i >= jobs.len() { break; }
                        let (v, t, s) = jobs[i];
                        let r = job(v, t, s, false, 121, CMA_SIGMA);
                        let _ = tx.send((v, t, s, r));
                    });
                }
                drop(tx);
                use std::io::Write;
                for (v, t, s, (test, val, used)) in rx {
                    println!("V7FULL {v} {t} {s} {test:.6} {val:.6} {used}");
                    let _ = std::io::stdout().flush();
                }
            });
            eprintln!("full bench wall {:?}", t0.elapsed());
        }
    }
}
