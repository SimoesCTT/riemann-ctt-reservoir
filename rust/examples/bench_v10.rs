//! V10 bench: rolling-origin validation for Lorenz stability.
//! Reuses V7 harness exactly (theta 53 dims, splits, budget 121,
//! final train+val ridge refit); only the perturbation objective
//! changes. See PROTOCOL_V10.md (pre-registered before test seeds).
//! cargo run --release --example bench_v10 smoke
//! cargo run --release --example bench_v10 run <task> <variant>...
//! Variants: frozen evo11 cma evo_ro cma_ro (ms5/cv4 kept)
//! Seeds per PROTOCOL_V9. Output: V10 variant task seed test plain_val pen_sqrt used
use riemann_ctt_reservoir::*;
use std::sync::atomic::{AtomicUsize, Ordering};

const DIM: usize = 53; // 48 log-freq + 5 global log-scales, NO phase
const LAMBDA: f64 = 0.5; // worst-segment penalty weight, fixed a priori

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
fn bounds() -> Vec<f64> {
    let mut b = vec![0.7; 48];
    b.extend(vec![1.0; 5]);
    b
}
fn cfg_from_theta(theta: &[f64], seed: u64) -> Config {
    Config { seed, freq_kind: FreqKind::Gamma,
        mode: Mode::Full,
        freq_log_offsets: theta[0..48].to_vec(),
        phase_offsets: Vec::new(), // phase dropped in V7, stays dropped
        input_gain: theta[48].exp(),
        forcing_gain: 6.0 * theta[49].exp(),
        alpha: 0.3 * theta[50].exp(),
        field_weight: theta[51].exp(),
        q_factor: Some(5.0 * theta[52].exp()),
        ..Default::default() }
}

#[derive(Clone, Copy, PartialEq)]
enum ObjMode { Single, Ms5, Cv4, Ro }

fn var_of(y: &[f64]) -> f64 {
    let m = y.iter().sum::<f64>() / y.len() as f64;
    y.iter().map(|v| (v - m).powi(2)).sum::<f64>() / y.len() as f64
}

/// Ridge readout trained on feats[train_ranges] (stride-2 within each
/// range), MSE on feats[val_range]; feats[i] pairs with y[i+200].
fn block_mse(feats: &[Vec<f64>], y: &[f64],
             train_ranges: &[(usize, usize)], val: (usize, usize)) -> f64 {
    let mut xs: Vec<Vec<f64>> = Vec::new();
    let mut ys: Vec<f64> = Vec::new();
    for &(a, b) in train_ranges {
        let mut i = a;
        while i < b { xs.push(feats[i].clone()); ys.push(y[i + 200]); i += 2; }
    }
    let readout = RidgeReadout::fit_fixed(&xs, &ys, 1e-3);
    let pred = readout.predict(&feats[val.0..val.1]);
    pred.iter().zip(&y[val.0 + 200..val.1 + 200])
        .map(|(p, t)| (p - t).powi(2)).sum::<f64>() / (val.1 - val.0) as f64
}

/// Returns (penalised objective, mean segment score, worst segment
/// score). Scores are MSE/variance (NRMSE^2 units), as V7.
fn objective_parts(theta: &[f64], u: &[Vec<f64>], y: &[f64], seed: u64,
                   mode: ObjMode) -> (f64, f64, f64) {
    let feats = Reservoir::new(1, cfg_from_theta(theta, seed)).run(&u[..2200], 200);
    let segs: Vec<f64> = match mode {
        ObjMode::Single => {
            vec![block_mse(&feats, y, &[(0, 1500)], (1500, 2000)) / var_of(&y[200..1700])]
        }
        ObjMode::Ms5 => {
            // One readout (B1-B3), B4 in 5 contiguous segments of 100.
            // Mean of segments == V7 single objective exactly.
            let v = var_of(&y[200..1700]);
            let xs: Vec<Vec<f64>> = feats[..1500].iter().step_by(2).cloned().collect();
            let ys: Vec<f64> = y[200..1700].iter().step_by(2).cloned().collect();
            let pred = RidgeReadout::fit_fixed(&xs, &ys, 1e-3)
                .predict(&feats[1500..2000]);
            (0..5).map(|k| {
                pred[100 * k..100 * k + 100].iter()
                    .zip(&y[1700 + 100 * k..1800 + 100 * k])
                    .map(|(p, t)| (p - t).powi(2)).sum::<f64>() / 100.0 / v
            }).collect()
        }
        ObjMode::Cv4 => {
            // 4-fold blocked CV over B1..B4, common denominator.
            let v = var_of(&y[200..2200]);
            (0..4).map(|k| {
                let train: Vec<(usize, usize)> = (0..4).filter(|&j| j != k)
                    .map(|j| (500 * j, 500 * j + 500)).collect();
                block_mse(&feats, y, &train, (500 * k, 500 * k + 500)) / v
            }).collect()
        }
        ObjMode::Ro => {
            // Rolling-origin: expanding window, forward-only folds.
            let v = var_of(&y[200..2200]);
            (1..4).map(|k| {
                block_mse(&feats, y, &[(0, 500 * k)], (500 * k, 500 * k + 500)) / v
            }).collect()
        }
    };
    if segs.iter().any(|s| !s.is_finite()) {
        return (1e6, f64::NAN, f64::NAN); // stability guard, PROTOCOL_V10
    }
    let mean = segs.iter().sum::<f64>() / segs.len() as f64;
    let worst = segs.iter().cloned().fold(f64::MIN, f64::max);
    match mode {
        ObjMode::Single => (mean, mean, worst),
        _ => (mean + LAMBDA * worst, mean, worst),
    }
}
fn objective(theta: &[f64], u: &[Vec<f64>], y: &[f64], seed: u64, mode: ObjMode) -> f64 {
    objective_parts(theta, u, y, seed, mode).0
}
fn final_score(theta: &[f64], u: &[Vec<f64>], y: &[f64], seed: u64) -> f64 {
    let feats = Reservoir::new(1, cfg_from_theta(theta, seed)).run(u, 200);
    let readout = RidgeReadout::fit_fixed(&feats[..2000], &y[200..2200], 1e-3);
    nrmse(&readout.predict(&feats[2000..3000]), &y[2200..3200])
}

const EVO_SIGMA: f64 = 0.15; // V6 seed-999 tuned, frozen in V7
const CMA_SIGMA: f64 = 0.20; // V7 seed-999 tuned, frozen

/// Returns (test NRMSE, plain V7 val NRMSE, penalised obj sqrt, used).
fn job(variant: &str, task_name: &str, seed: u64, budget: usize)
       -> (f64, f64, f64, usize) {
    let (u, y) = task(task_name, seed, 3200);
    let b = bounds();
    let zero = vec![0.0; DIM];
    if variant == "frozen" {
        let val = objective(&zero, &u, &y, seed, ObjMode::Single).sqrt();
        return (final_score(&zero, &u, &y, seed), val, val, 1);
    }
    let (is_evo, mode) = match variant {
        "evo11" => (true, ObjMode::Single),
        "cma" => (false, ObjMode::Single),
        "evo_ms5" => (true, ObjMode::Ms5),
        "cma_ms5" => (false, ObjMode::Ms5),
        "evo_cv4" => (true, ObjMode::Cv4),
        "evo_ro" => (true, ObjMode::Ro),
        "cma_ro" => (false, ObjMode::Ro),
        "cma_cv4" => (false, ObjMode::Cv4),
        _ => panic!("unknown variant {variant}"),
    };
    // Common random numbers: RNG stream depends on optimiser+seed only.
    let oseed = seed * 1000 + if is_evo { 101 } else { 202 };
    let mut obj = |t: &[f64]| objective(t, &u, &y, seed, mode);
    let (theta, fbest, used) = if is_evo {
        perturb_evo11(&mut obj, DIM, budget, EVO_SIGMA, oseed, &b, &vec![true; DIM])
    } else {
        perturb_cma(&mut obj, DIM, budget, CMA_SIGMA, oseed, &b)
    };
    // Reporting only, post-selection: plain V7 validation at theta.
    let plain_val = objective(&theta, &u, &y, seed, ObjMode::Single).sqrt();
    (final_score(&theta, &u, &y, seed), plain_val, fbest.sqrt(), used)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).map(|s| s.as_str()).unwrap_or("smoke");
    match mode {
        "smoke" => {
            // Seed 999 only: identity checks + timing, no tuning.
            for t in ["narma", "lorenz"] {
                let (u, y) = task(t, 999, 3200);
                for (name, m) in [("single", ObjMode::Single),
                                  ("ms5", ObjMode::Ms5), ("cv4", ObjMode::Cv4), ("ro", ObjMode::Ro)] {
                    let t0 = std::time::Instant::now();
                    let (pen, mean, worst) =
                        objective_parts(&vec![0.0; DIM], &u, &y, 999, m);
                    println!("SMOKE {t} {name} pen={pen:.6} mean={mean:.6} \
                              worst={worst:.6} sqrt_pen={:.4} in {:?}",
                             pen.sqrt(), t0.elapsed());
                }
            }
            for v in ["evo11", "evo_ro"] {
                let (test, val, pen, used) = job(v, "lorenz", 999, 6);
                println!("SMOKE job {v} lorenz999 budget6 test={test:.4} \
                          plain_val={val:.4} pen_sqrt={pen:.4} used={used}");
            }
            let (test, val, pen, used) = job("cma_ro", "lorenz", 999, 16);
            println!("SMOKE job cma_ro lorenz999 budget16 test={test:.4} \
                      plain_val={val:.4} pen_sqrt={pen:.4} used={used}");
        }
        "run" => {
            // run <task> <seed_lo> <seed_hi_excl> <variant>... ; budget 121.
            let task_name = args[2].clone();
            let lo: u64 = args[3].parse().unwrap();
            let hi: u64 = args[4].parse().unwrap();
            let variants: Vec<String> = args[5..].to_vec();
            let mut jobs: Vec<(String, u64)> = Vec::new();
            for v in &variants { for seed in lo..hi {
                jobs.push((v.clone(), seed));
            }}
            let t0 = std::time::Instant::now();
            let idx = AtomicUsize::new(0);
            let (tx, rx) = std::sync::mpsc::channel();
            std::thread::scope(|sc| {
                for _ in 0..4 {
                    let tx = tx.clone();
                    let idx = &idx; let jobs = &jobs; let task_name = &task_name;
                    sc.spawn(move || loop {
                        let i = idx.fetch_add(1, Ordering::SeqCst);
                        if i >= jobs.len() { break; }
                        let (v, s) = &jobs[i];
                        let r = job(v, task_name, *s, 121);
                        let _ = tx.send((v.clone(), *s, r));
                    });
                }
                drop(tx);
                use std::io::Write;
                for (v, s, (test, val, pen, used)) in rx {
                    println!("V10 {v} {task_name} {s} {test:.6} {val:.6} {pen:.6} {used}");
                    let _ = std::io::stdout().flush();
                }
            });
            eprintln!("run {task_name} {variants:?} wall {:?}", t0.elapsed());
        }
        _ => panic!("mode must be smoke|run"),
    }
}
