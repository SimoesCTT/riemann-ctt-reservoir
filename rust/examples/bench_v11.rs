//! V11 bench: readout-side variance reduction (lambda selection,
//! 4-seed reservoir ensemble). See PROTOCOL_V11.md (pre-registered
//! before test seeds). Stage A frozen, Stage B evo11 theta.
//! cargo run --release --example bench_v11 smoke
//! cargo run --release --example bench_v11 run  <task> <lo> <hi>
//! cargo run --release --example bench_v11 evo  <task> <lo> <hi>
//! Output: V11 stage variant task seed test lambda
use riemann_ctt_reservoir::*;
use std::sync::atomic::{AtomicUsize, Ordering};

const DIM: usize = 53;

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
fn bounds() -> Vec<f64> { let mut b = vec![0.7; 48]; b.extend(vec![1.0; 5]); b }
fn cfg_from_theta(theta: &[f64], seed: u64) -> Config {
    Config { seed, freq_kind: FreqKind::Gamma, mode: Mode::Full,
        freq_log_offsets: theta[0..48].to_vec(), phase_offsets: Vec::new(),
        input_gain: theta[48].exp(), forcing_gain: 6.0 * theta[49].exp(),
        alpha: 0.3 * theta[50].exp(), field_weight: theta[51].exp(),
        q_factor: Some(5.0 * theta[52].exp()), ..Default::default() }
}

/// Test predictions for one reservoir member; returns (fixed, lamsel)
/// prediction vectors and the lambda lamsel chose.
fn member_preds(theta: &[f64], u: &[Vec<f64>], y: &[f64], seed: u64)
    -> (Vec<f64>, Vec<f64>, f64) {
    let feats = Reservoir::new(1, cfg_from_theta(theta, seed)).run(u, 200);
    let fixed = RidgeReadout::fit_fixed(&feats[..2000], &y[200..2200], 1e-3);
    let lamsel = RidgeReadout::fit(&feats[..2000], &y[200..2200]);
    (fixed.predict(&feats[2000..3000]), lamsel.predict(&feats[2000..3000]),
     lamsel.lambda)
}

/// All four variants for one (task, seed, theta).
/// Returns [(variant, test_nrmse, lambda)] ; lambda = member-1
/// chosen lambda for lamsel variants, 1e-3 for fixed.
fn variants(theta: &[f64], task_name: &str, seed: u64)
    -> Vec<(&'static str, f64, f64)> {
    let (u, y) = task(task_name, seed, 3200);
    let yt = &y[2200..3200];
    let mut sum_fixed = vec![0.0; 1000];
    let mut sum_lamsel = vec![0.0; 1000];
    let mut all_fixed: Vec<Vec<f64>> = Vec::new();
    let mut all_lamsel: Vec<Vec<f64>> = Vec::new();
    let mut first = None;
    for k in 0..4u64 {
        let (pf, pl, lam) = member_preds(theta, &u, &y, seed + 10000 * k);
        if k == 0 { first = Some((pf.clone(), pl.clone(), lam)); }
        for i in 0..1000 { sum_fixed[i] += pf[i] / 4.0; sum_lamsel[i] += pl[i] / 4.0; }
        all_fixed.push(pf); all_lamsel.push(pl);
    }
    let median4 = |all: &[Vec<f64>]| -> Vec<f64> {
        (0..1000).map(|i| {
            let mut v = [all[0][i], all[1][i], all[2][i], all[3][i]];
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            0.5 * (v[1] + v[2])
        }).collect()
    };
    let (pf, pl, lam) = first.unwrap();
    vec![
        ("single_fixed", nrmse(&pf, yt), 1e-3),
        ("lamsel", nrmse(&pl, yt), lam),
        ("ens4", nrmse(&sum_fixed, yt), 1e-3),
        ("ens4_lamsel", nrmse(&sum_lamsel, yt), lam),
        ("ens4_median", nrmse(&median4(&all_fixed), yt), 1e-3),
        ("ens4_lamsel_median", nrmse(&median4(&all_lamsel), yt), lam),
    ]
}

/// V7-V10 single-segment objective (Stage B theta learning only).
fn objective_single(theta: &[f64], u: &[Vec<f64>], y: &[f64], seed: u64) -> f64 {
    let feats = Reservoir::new(1, cfg_from_theta(theta, seed)).run(&u[..2200], 200);
    let xs: Vec<Vec<f64>> = feats[..1500].iter().step_by(2).cloned().collect();
    let ys: Vec<f64> = y[200..1700].iter().step_by(2).cloned().collect();
    let pred = RidgeReadout::fit_fixed(&xs, &ys, 1e-3).predict(&feats[1500..2000]);
    let m = y[200..1700].iter().sum::<f64>() / 1500.0;
    let v = y[200..1700].iter().map(|t| (t - m).powi(2)).sum::<f64>() / 1500.0;
    let mse = pred.iter().zip(&y[1700..2200])
        .map(|(p, t)| (p - t).powi(2)).sum::<f64>() / 500.0;
    let s = mse / v;
    if s.is_finite() { s } else { 1e6 }
}

fn run_parallel<F>(stage: &'static str, task_name: String, lo: u64, hi: u64, f: F)
where F: Fn(&str, u64) -> Vec<(&'static str, f64, f64)> + Sync {
    let seeds: Vec<u64> = (lo..hi).collect();
    let t0 = std::time::Instant::now();
    let idx = AtomicUsize::new(0);
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::scope(|sc| {
        for _ in 0..4 {
            let tx = tx.clone(); let idx = &idx; let seeds = &seeds;
            let task_name = &task_name; let f = &f;
            sc.spawn(move || loop {
                let i = idx.fetch_add(1, Ordering::SeqCst);
                if i >= seeds.len() { break; }
                let s = seeds[i];
                let _ = tx.send((s, f(task_name, s)));
            });
        }
        drop(tx);
        use std::io::Write;
        for (s, rows) in rx {
            for (v, test, lam) in rows {
                println!("V11 {stage} {v} {task_name} {s} {test:.6} {lam:.6}");
            }
            let _ = std::io::stdout().flush();
        }
    });
    eprintln!("{stage} {task_name} {lo}..{hi} wall {:?}", t0.elapsed());
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).map(|s| s.as_str()).unwrap_or("smoke");
    match mode {
        "smoke" => {
            // Seed 999 only: identity + timing, no tuning.
            let zero = vec![0.0; DIM];
            for t in ["lorenz", "narma"] {
                let t0 = std::time::Instant::now();
                for (v, test, lam) in variants(&zero, t, 999) {
                    println!("SMOKE {t}999 {v} test={test:.6} lambda={lam:.6}");
                }
                eprintln!("smoke {t} wall {:?}", t0.elapsed());
            }
            // Identity: single_fixed == V10 frozen final_score path.
            let (u, y) = task("lorenz", 999, 3200);
            let feats = Reservoir::new(1, cfg_from_theta(&zero, 999)).run(&u, 200);
            println!("SMOKE feature_dim={}", feats[0].len());
            let r = RidgeReadout::fit_fixed(&feats[..2000], &y[200..2200], 1e-3);
            println!("SMOKE identity single_fixed={:.6}",
                     nrmse(&r.predict(&feats[2000..3000]), &y[2200..3200]));
        }
        "run" => {
            let (t, lo, hi) = (args[2].clone(),
                args[3].parse().unwrap(), args[4].parse().unwrap());
            run_parallel("frozen", t, lo, hi,
                |tn, s| variants(&vec![0.0; DIM], tn, s));
        }
        "evo" => {
            let (t, lo, hi) = (args[2].clone(),
                args[3].parse().unwrap(), args[4].parse().unwrap());
            run_parallel("evo", t, lo, hi, |tn, s| {
                let (u, y) = task(tn, s, 3200);
                let mut obj = |th: &[f64]| objective_single(th, &u, &y, s);
                let (theta, _f, _used) = perturb_evo11(
                    &mut obj, DIM, 121, 0.15, s * 1000 + 101,
                    &bounds(), &vec![true; DIM]);
                variants(&theta, tn, s)
            });
        }
        _ => panic!("mode must be smoke|run|evo"),
    }
}
