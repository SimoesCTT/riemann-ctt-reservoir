//! Frozen ablation bench (Mas Boy question): 2x2 factorial
//! {single, ens4} x {fixed lambda, lambda-selected} plus a
//! bigger-single matched-compute arm. See PROTOCOL_ABLATION.md
//! (published before fresh seeds ran).
//! cargo run --release --example bench_ablation smoke
//! cargo run --release --example bench_ablation timing
//! cargo run --release --example bench_ablation run <task> <lo> <hi>
//! Output: ABL frozen <variant> <task> <seed> <test_nrmse> <lambda>
use riemann_ctt_reservoir::*;
use std::sync::atomic::{AtomicUsize, Ordering};

// Bigger-single config: chosen by smoke-seed (999, spent) timing
// calibration only, closest standalone fit+predict wall time to
// ens4_lamsel; accuracy of ladder configs was not inspected.
// Filled in after `timing` run, before protocol publication.
const BIG_N_OSC: usize = 128;
const BIG_GRID: usize = 8;
const BIG_SUBSTEPS: usize = 1;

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
fn base_cfg(seed: u64) -> Config {
    // Frozen theta=0 config, identical to bench_v11 cfg_from_theta(0).
    Config { seed, freq_kind: FreqKind::Gamma, mode: Mode::Full,
        freq_log_offsets: vec![0.0; 48], phase_offsets: Vec::new(),
        input_gain: 1.0, forcing_gain: 6.0, alpha: 0.3,
        field_weight: 1.0, q_factor: Some(5.0), ..Default::default() }
}
fn big_cfg(seed: u64) -> Config {
    let mut c = base_cfg(seed);
    c.n_osc = BIG_N_OSC;
    c.grid = BIG_GRID;
    c.substeps = BIG_SUBSTEPS;
    c.freq_log_offsets = vec![0.0; BIG_N_OSC];
    c
}

/// (fixed, lamsel) test predictions for one member + chosen lambda.
fn member_preds(cfg: Config, u: &[Vec<f64>], y: &[f64])
    -> (Vec<f64>, Vec<f64>, f64) {
    let feats = Reservoir::new(1, cfg).run(u, 200);
    let fixed = RidgeReadout::fit_fixed(&feats[..2000], &y[200..2200], 1e-3);
    let lamsel = RidgeReadout::fit(&feats[..2000], &y[200..2200]);
    (fixed.predict(&feats[2000..3000]), lamsel.predict(&feats[2000..3000]),
     lamsel.lambda)
}

/// Five ablation arms for one (task, seed), frozen theta=0.
fn variants(task_name: &str, seed: u64) -> Vec<(&'static str, f64, f64)> {
    let (u, y) = task(task_name, seed, 3200);
    let yt = &y[2200..3200];
    let mut sum_fixed = vec![0.0; 1000];
    let mut sum_lamsel = vec![0.0; 1000];
    let mut first = None;
    for k in 0..4u64 {
        let (pf, pl, lam) = member_preds(base_cfg(seed + 10000 * k), &u, &y);
        if k == 0 { first = Some((pf.clone(), pl.clone(), lam)); }
        for i in 0..1000 { sum_fixed[i] += pf[i] / 4.0; sum_lamsel[i] += pl[i] / 4.0; }
    }
    let (pf, pl, lam) = first.unwrap();
    // Bigger single: lambda-selected readout (matched to shipped
    // ens4_lamsel so the comparison is architecture, not readout).
    let (_bf, bl, blam) = member_preds(big_cfg(seed), &u, &y);
    vec![
        ("single_fixed", nrmse(&pf, yt), 1e-3),
        ("single_lamsel", nrmse(&pl, yt), lam),
        ("ens4_fixed", nrmse(&sum_fixed, yt), 1e-3),
        ("ens4_lamsel", nrmse(&sum_lamsel, yt), lam),
        ("bigger_lamsel", nrmse(&bl, yt), blam),
    ]
}

/// Standalone fit+predict wall time for one arm config on the
/// spent smoke seed 999 Lorenz series. Timing only: predictions
/// are computed and discarded, no accuracy is printed/inspected.
fn time_arm(cfg: Config, u: &[Vec<f64>], y: &[f64], lamsel: bool) -> (f64, usize) {
    let t0 = std::time::Instant::now();
    let mut r = Reservoir::new(1, cfg);
    let dim = r.feature_dim();
    let feats = r.run(u, 200);
    let readout = if lamsel {
        RidgeReadout::fit(&feats[..2000], &y[200..2200])
    } else {
        RidgeReadout::fit_fixed(&feats[..2000], &y[200..2200], 1e-3)
    };
    let pred = readout.predict(&feats[2000..3000]);
    std::hint::black_box(pred.iter().sum::<f64>());
    (t0.elapsed().as_secs_f64(), dim)
}

fn timing() {
    let (u, y) = task("lorenz", 999, 3200);
    // Warm-up (twiddle cache etc.), discarded.
    let _ = time_arm(base_cfg(999), &u, &y, false);
    let med = |mut v: Vec<f64>| { v.sort_by(|a, b| a.partial_cmp(b).unwrap()); v[v.len() / 2] };
    let reps = 3;
    let (mut sf, mut sl, mut ens) = (Vec::new(), Vec::new(), Vec::new());
    let mut ladder: Vec<((usize, usize, usize), Vec<f64>, usize)> =
        [(96, 6, 1), (128, 6, 1), (96, 7, 1), (128, 7, 1), (96, 8, 1), (128, 8, 1),
         (128, 9, 1), (128, 10, 1), (128, 6, 2), (128, 8, 2)]
            .iter().map(|&c| (c, Vec::new(), 0)).collect();
    let mut dim = 0;
    for _ in 0..reps {
        let (t, d) = time_arm(base_cfg(999), &u, &y, false); sf.push(t); dim = d;
        sl.push(time_arm(base_cfg(999), &u, &y, true).0);
        ens.push((0..4u64).map(|k| time_arm(base_cfg(999 + 10000 * k), &u, &y, true).0).sum());
        for ((n_osc, grid, sub), ts, d) in ladder.iter_mut() {
            let mut c = base_cfg(999);
            c.n_osc = *n_osc; c.grid = *grid; c.substeps = *sub;
            c.freq_log_offsets = vec![0.0; *n_osc];
            let (t, dd) = time_arm(c, &u, &y, true);
            ts.push(t); *d = dd;
        }
    }
    println!("TIMING single_fixed dim={dim} median_secs={:.3}", med(sf));
    println!("TIMING single_lamsel dim={dim} median_secs={:.3}", med(sl));
    let t_ens = med(ens);
    println!("TIMING ens4_lamsel dim={dim}x4 median_secs={t_ens:.3}");
    for ((n_osc, grid, sub), ts, d) in ladder {
        let t = med(ts);
        println!("TIMING bigger_lamsel n_osc={n_osc} grid={grid} substeps={sub} dim={d} median_secs={t:.3} ratio_vs_ens={:.3}",
                 t / t_ens);
    }
}

fn run_parallel(task_name: String, lo: u64, hi: u64) {
    let seeds: Vec<u64> = (lo..hi).collect();
    let t0 = std::time::Instant::now();
    let idx = AtomicUsize::new(0);
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::scope(|sc| {
        for _ in 0..4 {
            let tx = tx.clone(); let idx = &idx; let seeds = &seeds;
            let task_name = &task_name;
            sc.spawn(move || loop {
                let i = idx.fetch_add(1, Ordering::SeqCst);
                if i >= seeds.len() { break; }
                let s = seeds[i];
                let _ = tx.send((s, variants(task_name, s)));
            });
        }
        drop(tx);
        use std::io::Write;
        let mut rows: Vec<(u64, Vec<(&'static str, f64, f64)>)> = rx.into_iter().collect();
        rows.sort_by_key(|(s, _)| *s);
        for (s, vs) in rows {
            for (v, test, lam) in vs {
                println!("ABL frozen {v} {task_name} {s} {test:.6} {lam:.6}");
            }
        }
        let _ = std::io::stdout().flush();
    });
    eprintln!("frozen {task_name} {lo}..{hi} wall {:?}", t0.elapsed());
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(|s| s.as_str()).unwrap_or("smoke") {
        "smoke" => {
            // Seed 999 only: identity vs bench_v11 single_fixed
            // Lorenz 0.638089; other arms printed for plumbing only
            // (spent seed, no design decisions from accuracy).
            for (v, test, lam) in variants("lorenz", 999) {
                println!("SMOKE lorenz999 {v} test={test:.6} lambda={lam:.6}");
            }
            println!("SMOKE big n_osc={BIG_N_OSC} grid={BIG_GRID} substeps={BIG_SUBSTEPS}");
        }
        "timing" => timing(),
        "run" => {
            let (t, lo, hi) = (args[2].clone(),
                args[3].parse().unwrap(), args[4].parse().unwrap());
            run_parallel(t, lo, hi);
        }
        _ => panic!("mode must be smoke|timing|run"),
    }
}
