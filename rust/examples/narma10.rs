//! NARMA-10 benchmark: gamma vs log vs random_log vs shuffled.
//! Run: cargo run --release --example narma10
use riemann_ctt_reservoir::*;

fn narma(seed: u64, t: usize) -> (Vec<Vec<f64>>, Vec<f64>) {
    let mut rng = Rng::new(seed + 12345);
    let u: Vec<f64> = (0..t).map(|_| rng.uniform() * 0.5).collect();
    let mut y = vec![0.0; t];
    for i in 10..t {
        let s: f64 = y[i - 10..i].iter().sum();
        y[i] = 0.3 * y[i - 1] + 0.05 * y[i - 1] * s + 1.5 * u[i - 10] * u[i - 1] + 0.1;
    }
    (u.iter().map(|&x| vec![x]).collect(), y)
}

fn main() {
    for (name, kind) in [("gamma", FreqKind::Gamma), ("log", FreqKind::Log),
                         ("random_log", FreqKind::RandomLog), ("shuffled", FreqKind::Shuffled)] {
        let mut scores = Vec::new();
        for seed in 10..15u64 {
            let (u, y) = narma(seed, 3000);
            let mut m = Reservoir::new(1, Config { freq_kind: kind, seed, ..Default::default() });
            let feats = m.run(&u, 200);
            let (xtr, ytr) = (&feats[..1800], &y[200..2000]);
            let readout = RidgeReadout::fit(xtr, ytr);
            let pred = readout.predict(&feats[1800..]);
            let yt = &y[2000..];
            let mean = yt.iter().sum::<f64>() / yt.len() as f64;
            let std = (yt.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / yt.len() as f64).sqrt();
            let rmse = (pred.iter().zip(yt).map(|(p, t)| (p - t).powi(2)).sum::<f64>() / yt.len() as f64).sqrt();
            scores.push(rmse / std);
        }
        println!("{name:12} NARMA-10 NRMSE mean {:.4}  per-seed {:?}", 
                 scores.iter().sum::<f64>() / scores.len() as f64,
                 scores.iter().map(|s| format!("{s:.3}")).collect::<Vec<_>>());
    }
    println!("Python v2 reference (10 fresh seeds): gamma 0.2376, log 0.3043, random_log 0.3131, shuffled 0.2132, ESN 0.3694");
}
