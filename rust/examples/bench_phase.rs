//! Phase-coefficient weightless readout head vs ridge baselines.
//! Protocol: PROTOCOL_PHASE_WEIGHTLESS.md (pre-registered).
//! cargo run --release --example bench_phase smoke   (seed 999 only)
//! cargo run --release --example bench_phase run     (seeds 233-242)
//! Output: PW variant task seed test_nrmse train_nrmse
use riemann_ctt_reservoir::*;
use std::f64::consts::PI;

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
fn mse_of(pred: &[f64], yt: &[f64]) -> f64 {
    pred.iter().zip(yt).map(|(p, t)| (p - t).powi(2)).sum::<f64>() / yt.len() as f64
}

/// OLS y ~ bias + s*g. Returns (s, bias, mse).
fn ols(g: &[f64], y: &[f64]) -> (f64, f64, f64) {
    let n = g.len() as f64;
    let gm = g.iter().sum::<f64>() / n;
    let ym = y.iter().sum::<f64>() / n;
    let var: f64 = g.iter().map(|v| (v - gm).powi(2)).sum();
    let cov: f64 = g.iter().zip(y).map(|(v, t)| (v - gm) * (t - ym)).sum();
    let s = if var > 0.0 { cov / var } else { 0.0 };
    let bias = ym - s * gm;
    let mse = g.iter().zip(y).map(|(v, t)| (bias + s * v - t).powi(2)).sum::<f64>() / n;
    (s, bias, mse)
}

/// Complex pairs per row: pairs[t][k] = (a, b). Head:
/// yhat = bias + (s/sqrt(K)) sum_k (cos phi_k * a + sin phi_k * b).
fn g_of(pairs: &[Vec<(f64, f64)>], phi: &[f64]) -> Vec<f64> {
    let k = phi.len() as f64;
    pairs.iter().map(|row| row.iter().zip(phi)
        .map(|(&(a, b), &p)| p.cos() * a + p.sin() * b).sum::<f64>() / k.sqrt()).collect()
}
fn predict_phase(pairs: &[Vec<(f64, f64)>], phi: &[f64], s: f64, bias: f64) -> Vec<f64> {
    g_of(pairs, phi).iter().map(|g| bias + s * g).collect()
}

/// Exact alternating coordinate descent over phases; best of inits by
/// train MSE. Returns (phi, s, bias, train_mse).
fn fit_phase(pairs: &[Vec<(f64, f64)>], y: &[f64], inits: &[Vec<f64>])
    -> (Vec<f64>, f64, f64, f64) {
    let kk = pairs[0].len();
    let sqk = (kk as f64).sqrt();
    let mut best: Option<(Vec<f64>, f64, f64, f64)> = None;
    for init in inits {
        let mut phi = init.clone();
        let mut g = g_of(pairs, &phi);
        let (mut s, mut bias, mut mse) = ols(&g, y);
        for _ in 0..100 {
            let prev = mse;
            for k in 0..kk {
                let (c, d) = (phi[k].cos(), phi[k].sin());
                let (mut a_sum, mut b_sum) = (0.0, 0.0);
                for t in 0..y.len() {
                    let (a, b) = pairs[t][k];
                    // residual excluding oscillator k's contribution
                    let r = y[t] - bias - s * g[t] + s * (c * a + d * b) / sqk;
                    a_sum += r * a; b_sum += r * b;
                }
                let (va, vb) = (s * a_sum, s * b_sum);
                let norm = va.hypot(vb);
                if norm > 0.0 {
                    let (nc, nd) = (va / norm, vb / norm);
                    for t in 0..y.len() {
                        let (a, b) = pairs[t][k];
                        g[t] += ((nc - c) * a + (nd - d) * b) / sqk;
                    }
                    phi[k] = nd.atan2(nc);
                }
            }
            let (s2, b2, m2) = ols(&g, y);
            s = s2; bias = b2; mse = m2;
            if prev - mse <= 1e-12 * prev.max(1e-300) { break; }
        }
        if best.as_ref().map_or(true, |b| mse < b.3) { best = Some((phi, s, bias, mse)); }
    }
    best.unwrap()
}


/// Column-major pairs: cols[k][t]. Same coordinate descent as fit_phase
/// but over a selected subset without copying rows (greedy selection).
fn fit_phase_cols(cols: &[&Vec<(f64, f64)>], y: &[f64], init: &[f64])
    -> (Vec<f64>, f64, f64, f64) {
    let kk = cols.len();
    let sqk = (kk as f64).sqrt();
    let mut phi = init.to_vec();
    let mut g = vec![0.0; y.len()];
    for k in 0..kk {
        let (c, d) = (phi[k].cos(), phi[k].sin());
        for t in 0..y.len() { let (a, b) = cols[k][t]; g[t] += (c * a + d * b) / sqk; }
    }
    let (mut s, mut bias, mut mse) = ols(&g, y);
    for _ in 0..100 {
        let prev = mse;
        for k in 0..kk {
            let (c, d) = (phi[k].cos(), phi[k].sin());
            let (mut a_sum, mut b_sum) = (0.0, 0.0);
            for t in 0..y.len() {
                let (a, b) = cols[k][t];
                let r = y[t] - bias - s * g[t] + s * (c * a + d * b) / sqk;
                a_sum += r * a; b_sum += r * b;
            }
            let (va, vb) = (s * a_sum, s * b_sum);
            let norm = va.hypot(vb);
            if norm > 0.0 {
                let (nc, nd) = (va / norm, vb / norm);
                for t in 0..y.len() {
                    let (a, b) = cols[k][t];
                    g[t] += ((nc - c) * a + (nd - d) * b) / sqk;
                }
                phi[k] = nd.atan2(nc);
            }
        }
        let (s2, b2, m2) = ols(&g, y);
        s = s2; bias = b2; mse = m2;
        if prev - mse <= 1e-12 * prev.max(1e-300) { break; }
    }
    (phi, s, bias, mse)
}

fn to_cols(pairs: &[Vec<(f64, f64)>]) -> Vec<Vec<(f64, f64)>> {
    let kk = pairs[0].len();
    (0..kk).map(|k| pairs.iter().map(|r| r[k]).collect()).collect()
}

/// Greedy forward selection of oscillators + phase refit at each step.
/// Returns snapshots (m, selected, phi, s, bias, train_mse) at wanted m.
fn greedy_phase(cols: &[Vec<(f64, f64)>], y: &[f64], max_m: usize, wanted: &[usize])
    -> Vec<(usize, Vec<usize>, Vec<f64>, f64, f64, f64)> {
    let mut selected: Vec<usize> = Vec::new();
    let mut phi: Vec<f64> = Vec::new();
    let mut out = Vec::new();
    for step in 1..=max_m {
        let mut best: Option<(usize, Vec<f64>, f64, f64, f64)> = None;
        for cand in 0..cols.len() {
            if selected.contains(&cand) { continue; }
            let mut trial = selected.clone(); trial.push(cand);
            let tcols: Vec<&Vec<(f64, f64)>> = trial.iter().map(|&k| &cols[k]).collect();
            let mut init = phi.clone(); init.push(0.0);
            let (p, s, bias, mse) = fit_phase_cols(&tcols, y, &init);
            if best.as_ref().map_or(true, |b| mse < b.4) { best = Some((cand, p, s, bias, mse)); }
        }
        let (cand, p, s, bias, mse) = best.unwrap();
        selected.push(cand); phi = p;
        if wanted.contains(&step) {
            out.push((step, selected.clone(), phi.clone(), s, bias, mse));
        }
    }
    out
}


/// Greedy with train-MSE early stop: best snapshot over m=1..=cap.
fn greedy_best(cols: &[Vec<(f64, f64)>], y: &[f64], cap: usize)
    -> (usize, Vec<usize>, Vec<f64>, f64, f64, f64) {
    let snaps = greedy_phase(cols, y, cap, &(1..=cap).collect::<Vec<_>>());
    snaps.into_iter().min_by(|a, b| a.5.partial_cmp(&b.5).unwrap()).unwrap()
}

/// 4-bit weight head on standardised features: bias + (s/sqrt(D)) sum q_j x_j,
/// q_j in 16 levels [-1,1], init from ridge weights, discrete polish.
fn fit_w4(x: &[Vec<f64>], y: &[f64], w_init: &[f64]) -> (Vec<f64>, f64, f64, f64) {
    let d = x[0].len();
    let sqd = (d as f64).sqrt();
    let levels: Vec<f64> = (0..16).map(|i| (2.0 * i as f64 - 15.0) / 15.0).collect();
    let wmax = w_init.iter().map(|v| v.abs()).fold(1e-12f64, f64::max);
    let mut q: Vec<f64> = w_init.iter().map(|&w| {
        let t = (w / wmax).clamp(-1.0, 1.0);
        *levels.iter().min_by(|a, b| (*a - t).abs().partial_cmp(&(*b - t).abs()).unwrap()).unwrap()
    }).collect();
    let g_of_q = |qq: &[f64]| -> Vec<f64> {
        x.iter().map(|r| r.iter().zip(qq).map(|(v, w)| v * w).sum::<f64>() / sqd).collect() };
    let mut g = g_of_q(&q);
    let (mut s, mut bias, mut mse) = ols(&g, y);
    for _ in 0..100 {
        let prev = mse;
        for j in 0..d {
            let alpha = s / sqd;
            let (mut sum_rx, mut sum_xx) = (0.0, 0.0);
            for t in 0..y.len() {
                let r = y[t] - bias - s * g[t] + alpha * q[j] * x[t][j];
                sum_rx += r * x[t][j]; sum_xx += x[t][j] * x[t][j];
            }
            let mut best_q = q[j]; let mut best_v = f64::INFINITY;
            for &lv in &levels {
                let v = -2.0 * alpha * lv * sum_rx + alpha * alpha * lv * lv * sum_xx;
                if v < best_v { best_v = v; best_q = lv; }
            }
            if best_q != q[j] {
                for t in 0..y.len() { g[t] += (best_q - q[j]) * x[t][j] / sqd; }
                q[j] = best_q;
            }
        }
        let (s2, b2, m2) = ols(&g, y);
        s = s2; bias = b2; mse = m2;
        if prev - mse <= 1e-12 * prev.max(1e-300) { break; }
    }
    (q, s, bias, mse)
}

fn predict_cols(cols: &[Vec<(f64, f64)>], selected: &[usize], phi: &[f64],
                s: f64, bias: f64, n: usize) -> Vec<f64> {
    let sqk = (selected.len() as f64).sqrt();
    (0..n).map(|t| bias + s * selected.iter().zip(phi).map(|(&k, &p)| {
        let (a, b) = cols[k][t]; p.cos() * a + p.sin() * b }).sum::<f64>() / sqk).collect()
}

/// Quantise phases to Q levels, then exact discrete coordinate polish.
fn fit_discrete(pairs: &[Vec<(f64, f64)>], y: &[f64], phi0: &[f64], q: usize)
    -> (Vec<f64>, f64, f64, f64) {
    let kk = pairs[0].len();
    let sqk = (kk as f64).sqrt();
    let levels: Vec<(f64, f64)> = (0..q).map(|m| {
        let p = 2.0 * PI * m as f64 / q as f64; (p.cos(), p.sin()) }).collect();
    let mut idx: Vec<usize> = phi0.iter().map(|&p| {
        let m = (p / (2.0 * PI) * q as f64).round() as i64;
        m.rem_euclid(q as i64) as usize }).collect();
    let mut phi: Vec<f64> = idx.iter().map(|&m| 2.0 * PI * m as f64 / q as f64).collect();
    let mut g = g_of(pairs, &phi);
    let (mut s, mut bias, mut mse) = ols(&g, y);
    for _ in 0..100 {
        let prev = mse;
        for k in 0..kk {
            let (c, d) = levels[idx[k]];
            let alpha = s / sqk;
            let (mut a_sum, mut b_sum, mut saa, mut sbb, mut sab) = (0.0, 0.0, 0.0, 0.0, 0.0);
            for t in 0..y.len() {
                let (a, b) = pairs[t][k];
                let r = y[t] - bias - s * g[t] + alpha * (c * a + d * b);
                a_sum += r * a; b_sum += r * b;
                saa += a * a; sbb += b * b; sab += a * b;
            }
            let mut best_m = idx[k]; let mut best_v = f64::INFINITY;
            for (m, &(lc, ld)) in levels.iter().enumerate() {
                // sum (r - alpha*(lc a + ld b))^2 up to constant sum r^2
                let v = -2.0 * alpha * (lc * a_sum + ld * b_sum)
                    + alpha * alpha * (lc * lc * saa + 2.0 * lc * ld * sab + ld * ld * sbb);
                if v < best_v { best_v = v; best_m = m; }
            }
            if best_m != idx[k] {
                let (nc, nd) = levels[best_m];
                for t in 0..y.len() {
                    let (a, b) = pairs[t][k];
                    g[t] += ((nc - c) * a + (nd - d) * b) / sqk;
                }
                idx[k] = best_m;
                phi[k] = 2.0 * PI * best_m as f64 / q as f64;
            }
        }
        let (s2, b2, m2) = ols(&g, y);
        s = s2; bias = b2; mse = m2;
        if prev - mse <= 1e-12 * prev.max(1e-300) { break; }
    }
    (phi, s, bias, mse)
}

/// 1-bit weights on standardised features: yhat = bias + (s/sqrt(D)) sum sigma_j x_j.
fn fit_sign(x: &[Vec<f64>], y: &[f64]) -> (Vec<f64>, f64, f64, f64) {
    let d = x[0].len();
    let sqd = (d as f64).sqrt();
    let mut sigma: Vec<f64> = (0..d).map(|j| {
        let cov: f64 = x.iter().zip(y).map(|(r, t)| r[j] * t).sum();
        if cov >= 0.0 { 1.0 } else { -1.0 } }).collect();
    let g_of_s = |sg: &[f64]| -> Vec<f64> {
        x.iter().map(|r| r.iter().zip(sg).map(|(v, w)| v * w).sum::<f64>() / sqd).collect() };
    let mut g = g_of_s(&sigma);
    let (mut s, mut bias, mut mse) = ols(&g, y);
    for _ in 0..100 {
        let prev = mse;
        for j in 0..d {
            let alpha = s / sqd;
            let mut sum_rx = 0.0;
            for t in 0..y.len() {
                let r = y[t] - bias - s * g[t] + alpha * sigma[j] * x[t][j];
                sum_rx += r * x[t][j];
            }
            let want = if alpha * sum_rx >= 0.0 { 1.0 } else { -1.0 };
            if want != sigma[j] {
                for t in 0..y.len() { g[t] += (want - sigma[j]) * x[t][j] / sqd; }
                sigma[j] = want;
            }
        }
        let (s2, b2, m2) = ols(&g, y);
        s = s2; bias = b2; mse = m2;
        if prev - mse <= 1e-12 * prev.max(1e-300) { break; }
    }
    (sigma, s, bias, mse)
}

fn inits(seed: u64, kk: usize) -> Vec<Vec<f64>> {
    let mut v = vec![vec![0.0; kk]];
    for restart in 0..8u64 {
        let mut rng = Rng::new(seed * 1_000_003 + restart * 97 + 13);
        v.push((0..kk).map(|_| rng.uniform() * 2.0 * PI).collect());
    }
    v
}

fn run_one(task_name: &str, seed: u64, explore: bool) {
    let (u, y) = task(task_name, seed, 3200);
    let cfg = Config { seed, ..Default::default() };
    let feats = Reservoir::new(1, cfg).run(&u, 200);
    let dim = feats[0].len();
    let (ftr, fte) = (&feats[..2000], &feats[2000..3000]);
    let (ytr, yte) = (&y[200..2200], &y[2200..3200]);
    let emit = |variant: &str, pred_te: &[f64], pred_tr: &[f64]| {
        println!("PW {} {} {} {:.6} {:.6}", variant, task_name, seed,
                 nrmse(pred_te, yte), nrmse(pred_tr, ytr));
    };
    // Ridge baselines on column slices.
    for (variant, lo, hi) in [("frozen_full", 0, dim), ("osc_ridge", 1, 97), ("re_ridge", 1, 49)] {
        let xtr: Vec<Vec<f64>> = ftr.iter().map(|r| r[lo..hi].to_vec()).collect();
        let xte: Vec<Vec<f64>> = fte.iter().map(|r| r[lo..hi].to_vec()).collect();
        let rd = RidgeReadout::fit_fixed(&xtr, ytr, 1e-3);
        emit(variant, &rd.predict(&xte), &rd.predict(&xtr));
    }
    // Oscillator complex pairs: Re cols 1..49, Im cols 49..97.
    let osc_pairs = |f: &[Vec<f64>]| -> Vec<Vec<(f64, f64)>> {
        f.iter().map(|r| (0..48).map(|k| (r[1 + k], r[49 + k])).collect()).collect() };
    let (ptr, pte) = (osc_pairs(ftr), osc_pairs(fte));
    let unit = |p: &[Vec<(f64, f64)>]| -> Vec<Vec<(f64, f64)>> {
        p.iter().map(|row| row.iter().map(|&(a, b)| {
            let m = a.hypot(b).max(1e-12); (a / m, b / m) }).collect()).collect() };
    // Standardised quadratures (train stats).
    let (mut mean, mut scale) = (vec![0.0; 96], vec![0.0; 96]);
    for r in ftr { for j in 0..96 { mean[j] += r[1 + j]; } }
    for v in mean.iter_mut() { *v /= ftr.len() as f64; }
    for r in ftr { for j in 0..96 { scale[j] += (r[1 + j] - mean[j]).powi(2); } }
    for v in scale.iter_mut() { *v = (*v / ftr.len() as f64).sqrt().max(1e-12); }
    let std_pairs = |f: &[Vec<f64>]| -> Vec<Vec<(f64, f64)>> {
        f.iter().map(|r| (0..48).map(|k| (
            (r[1 + k] - mean[k]) / scale[k],
            (r[49 + k] - mean[48 + k]) / scale[48 + k])).collect()).collect() };
    // Field pairs: field block starts col 192, re half then im half.
    let fdim = dim - 192;
    let all_pairs = |f: &[Vec<f64>]| -> Vec<Vec<(f64, f64)>> {
        f.iter().map(|r| {
            let mut row: Vec<(f64, f64)> = (0..48).map(|k| (r[1 + k], r[49 + k])).collect();
            for i in 0..fdim / 2 { row.push((r[192 + i], r[192 + fdim / 2 + i])); }
            row }).collect() };

    let ini48 = inits(seed, 48);
    // phase_random control: best of the same 9 inits, s/bias only.
    {
        let mut best: Option<(Vec<f64>, f64, f64, f64)> = None;
        for init in &ini48 {
            let g = g_of(&ptr, init);
            let (s, bias, mse) = ols(&g, ytr);
            if best.as_ref().map_or(true, |b| mse < b.3) { best = Some((init.clone(), s, bias, mse)); }
        }
        let (phi, s, bias, _) = best.unwrap();
        emit("phase_random", &predict_phase(&pte, &phi, s, bias),
             &predict_phase(&ptr, &phi, s, bias));
    }
    let mut phase_raw_phi: Vec<f64> = Vec::new();
    for (variant, pairs_tr, pairs_te) in [
        ("phase_raw", ptr.clone(), pte.clone()),
        ("phase_unit", unit(&ptr), unit(&pte)),
        ("phase_std", std_pairs(ftr), std_pairs(fte)),
    ] {
        let (phi, s, bias, _) = fit_phase(&pairs_tr, ytr, &ini48);
        if variant == "phase_raw" { phase_raw_phi = phi.clone(); }
        emit(variant, &predict_phase(&pairs_te, &phi, s, bias),
             &predict_phase(&pairs_tr, &phi, s, bias));
    }
    for (variant, q) in [("phase_raw_q2", 4usize), ("phase_raw_q3", 8), ("phase_raw_q4", 16)] {
        let (phi, s, bias, _) = fit_discrete(&ptr, ytr, &phase_raw_phi, q);
        emit(variant, &predict_phase(&pte, &phi, s, bias),
             &predict_phase(&ptr, &phi, s, bias));
    }
    {
        let (atr, ate) = (unit(&all_pairs(ftr)), unit(&all_pairs(fte)));
        let ini = inits(seed, atr[0].len());
        let (phi, s, bias, _) = fit_phase(&atr, ytr, &ini);
        emit("phase_unit_all", &predict_phase(&ate, &phi, s, bias),
             &predict_phase(&atr, &phi, s, bias));
    }
    {
        let xtr: Vec<Vec<f64>> = ftr.iter().map(|r|
            (0..96).map(|j| (r[1 + j] - mean[j]) / scale[j]).collect()).collect();
        let xte: Vec<Vec<f64>> = fte.iter().map(|r|
            (0..96).map(|j| (r[1 + j] - mean[j]) / scale[j]).collect()).collect();
        let (sigma, s, bias, _) = fit_sign(&xtr, ytr);
        let pred = |x: &[Vec<f64>]| -> Vec<f64> {
            x.iter().map(|r| bias + s * r.iter().zip(&sigma)
                .map(|(v, w)| v * w).sum::<f64>() / 96f64.sqrt()).collect() };
        emit("sign96", &pred(&xte), &pred(&xtr));
    }


    // --- Amendment variants (PROTOCOL_PHASE_WEIGHTLESS.md) ---
    {
        // phase_freqcodebook
        let freqs = frequencies(FreqKind::Gamma, 48, seed, 0.005, 0.40);
        let fmed = freqs[24];
        let scale_pairs = |pairs: &[Vec<(f64, f64)>], alpha: f64| -> Vec<Vec<(f64, f64)>> {
            pairs.iter().map(|row| row.iter().enumerate().map(|(k, &(a, b))| {
                let m = (freqs[k] / fmed).powf(alpha); (a * m, b * m) }).collect()).collect() };
        let ini3 = &ini48[..3];
        let mut best: Option<(f64, f64)> = None;
        for ai in -4..=4 {
            let alpha = ai as f64 * 0.5;
            let (_, _, _, mse) = fit_phase(&scale_pairs(&ptr, alpha), ytr, ini3);
            if best.as_ref().map_or(true, |b| mse < b.1) { best = Some((alpha, mse)); }
        }
        let alpha = best.unwrap().0;
        eprintln!("ALPHA {task_name} {seed} {alpha}");
        let (phi, s, bias, _) = fit_phase(&scale_pairs(&ptr, alpha), ytr, &ini48);
        emit("phase_freqcodebook",
             &predict_phase(&scale_pairs(&pte, alpha), &phi, s, bias),
             &predict_phase(&scale_pairs(&ptr, alpha), &phi, s, bias));
    }
    {
        // phase_sel_es: greedy osc raw, early stop
        let cols_tr = to_cols(&ptr);
        let cols_te = to_cols(&pte);
        let (m, sel, phi, s, bias, _) = greedy_best(&cols_tr, ytr, 32);
        eprintln!("SELM phase_sel_es {task_name} {seed} {m}");
        emit("phase_sel_es",
             &predict_cols(&cols_te, &sel, &phi, s, bias, yte.len()),
             &predict_cols(&cols_tr, &sel, &phi, s, bias, ytr.len()));
    }
    {
        // phase_pool_sel_es: greedy unit-phasor pool, dead modes excluded
        let pool = |f: &[Vec<f64>]| -> Vec<Vec<(f64, f64)>> {
            f.iter().map(|r| {
                let mut row: Vec<(f64, f64)> = (0..48).map(|k| (r[1 + k], r[49 + k])).collect();
                for i in 0..47 {
                    let j = (i + 25) % 48;
                    let (a1, b1) = (r[1 + i], r[49 + i]);
                    let (a2, b2) = (r[1 + j], r[49 + j]);
                    row.push((a1 * a2 + b1 * b2, b1 * a2 - a1 * b2));
                }
                for i in 0..fdim / 2 { row.push((r[192 + i], r[192 + fdim / 2 + i])); }
                row.iter().map(|&(a, b)| { let mm = a.hypot(b).max(1e-12); (a / mm, b / mm) }).collect()
            }).collect() };
        let pool_tr_all = to_cols(&pool(ftr));
        let pool_te_all = to_cols(&pool(fte));
        let alive: Vec<usize> = (0..pool_tr_all.len()).filter(|&k| {
            pool_tr_all[k].iter().map(|&(a, b)| a * a + b * b).sum::<f64>()
                / pool_tr_all[k].len() as f64 > 1e-12 }).collect();
        let pool_tr: Vec<Vec<(f64, f64)>> = alive.iter().map(|&k| pool_tr_all[k].clone()).collect();
        let pool_te: Vec<Vec<(f64, f64)>> = alive.iter().map(|&k| pool_te_all[k].clone()).collect();
        eprintln!("POOL {task_name} {seed} alive {} of {}", alive.len(), pool_tr_all.len());
        let (m, sel, phi, s, bias, _) = greedy_best(&pool_tr, ytr, 32);
        eprintln!("SELM phase_pool_sel_es {task_name} {seed} {m}");
        emit("phase_pool_sel_es",
             &predict_cols(&pool_te, &sel, &phi, s, bias, yte.len()),
             &predict_cols(&pool_tr, &sel, &phi, s, bias, ytr.len()));
    }
    {
        // w4_96 control
        let xtr: Vec<Vec<f64>> = ftr.iter().map(|r|
            (0..96).map(|j| (r[1 + j] - mean[j]) / scale[j]).collect()).collect();
        let xte: Vec<Vec<f64>> = fte.iter().map(|r|
            (0..96).map(|j| (r[1 + j] - mean[j]) / scale[j]).collect()).collect();
        let rd = RidgeReadout::fit_fixed(&xtr, ytr, 1e-3);
        let w_init = rd.weights().3.to_vec();
        let (q, s, bias, _) = fit_w4(&xtr, ytr, &w_init);
        let pred = |x: &[Vec<f64>]| -> Vec<f64> {
            x.iter().map(|r| bias + s * r.iter().zip(&q)
                .map(|(v, w)| v * w).sum::<f64>() / 96f64.sqrt()).collect() };
        emit("w4_96", &pred(&xte), &pred(&xtr));
    }
    if explore {
        // Diagnostic 1: ridge-phase init (is coordinate descent the limit?)
        let xtr: Vec<Vec<f64>> = ftr.iter().map(|r| r[1..97].to_vec()).collect();
        let rd = RidgeReadout::fit_fixed(&xtr, ytr, 1e-3);
        let (_m, scale_r, _ym, w) = rd.weights();
        let phi_r: Vec<f64> = (0..48).map(|k|
            (w[48 + k] / scale_r[48 + k]).atan2(w[k] / scale_r[k])).collect();
        {
            let g = g_of(&ptr, &phi_r);
            let (s, bias, _) = ols(&g, ytr);
            emit("phase_ridgeinit_nofit", &predict_phase(&pte, &phi_r, s, bias),
                 &predict_phase(&ptr, &phi_r, s, bias));
        }
        let (phi, s, bias, _) = fit_phase(&ptr, ytr, &[phi_r]);
        emit("phase_ridgeinit_fit", &predict_phase(&pte, &phi, s, bias),
             &predict_phase(&ptr, &phi, s, bias));
        // Diagnostic 2: frequency magnitude codebook mag_k ~ f_k^alpha
        let freqs = frequencies(FreqKind::Gamma, 48, seed, 0.005, 0.40);
        let fmed = freqs[24];
        let mut best: Option<(f64, Vec<f64>, f64, f64, f64)> = None;
        for ai in -4..=4 {
            let alpha = ai as f64 * 0.5;
            let scaled: Vec<Vec<(f64, f64)>> = ptr.iter().map(|row|
                row.iter().enumerate().map(|(k, &(a, b))| {
                    let m = (freqs[k] / fmed).powf(alpha); (a * m, b * m) }).collect()).collect();
            let (phi, s, bias, mse) = fit_phase(&scaled, ytr, &ini48);
            eprintln!("EXPLORE {task_name} alpha {alpha} train_mse {mse:.6}");
            if best.as_ref().map_or(true, |b| mse < b.4) { best = Some((alpha, phi, s, bias, mse)); }
        }
        let (alpha, phi, s, bias, _) = best.unwrap();
        eprintln!("EXPLORE {task_name} best alpha {alpha}");
        let scaled_te: Vec<Vec<(f64, f64)>> = pte.iter().map(|row|
            row.iter().enumerate().map(|(k, &(a, b))| {
                let m = (freqs[k] / fmed).powf(alpha); (a * m, b * m) }).collect()).collect();
        let scaled_tr: Vec<Vec<(f64, f64)>> = ptr.iter().map(|row|
            row.iter().enumerate().map(|(k, &(a, b))| {
                let m = (freqs[k] / fmed).powf(alpha); (a * m, b * m) }).collect()).collect();
        emit("phase_freqcodebook", &predict_phase(&scaled_te, &phi, s, bias),
             &predict_phase(&scaled_tr, &phi, s, bias));
        // Diagnostic 3: greedy subset selection, osc raw pairs
        let cols_tr = to_cols(&ptr);
        let cols_te = to_cols(&pte);
        for (m, sel, phi, s, bias, _mse) in
            greedy_phase(&cols_tr, ytr, 32, &[4, 8, 16, 24, 32]) {
            eprintln!("EXPLORE {task_name} greedy m={m} sel={sel:?}");
            emit(&format!("phase_sel{m}"),
                 &predict_cols(&cols_te, &sel, &phi, s, bias, yte.len()),
                 &predict_cols(&cols_tr, &sel, &phi, s, bias, ytr.len()));
        }
        // Diagnostic 4: greedy over unit phasors osc+coherence+field pool
        let pool = |f: &[Vec<f64>]| -> Vec<Vec<(f64, f64)>> {
            f.iter().map(|r| {
                let mut row: Vec<(f64, f64)> = (0..48).map(|k| (r[1 + k], r[49 + k])).collect();
                for i in 0..47 {
                    let j = (i + 25) % 48;
                    let (a1, b1) = (r[1 + i], r[49 + i]);
                    let (a2, b2) = (r[1 + j], r[49 + j]);
                    row.push((a1 * a2 + b1 * b2, b1 * a2 - a1 * b2));
                }
                for i in 0..fdim / 2 { row.push((r[192 + i], r[192 + fdim / 2 + i])); }
                row.iter().map(|&(a, b)| { let mm = a.hypot(b).max(1e-12); (a / mm, b / mm) }).collect()
            }).collect() };
        let pool_tr = to_cols(&pool(ftr));
        let pool_te = to_cols(&pool(fte));
        for (m, sel, phi, s, bias, _mse) in
            greedy_phase(&pool_tr, ytr, 32, &[4, 8, 16, 24, 32]) {
            eprintln!("EXPLORE {task_name} greedy_pool m={m} sel={sel:?}");
            emit(&format!("phase_pool_sel{m}"),
                 &predict_cols(&pool_te, &sel, &phi, s, bias, yte.len()),
                 &predict_cols(&pool_tr, &sel, &phi, s, bias, ytr.len()));
        }
    }
    let _ = mse_of;
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).map(|s| s.as_str()).unwrap_or("smoke");
    match mode {
        "smoke" | "explore999" => {
            for t in ["narma", "mackey", "lorenz", "memory"] {
                let t0 = std::time::Instant::now();
                run_one(t, 999, mode == "explore999");
                eprintln!("SMOKE {t} seed999 in {:?}", t0.elapsed());
            }
        }
        "run" => {
            let mut jobs: Vec<(&str, u64)> = Vec::new();
            for seed in 233..=242u64 {
                for t in ["narma", "mackey", "lorenz", "memory"] { jobs.push((t, seed)); }
            }
            let idx = std::sync::atomic::AtomicUsize::new(0);
            std::thread::scope(|sc| {
                for _ in 0..4 {
                    let idx = &idx; let jobs = &jobs;
                    sc.spawn(move || loop {
                        let i = idx.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        if i >= jobs.len() { break; }
                        let (t, seed) = jobs[i];
                        eprintln!("run {t} seed {seed}");
                        run_one(t, seed, false);
                    });
                }
            });
        }
        _ => panic!("unknown mode {mode}"),
    }
}
