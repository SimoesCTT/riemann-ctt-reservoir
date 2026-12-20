use riemann_ctt_reservoir::*;

#[test]
fn gamma_table_matches_python() {
    assert_eq!(GAMMA_ZEROS.len(), 128);
    assert!((GAMMA_ZEROS[0] - 14.1347251417).abs() < 1e-9);
    assert!(GAMMA_ZEROS.windows(2).all(|w| w[1] > w[0]));
}

#[test]
fn gamma_frequencies_match_python_golden() {
    // Golden values from Python frequencies('gamma',48)
    let f = frequencies(FreqKind::Gamma, 48, 0, 0.005, 0.40);
    let golden = [0.005, 0.0266596902, 0.0392039933, 0.0562303632, 0.0641245634];
    for (a, b) in f.iter().zip(golden) { assert!((a - b).abs() < 1e-9, "{a} vs {b}"); }
    assert!((f[47] - 0.40).abs() < 1e-12);
    let log = frequencies(FreqKind::Log, 48, 0, 0.005, 0.40);
    assert!((log[1] - 0.0054885962).abs() < 1e-9);
    // Shuffled = same set, permuted
    let mut s = frequencies(FreqKind::Shuffled, 48, 1, 0.005, 0.40);
    let mut g = f.clone();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    g.sort_by(|a, b| a.partial_cmp(b).unwrap());
    assert!(s.iter().zip(&g).all(|(a, b)| (a - b).abs() < 1e-12));
    for kind in [FreqKind::GammaLog, FreqKind::ShuffledLog, FreqKind::RandomLog, FreqKind::Random] {
        let v = frequencies(kind, 48, 1, 0.005, 0.40);
        assert!(v.iter().all(|x| *x >= 0.005 && *x <= 0.40 + 1e-9));
    }
}

#[test]
fn field_divergence_free_and_bounded() {
    let mut field = SpectralField::new(6, 0.3);
    let mut rng = Rng::new(0);
    for _ in 0..50 {
        let forcing: Vec<[C64; 3]> = (0..216)
            .map(|_| [C64::new(rng.normal(), rng.normal()); 3]).collect();
        field.step(Some(&forcing));
    }
    assert!(field.max_divergence() < 1e-8, "div {}", field.max_divergence());
    assert!(field.omega_hat.iter().flat_map(|v| v.iter()).all(|v| v.re.is_finite() && v.im.is_finite()));
}

#[test]
fn echo_state_and_determinism() {
    let mut rng = Rng::new(2);
    let u: Vec<Vec<f64>> = (0..400).map(|_| vec![rng.normal() * 0.5]).collect();
    let mut r1 = Reservoir::new(1, Config { seed: 3, ..Default::default() });
    let f1 = r1.run(&u, 0);
    let mut r2 = Reservoir::new(1, Config { seed: 3, ..Default::default() });
    for v in r2.z.iter_mut() { *v = C64::new(5.0, 5.0); }
    for v in r2.field.omega_hat.iter_mut() { *v = [C64::new(2.0, 1.0); 3]; }
    let mut last = Vec::new();
    for x in &u { last = r2.step(x); }
    let maxdiff = f1.last().unwrap().iter().zip(&last).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    assert!(maxdiff < 1e-3, "echo diff {maxdiff}");
    let mut r3 = Reservoir::new(1, Config { seed: 3, ..Default::default() });
    assert_eq!(f1, r3.run(&u, 0));
}

#[test]
fn readout_learns_linear_task() {
    let mut rng = Rng::new(4);
    let uu: Vec<f64> = (0..1500).map(|_| rng.uniform() * 0.5).collect();
    let y: Vec<f64> = (0..1500).map(|t| {
        0.5 * uu[t] + 0.3 * uu[(t + 1499) % 1500] + 0.2 * uu[(t + 1498) % 1500]
    }).collect();
    let u: Vec<Vec<f64>> = uu.iter().map(|&x| vec![x]).collect();
    let mut model = Reservoir::new(1, Config::default());
    let feats = model.run(&u, 100);
    let readout = RidgeReadout::fit(&feats[..1000], &y[100..1100]);
    let pred = readout.predict(&feats[1000..]);
    let yt = &y[1100..];
    let mean = yt.iter().sum::<f64>() / yt.len() as f64;
    let std = (yt.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / yt.len() as f64).sqrt();
    let rmse = (pred.iter().zip(yt).map(|(p, t)| (p - t).powi(2)).sum::<f64>() / yt.len() as f64).sqrt();
    assert!(rmse / std < 0.35, "nrmse {}", rmse / std);
}

#[test]
fn modes_and_feature_dim() {
    let mut rng = Rng::new(0);
    let u: Vec<Vec<f64>> = (0..60).map(|_| (0..3).map(|_| rng.normal() * 0.3).collect()).collect();
    for cfg in [
        Config { mode: Mode::OscOnly, ..Default::default() },
        Config { mode: Mode::FieldOnly, ..Default::default() },
        Config { quad: true, ..Default::default() },
        Config { substeps: 2, ..Default::default() },
        Config { freq_kind: FreqKind::GammaLog, ..Default::default() },
    ] {
        let mut m = Reservoir::new(3, cfg);
        let feats = m.run(&u, 0);
        assert_eq!(feats.len(), 60);
        assert!(feats.iter().all(|r| r.len() == m.feature_dim() && r.iter().all(|v| v.is_finite())));
    }
}

#[test]
fn v4_tasks_esn_audio_classifier() {
    let (u, y) = narma10(81, 500);
    assert_eq!(u.len(), 500); assert!(y.iter().all(|v| v.is_finite()));
    let (u, y) = mackey_glass(81, 500);
    assert_eq!(y.len(), 500); assert!(u.iter().all(|r| r[0].is_finite()));
    let mut esn = Esn::new(1, 64, 1);
    let f = esn.run(&vec![vec![0.5]; 50], 0);
    assert_eq!(f.len(), 50); assert!(f.iter().all(|r| r.iter().all(|v| v.is_finite())));
    // audio: magnitude invariant under per-band phase rotation (envelope preserved)
    let wave: Vec<f64> = (0..4000).map(|t| (2.0*std::f64::consts::PI*440.0*t as f64/8000.0).sin()).collect();
    let a = complex_mel_frames(&wave, 8000.0, 256, 128, 24);
    let b = complex_mel_input(&wave, 8000.0, Some(7));
    let c = complex_mel_input(&wave, 8000.0, None);
    assert!(!a.is_empty() && a[0].len() == 24 && b[0].len() == 48);
    for (rb, rc) in b.iter().zip(&c) {
        for j in 0..24 {
            let mb = (rb[2*j].powi(2)+rb[2*j+1].powi(2)).sqrt();
            let mc = (rc[2*j].powi(2)+rc[2*j+1].powi(2)).sqrt();
            assert!((mb-mc).abs() < 1e-9);
        }
    }
    assert_eq!(log_mel_frames(&wave, 8000.0)[0].len(), 24);
    assert_eq!(waveform_input(&wave, 16).len(), 250);
    // classifier learns separable pooled features
    let mut rng = Rng::new(5);
    let (mut x, mut labels) = (Vec::new(), Vec::new());
    for i in 0..300 { let c = i % 3;
        let ctr=[[0.0,0.0],[3.0,0.0],[0.0,3.0]][c]; x.push(vec![ctr[0]+rng.normal()*0.1, ctr[1]+rng.normal()*0.1]); labels.push(c); }
    let clf = RidgeClassifier::fit(&x, &labels, 3);
    let acc = x.iter().zip(&labels).filter(|(r,&l)| clf.predict_one(r)==l).count() as f64/300.0;
    assert!(acc > 0.95, "acc {acc}");
    assert_eq!(pool(&vec![vec![1.0,2.0],vec![3.0,4.0]]).len(), 6);
}

#[test]
fn v5_trainable_gradient_check() {
    let mut net = TrainablePhaseNet::new(FreqKind::Gamma, 8, 3);
    // non-zero readout so all gradient paths are live
    let mut p = net.params();
    let mut rng = Rng::new(9);
    for v in p.iter_mut() { *v += rng.normal() * 0.05; }
    net.set_params(&p);
    let u: Vec<f64> = (0..120).map(|_| rng.uniform() * 0.5).collect();
    let y: Vec<f64> = (0..120).map(|t| (t as f64 * 0.1).sin() * 0.3).collect();
    let (_, g) = net.loss_and_grad(&u, &y, 20);
    for k in [0usize, 3, 8, 11, 16, 20, 32, 40, 55, 64] {
        let eps = 1e-6;
        let mut pp = p.clone(); pp[k] += eps; net.set_params(&pp);
        let (lp, _) = net.loss_and_grad(&u, &y, 20);
        let mut pm = p.clone(); pm[k] -= eps; net.set_params(&pm);
        let (lm, _) = net.loss_and_grad(&u, &y, 20);
        let fd = (lp - lm) / (2.0 * eps);
        assert!((fd - g[k]).abs() < 1e-4 + 1e-3 * fd.abs(),
                "param {k}: analytic {} vs finite-diff {fd}", g[k]);
    }
    net.set_params(&p);
    // training reduces loss on NARMA
    let (uu, yy) = narma10(111, 2700);
    let us: Vec<f64> = uu.iter().map(|r| r[0]).collect();
    let mut net = TrainablePhaseNet::new(FreqKind::Gamma, 48, 111);
    let before = net.loss_and_grad(&us[..2500], &yy[..2500], 200).0;
    net.train(&us[..2500], &yy[..2500], 200, 30, 0.01);
    let after = net.loss_and_grad(&us[..2500], &yy[..2500], 200).0;
    assert!(after < before * 0.5, "train loss {before} -> {after}");
}

#[test]
fn v5_phase_coeff_frontend() {
    assert!((ALPHA_RH - (1.618033988749895f64.ln() / (2.0 * std::f64::consts::PI))).abs() < 1e-12);
    // wedge is a no-op across audio band (honest check)
    for f in [30.0, 440.0, 4000.0, 20000.0] { assert_eq!(temporal_wedge_weight(f), 1.0); }
    let freqs = phase_coeff_freqs(FreqKind::Gamma, 24, 0, 30.0, 20000.0);
    assert_eq!(freqs.len(), 24);
    assert!(freqs.windows(2).all(|w| w[1] > w[0]));
    assert!((freqs[23] - 20000.0).abs() < 1e-6);
    let logf = phase_coeff_freqs(FreqKind::Log, 24, 0, 30.0, 20000.0);
    assert!((logf[0] - 30.0).abs() < 1e-9 && (logf[23] - 20000.0).abs() < 1e-6);
    // multi-tone reconstruction correlation is high but not magic
    let sr = 8000.0;
    let wave: Vec<f64> = (0..8000).map(|t| {
        let t = t as f64 / sr;
        (2.0*std::f64::consts::PI*220.0*t).sin() * 0.5
        + (2.0*std::f64::consts::PI*880.0*t + 1.0).sin() * 0.3
        + (2.0*std::f64::consts::PI*1760.0*t + 2.0).sin() * 0.2
    }).collect();
    let f24 = phase_coeff_freqs(FreqKind::Gamma, 24, 0, 50.0, 3800.0);
    let coeffs = phase_coeffs_raw(&wave, sr, &f24, 256, 64);
    let rec = phase_coeff_reconstruct(&coeffs, &f24, sr, 256, 64, wave.len());
    let (a, b) = (&wave[1000..7000], &rec[1000..7000]);
    let (ma, mb) = (a.iter().sum::<f64>()/a.len() as f64, b.iter().sum::<f64>()/b.len() as f64);
    let cov: f64 = a.iter().zip(b).map(|(x,y)| (x-ma)*(y-mb)).sum();
    let corr = cov / (a.iter().map(|x|(x-ma).powi(2)).sum::<f64>()
                      * b.iter().map(|y|(y-mb).powi(2)).sum::<f64>()).sqrt();
    assert!(corr > 0.7, "recon corr {corr}");
    // feature shapes / ablations
    let full = phase_coeff_frames(&wave, sr, &f24, 256, 128, PhaseFeat::Full);
    let amp = phase_coeff_frames(&wave, sr, &f24, 256, 128, PhaseFeat::AmpOnly);
    let ph = phase_coeff_frames(&wave, sr, &f24, 256, 128, PhaseFeat::PhaseOnly);
    assert_eq!(full[0].len(), 72); assert_eq!(amp[0].len(), 24); assert_eq!(ph[0].len(), 48);
    assert!(full.iter().all(|r| r.iter().all(|v| v.is_finite())));
}

#[test]
fn v6_perturbation_offsets_and_optimisers() {
    // Zero offsets = frozen behaviour exactly.
    let mut rng = Rng::new(5);
    let u: Vec<Vec<f64>> = (0..300).map(|_| vec![rng.normal() * 0.5]).collect();
    let f0 = Reservoir::new(1, Config { seed: 7, ..Default::default() }).run(&u, 0);
    let f1 = Reservoir::new(1, Config { seed: 7,
        freq_log_offsets: vec![0.0; 48], phase_offsets: vec![0.0; 48],
        ..Default::default() }).run(&u, 0);
    assert_eq!(f0, f1);
    // Non-zero offsets change features; freq offset scales the frequency.
    let r = Reservoir::new(1, Config { seed: 7,
        freq_log_offsets: vec![0.5; 48], ..Default::default() });
    let base = frequencies(FreqKind::Gamma, 48, 7, 0.005, 0.40);
    assert!((r.freqs[0] - base[0] * 0.5f64.exp()).abs() < 1e-12);
    let f2 = Reservoir::new(1, Config { seed: 7,
        phase_offsets: vec![0.3; 48], ..Default::default() }).run(&u, 0);
    assert!(f0.last().unwrap().iter().zip(f2.last().unwrap())
        .any(|(a, b)| (a - b).abs() > 1e-6));
    // Optimisers minimise a quadratic bowl (optimum at 0.3 in every coord).
    let bowl = |t: &[f64]| t.iter().map(|x| (x - 0.3).powi(2)).sum::<f64>();
    let bounds = vec![1.0; 20];
    let (t, f, n) = perturb_spsa(&mut |t| bowl(t), 20, 300, 0.05, 0.05, 1, &bounds);
    assert_eq!(n, 600); assert!(f < 0.5, "spsa bowl f={f} t0={}", t[0]);
    let (_t, f, n) = perturb_nes(&mut |t| bowl(t), 20, 60, 4, 0.1, 0.02, 1, &bounds);
    assert_eq!(n, 480); assert!(f < 0.5, "nes bowl f={f}");
    let active = vec![true; 20];
    let (_t, f, n) = perturb_evo11(&mut |t| bowl(t), 20, 400, 0.1, 1, &bounds, &active);
    assert_eq!(n, 400); assert!(f < 0.2, "evo11 bowl f={f}");
    // Masked evo11 leaves inactive coordinates at exactly 0.
    let mut mask = vec![false; 20]; mask[0] = true;
    let (t, _f, _n) = perturb_evo11(&mut |t| bowl(t), 20, 50, 0.1, 1, &bounds, &mask);
    assert!(t[1..].iter().all(|&x| x == 0.0));
}

#[test]
fn v7_cma_es_optimises_and_field_golden() {
    // CMA-ES on a 20-d ill-conditioned ellipsoid: must get far below
    // the theta=0 value and below a same-budget random search.
    let dim = 20;
    let bounds = vec![3.0; dim];
    let mut obj = |t: &[f64]| -> f64 {
        t.iter().enumerate().map(|(i, v)| {
            let scale = 10f64.powf(3.0 * i as f64 / (dim - 1) as f64);
            scale * (v - 0.5).powi(2)
        }).sum()
    };
    let f0 = obj(&vec![0.0; dim]);
    let (theta, f, used) = perturb_cma(&mut obj, dim, 601, 0.3, 42, &bounds);
    assert!(used <= 601 && used > 500, "used {used}");
    assert!(f < f0 * 0.05, "cma f {f} vs f0 {f0}"); // 601 evals, pop 12: CMA is budget-hungry
    assert!(theta.iter().all(|v| v.abs() <= 3.0));
    // sphere: CMA reaches near optimum
    let mut sphere = |t: &[f64]| t.iter().map(|v| (v - 0.3).powi(2)).sum::<f64>();
    let (_, f, _) = perturb_cma(&mut sphere, 10, 401, 0.5, 7, &vec![3.0; 10]);
    assert!(f < 0.01, "sphere f {f}"); // matches reference CMA at 401 evals
    // v0.5 derivative-matrix field: golden checksums from the
    // pre-optimisation DFT implementation (seed 999 NARMA).
    let (u, _y) = narma10(999, 3200);
    let feats = Reservoir::new(1, Config { seed: 999, ..Default::default() })
        .run(&u[..2200], 200);
    let s: f64 = feats[999].iter().sum();
    let sq: f64 = feats[999].iter().map(|v| v * v).sum();
    assert!((s - 13.771204988864).abs() < 1e-9, "sum {s}");
    assert!((sq - 28.488219999551).abs() < 1e-9, "sumsq {sq}");
}


#[test]
fn v14_ensemble_lamsel() {
    let (u, y) = narma10(999, 3200);
    let cfg = Config { seed: 999, ..Default::default() };
    let mut ens = ReservoirEnsemble::fit(1, &cfg, &u[..2200], &y[..2200], 200);
    assert_eq!(ens.member_count(), 4);
    let grid = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0];
    assert!(ens.lambdas().iter().all(|l| grid.contains(l)));
    // step() continues from end of training series (bench protocol):
    // member-1 lambda matches the V14 smoke lamsel choice on NARMA.
    let pred: Vec<f64> = u[2200..].iter().map(|x| ens.step(x)).collect();
    assert_eq!(pred.len(), 1000);
    assert!(pred.iter().all(|v| v.is_finite()));
    let yt = &y[2200..];
    let mean = yt.iter().sum::<f64>() / yt.len() as f64;
    let std = (yt.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / yt.len() as f64).sqrt();
    let nrmse = (pred.iter().zip(yt).map(|(p, t)| (p - t).powi(2)).sum::<f64>()
        / yt.len() as f64).sqrt() / std;
    assert!(nrmse < 0.30, "ensemble narma nrmse {nrmse}");
    // Determinism: refit gives identical predictions.
    let mut ens2 = ReservoirEnsemble::fit(1, &cfg, &u[..2200], &y[..2200], 200);
    let pred2: Vec<f64> = u[2200..].iter().map(|x| ens2.step(x)).collect();
    assert_eq!(pred, pred2);
    // predict_series resets and honours washout; consistent with step.
    let series = ens.predict_series(&u[..500], 200);
    assert_eq!(series.len(), 300);
    ens.reset();
    let manual: Vec<f64> = u[..500].iter().enumerate()
        .filter_map(|(t, x)| { let p = ens.step(x); if t >= 200 { Some(p) } else { None } })
        .collect();
    assert_eq!(series, manual);
}

#[test]
fn accuracy_mode_defaults_to_single() {
    assert_eq!(AccuracyMode::default(), AccuracyMode::Single);
    assert_eq!(Config::default().accuracy_mode, AccuracyMode::Single);
    assert_eq!(AccuracyMode::Single.member_count(), 1);
    assert_eq!(AccuracyMode::Single.compute_multiplier(), 1);
    assert!(!AccuracyMode::Single.is_ensemble());
    assert_eq!(AccuracyMode::Single.as_str(), "single");

    let (u, y) = narma10(999, 3200);
    let cfg = Config { seed: 999, ..Default::default() };
    let mut model = AccuracyModel::fit_default(1, &cfg, &u[..2200], &y[..2200], 200);
    assert_eq!(model.mode(), AccuracyMode::Single);
    assert_eq!(model.member_count(), 1);
    assert_eq!(model.compute_multiplier(), 1);
    assert_eq!(model.lambdas(), vec![SINGLE_READOUT_LAMBDA]);

    // Explicit Single and configured-default fits are the same model.
    let mut explicit = AccuracyModel::fit(
        1, &cfg, &u[..2200], &y[..2200], 200, AccuracyMode::Single);
    let pred: Vec<f64> = u[2200..].iter().map(|x| model.step(x)).collect();
    let explicit_pred: Vec<f64> = u[2200..].iter().map(|x| explicit.step(x)).collect();
    assert_eq!(pred, explicit_pred);
    assert!(pred.iter().all(|v| v.is_finite()));

    let series = model.predict_series(&u[..500], 200);
    assert_eq!(series.len(), 300);
    assert!(series.iter().all(|v| v.is_finite()));
}

#[test]
fn accuracy_mode_ensemble_is_opt_in_and_matches_v06() {
    assert_eq!(AccuracyMode::Ensemble.member_count(), 4);
    assert_eq!(AccuracyMode::Ensemble.compute_multiplier(), 4);
    assert!(AccuracyMode::Ensemble.is_ensemble());
    assert_eq!(AccuracyMode::Ensemble.as_str(), "ensemble");

    let (u, y) = narma10(999, 3200);
    // Ensemble happens only because the setting says so explicitly.
    let cfg = Config {
        seed: 999,
        accuracy_mode: AccuracyMode::Ensemble,
        ..Default::default()
    };
    let mut model = AccuracyModel::fit_configured(1, &cfg, &u[..2200], &y[..2200], 200);
    assert_eq!(model.mode(), AccuracyMode::Ensemble);
    assert_eq!(model.member_count(), 4);
    assert_eq!(model.compute_multiplier(), 4);
    let grid = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0];
    assert!(model.lambdas().iter().all(|l| grid.contains(l)));

    // Opt-in ensemble predictions are exactly the v0.6.0 ensemble's.
    let mut direct = ReservoirEnsemble::fit(1, &cfg, &u[..2200], &y[..2200], 200);
    assert_eq!(model.lambdas(), direct.lambdas());
    let pred: Vec<f64> = u[2200..].iter().map(|x| model.step(x)).collect();
    let direct_pred: Vec<f64> = u[2200..].iter().map(|x| direct.step(x)).collect();
    assert_eq!(pred, direct_pred);
    assert!(pred.iter().all(|v| v.is_finite()));
}

#[test]
fn regime_conditioned_steady_offset() {
    // Synthetic: monitored channels are a fixed function of regime
    // (RPM/load-like) plus tiny deterministic noise. A steady fault
    // offset must appear in conditioned residuals; a regime shift
    // with the same healthy relation must stay quieter.
    let series = |n: usize, scale: f64, offset: [f64; 2]| {
        let regime: Vec<Vec<f64>> = (0..n).map(|t| vec![
            scale * (t as f64 / 37.0).sin(),
            scale * (t as f64 / 53.0).cos(),
        ]).collect();
        let monitored: Vec<Vec<f64>> = regime.iter().enumerate().map(|(t, r)| vec![
            0.8 * r[0] + 0.3 * r[1] * r[1] + offset[0]
                + 0.01 * (t as f64 * 1.7).sin(),
            -0.5 * r[1] + 0.2 * r[0] * r[1] + offset[1]
                + 0.01 * (t as f64 * 2.3).cos(),
        ]).collect();
        (regime, monitored)
    };
    let (regime, monitored) = series(1000, 1.0, [0.0, 0.0]);
    let mut model = RegimeConditionedModel::fit(
        &Config::default(), &regime, &monitored, 100);
    assert_eq!(model.regime_dim, 2);
    assert_eq!(model.monitored_dim, 2);

    let median = |mut v: Vec<f64>| { v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2] };
    let (r_h, m_h) = series(600, 1.0, [0.0, 0.0]);
    let healthy = median(model.anomaly_scores(&r_h, &m_h, 100));
    let (r_f, m_f) = series(600, 1.0, [0.6, -0.4]);
    let fault = median(model.anomaly_scores(&r_f, &m_f, 100));
    assert!(fault > 5.0 * healthy, "fault {fault} vs healthy {healthy}");

    let resid = model.residuals(&r_f, &m_f, 100);
    let med0 = median(resid.iter().map(|r| r[0]).collect());
    assert!((med0 - 0.6).abs() < 0.15, "residual median {med0}");

    let (r_s, m_s) = series(600, 1.4, [0.0, 0.0]);
    let shifted = median(model.anomaly_scores(&r_s, &m_s, 100));
    assert!(shifted < fault, "shifted {shifted} vs fault {fault}");
}
