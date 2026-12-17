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
