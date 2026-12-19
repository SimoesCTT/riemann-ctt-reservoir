//! Real-data bearing benchmark runner (PROTOCOL_REAL_DATA.md).
//!
//! Reads a feature CSV produced by
//! benchmarks/extract_real_bearing_features.py:
//!   series,failed,hours,target,in0,in1,in2
//! (`in1`/`in2` may be empty for 1-input series; `target` is
//! log RMS vibration; inputs are peer log RMS for IMS or
//! temperature z-score for FEMTO.)
//!
//! Fixed protocol: 30% train / 10% calibration / 60% monitor,
//! washout 50, threshold calibration mean + 6 sigma, persistent
//! alert run given as argv[2], seeds 7/42/123, Single vs
//! Ensemble, plus a log-RMS level-threshold baseline.
//! Output: TSV, one row per series/mode/seed.

use riemann_ctt_reservoir::{AccuracyMode, AccuracyModel, Config};
use std::collections::BTreeMap;

struct Series {
    failed: bool,
    hours: Vec<f64>,
    target: Vec<f64>,
    inputs: Vec<Vec<f64>>,
}

fn alert_stats(scores: &[f64], hours: &[f64], threshold: f64,
               persistence: usize, total_hours: f64)
    -> (Option<f64>, usize, usize) {
    // Returns (first alert hour, episodes, early episodes).
    let mut run = 0usize;
    let mut in_episode = false;
    let mut first: Option<f64> = None;
    let mut episodes = 0usize;
    let mut early = 0usize;
    for i in 0..scores.len() {
        if scores[i] > threshold {
            run += 1;
        } else {
            run = 0;
            in_episode = false;
        }
        if run >= persistence && !in_episode {
            in_episode = true;
            episodes += 1;
            let start = hours[i + 1 - persistence];
            if first.is_none() { first = Some(start); }
            if start < 0.75 * total_hours { early += 1; }
        }
    }
    (first, episodes, early)
}

fn mean_sd(v: &[f64]) -> (f64, f64) {
    let m = v.iter().sum::<f64>() / v.len() as f64;
    let var = v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / v.len() as f64;
    (m, var.sqrt())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = &args[1];
    let persistence: usize = args[2].parse().expect("persistence");
    // Optional: train_series ("-" = per-series), train_pct,
    // calib_pct, washout, monitor_washout.
    let train_series = args.get(3).cloned().unwrap_or_else(|| "-".into());
    let train_pct: usize = args.get(4).map(|x| x.parse().unwrap()).unwrap_or(30);
    let calib_pct: usize = args.get(5).map(|x| x.parse().unwrap()).unwrap_or(10);
    let washout: usize = args.get(6).map(|x| x.parse().unwrap()).unwrap_or(50);
    let monitor_washout: usize =
        args.get(7).map(|x| x.parse().unwrap()).unwrap_or(0);
    let text = std::fs::read_to_string(path).expect("read csv");
    let mut all: BTreeMap<String, Series> = BTreeMap::new();
    for (ln, line) in text.lines().enumerate() {
        if ln == 0 || line.trim().is_empty() { continue; }
        let f: Vec<&str> = line.split(',').collect();
        let s = all.entry(f[0].to_string()).or_insert(Series {
            failed: f[1] == "1", hours: vec![], target: vec![], inputs: vec![],
        });
        s.hours.push(f[2].parse().unwrap());
        s.target.push(f[3].parse().unwrap());
        s.inputs.push(f[4..].iter().filter(|x| !x.is_empty())
            .map(|x| x.parse().unwrap()).collect());
    }
    println!("series\tfailed\tn\tmode\tseed\tcalib_rmse\tthreshold\tfirst_alert_h\tlead_h\tepisodes\tearly_episodes");
    for (name, s) in &all {
        let n = s.target.len();
        let total_hours = *s.hours.last().unwrap();
        let dim = s.inputs[0].len();
        let (tr, train_end, calib_end) = if train_series == "-" {
            (s, n * train_pct / 100,
             n * train_pct / 100 + n * calib_pct / 100)
        } else {
            let tr = &all[&train_series];
            let tn = tr.target.len();
            (tr, tn * train_pct / 100,
             tn * train_pct / 100 + tn * calib_pct / 100)
        };
        let monitor_start = if train_series == "-" || *name == train_series {
            calib_end
        } else { 0 };
        for mode in [AccuracyMode::Single, AccuracyMode::Ensemble] {
            for seed in [7u64, 42, 123] {
                let cfg = Config { seed, ..Default::default() };
                let mut model = AccuracyModel::fit(
                    dim, &cfg, &tr.inputs[..train_end],
                    &tr.target[..train_end], washout, mode);
                let calib: Vec<f64> = (train_end..calib_end).map(|i| {
                    (tr.target[i] - model.step(&tr.inputs[i])).abs()
                }).collect();
                let (m, sd) = mean_sd(&calib);
                let threshold = m + 6.0 * sd;
                let rmse = (calib.iter().map(|r| r * r).sum::<f64>()
                    / calib.len() as f64).sqrt();
                if monitor_start == 0 { model.reset(); }
                let mut scores = Vec::new();
                let mut score_hours = Vec::new();
                for i in monitor_start..n {
                    let score = (s.target[i] - model.step(&s.inputs[i])).abs();
                    if i - monitor_start >= monitor_washout {
                        scores.push(score);
                        score_hours.push(s.hours[i]);
                    }
                }
                let (first, eps, early) = alert_stats(
                    &scores, &score_hours, threshold,
                    persistence, total_hours);
                println!("{}\t{}\t{}\t{}\t{}\t{:.4}\t{:.4}\t{}\t{}\t{}\t{}",
                    name, s.failed as u8, n, mode.as_str(), seed,
                    rmse, threshold,
                    first.map(|x| format!("{x:.2}")).unwrap_or_default(),
                    first.map(|x| format!("{:.2}", total_hours - x))
                        .unwrap_or_default(),
                    eps, early);
            }
        }
        let calib = &tr.target[train_end..calib_end];
        let (m, sd) = mean_sd(calib);
        let threshold = m + 6.0 * sd;
        let start = monitor_start + monitor_washout;
        let (first, eps, early) = alert_stats(
            &s.target[start..], &s.hours[start..],
            threshold, persistence, total_hours);
        println!("{}\t{}\t{}\tbaseline_rms\t-\t{:.4}\t{:.4}\t{}\t{}\t{}\t{}",
            name, s.failed as u8, n, sd, threshold,
            first.map(|x| format!("{x:.2}")).unwrap_or_default(),
            first.map(|x| format!("{:.2}", total_hours - x))
                .unwrap_or_default(),
            eps, early);
    }
}
