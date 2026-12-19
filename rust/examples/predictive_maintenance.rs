//! Edge predictive-maintenance demo CLI.
//!
//! Usage:
//!   cargo run --release --example predictive_maintenance
//!   cargo run --release --example predictive_maintenance -- --seed 7 --csv scores.csv
//!
//! Synthetic deterministic motor (vibration / temperature /
//! current, 1 sample/minute). Healthy-only training, threshold
//! calibrated on held-out healthy data, then a bearing-fault drift
//! is monitored. NOT field validation.

use riemann_ctt_reservoir::predictive_maintenance::run_predictive_maintenance_demo;
use riemann_ctt_reservoir::AccuracyMode;
use std::io::Write;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut seed: u64 = 7;
    let mut csv_path: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--seed" => {
                seed = args.get(i + 1).and_then(|s| s.parse().ok()).unwrap_or(7);
                i += 2;
            }
            "--csv" => {
                csv_path = args.get(i + 1).cloned();
                i += 2;
            }
            other => {
                eprintln!("unknown argument: {other} (expected --seed N or --csv PATH)");
                std::process::exit(2);
            }
        }
    }

    println!("Riemann-CTT edge predictive-maintenance demo (synthetic, seed {seed})");
    println!("Motor sampled 1/min: vibration mm/s, temperature C, current A.");
    println!("Train 3000 min healthy, calibrate 1000 min healthy, monitor fault drift.");
    println!("Fault starts minute 4500, failure minute 5700. Not field-validated.\n");

    let mut csv = String::from("minute,single_score_mm_s,ensemble_score_mm_s\n");
    let mut reports = Vec::new();
    for mode in [AccuracyMode::Single, AccuracyMode::Ensemble] {
        let r = run_predictive_maintenance_demo(seed, mode);
        println!(
            "mode={} members={} compute={}x healthy_rmse={:.3} mm/s threshold={:.3} mm/s",
            r.mode.as_str(), r.members, r.compute_multiplier,
            r.healthy_rmse_mm_s, r.threshold_mm_s);
        println!(
            "  false_alerts={} alert_minute={} lead_time={} max_score={:.3} mm/s",
            r.false_alerts,
            r.alert_minute.map(|m| m.to_string()).unwrap_or_else(|| "none".into()),
            r.lead_time_minutes
                .map(|m| format!("{} min ({:.1} h)", m, m as f64 / 60.0))
                .unwrap_or_else(|| "none".into()),
            r.max_score_mm_s);
        reports.push(r);
    }
    if let Some(path) = csv_path {
        for (idx, (minute, single)) in reports[0].scores.iter().enumerate() {
            let ensemble = reports[1].scores.get(idx).map(|(_, s)| *s).unwrap_or(0.0);
            csv.push_str(&format!("{minute},{single:.4},{ensemble:.4}\n"));
        }
        let mut f = std::fs::File::create(&path).expect("create csv");
        f.write_all(csv.as_bytes()).expect("write csv");
        println!("\nAnomaly scores written to {path}");
    }
    println!("\nSingle = cheap edge default. Ensemble = opt-in accuracy mode");
    println!("when a missed fault costs more than ~4x compute.");
}
