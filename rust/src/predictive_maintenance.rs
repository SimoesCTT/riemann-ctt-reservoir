//! Edge predictive-maintenance demo (synthetic, deterministic).
//!
//! A motor is sampled once per minute: vibration (mm/s RMS),
//! winding temperature (deg C) and current (A), all driven by a
//! daily load cycle. The reservoir is trained on healthy data only
//! to predict vibration from temperature + current (the channels a
//! bearing fault moves last). A slowly growing bearing fault then
//! raises vibration beyond what temperature/current explain, so the
//! prediction residual becomes an anomaly score. The alert
//! threshold is calibrated on held-out healthy data; an alert needs
//! a persistent run above threshold, which suppresses single-sample
//! noise spikes.
//!
//! This is a synthetic demonstration of the workflow, NOT field
//! validation: no real motor, sensor or failure data is involved,
//! and the lead time below is a property of the synthetic fault
//! ramp, not a promise for any real machine.

use crate::{AccuracyMode, AccuracyModel, Config, Rng};

/// One minute of motor telemetry.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MotorSample {
    /// Minutes since start.
    pub minute: usize,
    pub vibration_mm_s: f64,
    pub temperature_c: f64,
    pub current_a: f64,
    /// Synthetic fault severity 0.0 (healthy) to 1.0 (failure).
    pub fault_severity: f64,
}

/// Demo timeline (minutes). Train + calibration are healthy; the
/// fault starts part-way through the monitored window and reaches
/// severity 1.0 at `failure_minute`.
#[derive(Clone, Copy, Debug)]
pub struct DemoTimeline {
    pub train_minutes: usize,
    pub calibration_minutes: usize,
    pub fault_start_minute: usize,
    pub failure_minute: usize,
    pub total_minutes: usize,
}

impl Default for DemoTimeline {
    fn default() -> Self {
        Self {
            train_minutes: 3000,
            calibration_minutes: 1000,
            fault_start_minute: 4500,
            failure_minute: 5700,
            total_minutes: 6000,
        }
    }
}

/// Vibration level treated as failure in this demo (mm/s RMS).
pub const FAILURE_VIBRATION_MM_S: f64 = 7.0;
/// Consecutive minutes above threshold required to alert.
pub const ALERT_PERSISTENCE_MINUTES: usize = 12;

/// Deterministic synthetic motor series.
///
/// Healthy dynamics: a load cycle (period 1440 min plus a faster
/// 360 min component) drives current immediately, temperature with
/// thermal lag, and vibration through load plus a shaft harmonic.
/// Fault: severity ramps 0 -> 1 between fault start and failure;
/// vibration gains a growing bearing component, temperature and
/// current rise later and less (severity squared), so vibration
/// becomes unexplained by the other channels early in the drift.
pub fn generate_motor_series(seed: u64, timeline: &DemoTimeline) -> Vec<MotorSample> {
    let mut rng = Rng::new(seed ^ 0x4d4f_544f_525f_4445);
    let mut temperature = 58.0f64;
    (0..timeline.total_minutes)
        .map(|minute| {
            let t = minute as f64;
            let load = 0.55
                + 0.30 * (2.0 * std::f64::consts::PI * t / 1440.0).sin()
                + 0.15 * (2.0 * std::f64::consts::PI * t / 360.0 + 1.3).sin();
            let severity = if minute <= timeline.fault_start_minute {
                0.0
            } else if minute >= timeline.failure_minute {
                1.0
            } else {
                (minute - timeline.fault_start_minute) as f64
                    / (timeline.failure_minute - timeline.fault_start_minute) as f64
            };
            // Thermal lag: temperature chases load + fault heating.
            let temp_target = 42.0 + 34.0 * load + 14.0 * severity * severity;
            temperature += 0.02 * (temp_target - temperature);
            let current = 6.0 + 7.0 * load + 1.6 * severity * severity
                + 0.08 * rng.normal();
            let vibration = 1.1
                + 1.5 * load
                + 0.25 * (2.0 * std::f64::consts::PI * t / 47.0).sin()
                + 5.2 * severity.powf(1.5)
                + 0.06 * rng.normal();
            MotorSample {
                minute,
                vibration_mm_s: vibration,
                temperature_c: temperature + 0.15 * rng.normal(),
                current_a: current,
                fault_severity: severity,
            }
        })
        .collect()
}

fn model_input(s: &MotorSample) -> Vec<f64> {
    vec![(s.temperature_c - 62.0) / 10.0, (s.current_a - 10.0) / 3.0]
}
fn model_target(s: &MotorSample) -> f64 {
    s.vibration_mm_s - 2.0
}

/// Result of one demo run in one accuracy mode.
#[derive(Clone, Debug)]
pub struct MaintenanceReport {
    pub mode: AccuracyMode,
    pub members: usize,
    pub compute_multiplier: usize,
    /// Anomaly-score alert threshold (mm/s residual), calibrated on
    /// held-out healthy data as mean + 6 sigma.
    pub threshold_mm_s: f64,
    /// Healthy calibration residual RMSE (mm/s).
    pub healthy_rmse_mm_s: f64,
    /// Alerts raised before the fault started (false alerts).
    pub false_alerts: usize,
    /// First persistent alert minute, if any.
    pub alert_minute: Option<usize>,
    pub fault_start_minute: usize,
    pub failure_minute: usize,
    /// Minutes between alert and failure, if alerted in time.
    pub lead_time_minutes: Option<usize>,
    /// Largest anomaly score seen in the monitored window (mm/s).
    pub max_score_mm_s: f64,
    /// (minute, anomaly score mm/s) for the monitored window.
    pub scores: Vec<(usize, f64)>,
}

/// Train on healthy data, calibrate on held-out healthy data, then
/// monitor through the fault drift. Deterministic for a given seed.
pub fn run_predictive_maintenance_demo(
    seed: u64,
    mode: AccuracyMode,
) -> MaintenanceReport {
    let timeline = DemoTimeline::default();
    let series = generate_motor_series(seed, &timeline);
    let train_end = timeline.train_minutes;
    let calib_end = train_end + timeline.calibration_minutes;

    let inputs: Vec<Vec<f64>> = series.iter().map(model_input).collect();
    let targets: Vec<f64> = series.iter().map(model_target).collect();
    let cfg = Config { seed, ..Default::default() };
    let mut model = AccuracyModel::fit(
        2, &cfg, &inputs[..train_end], &targets[..train_end], 200, mode);

    // Calibration: held-out healthy residuals set the threshold.
    let mut calib_residuals = Vec::new();
    for i in train_end..calib_end {
        let predicted = model.step(&inputs[i]) + 2.0;
        calib_residuals.push((series[i].vibration_mm_s - predicted).abs());
    }
    let mean = calib_residuals.iter().sum::<f64>() / calib_residuals.len() as f64;
    let var = calib_residuals.iter().map(|r| (r - mean).powi(2)).sum::<f64>()
        / calib_residuals.len() as f64;
    let threshold = mean + 6.0 * var.sqrt();
    let healthy_rmse = (calib_residuals.iter().map(|r| r * r).sum::<f64>()
        / calib_residuals.len() as f64)
        .sqrt();

    // Monitor: persistent run above threshold raises the alert.
    let mut scores = Vec::new();
    let mut run_above = 0usize;
    let mut alert_minute = None;
    let mut false_alerts = 0usize;
    let mut in_false_alert = false;
    let mut max_score = 0.0f64;
    for i in calib_end..timeline.total_minutes {
        let predicted = model.step(&inputs[i]) + 2.0;
        let score = (series[i].vibration_mm_s - predicted).abs();
        max_score = max_score.max(score);
        scores.push((series[i].minute, score));
        if score > threshold {
            run_above += 1;
        } else {
            run_above = 0;
            in_false_alert = false;
        }
        if run_above >= ALERT_PERSISTENCE_MINUTES {
            if series[i].minute < timeline.fault_start_minute {
                if !in_false_alert {
                    false_alerts += 1;
                    in_false_alert = true;
                }
            } else if alert_minute.is_none() {
                // Alert is stamped at the start of the persistent run.
                alert_minute = Some(series[i].minute + 1 - ALERT_PERSISTENCE_MINUTES);
            }
        }
    }

    let lead_time_minutes = alert_minute.and_then(|a| {
        timeline.failure_minute.checked_sub(a)
    });
    MaintenanceReport {
        mode,
        members: model.member_count(),
        compute_multiplier: model.compute_multiplier(),
        threshold_mm_s: threshold,
        healthy_rmse_mm_s: healthy_rmse,
        false_alerts,
        alert_minute,
        fault_start_minute: timeline.fault_start_minute,
        failure_minute: timeline.failure_minute,
        lead_time_minutes,
        max_score_mm_s: max_score,
        scores,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn series_is_deterministic_and_fault_ramps() {
        let tl = DemoTimeline::default();
        let a = generate_motor_series(7, &tl);
        let b = generate_motor_series(7, &tl);
        assert_eq!(a, b);
        assert_eq!(a[tl.fault_start_minute].fault_severity, 0.0);
        assert_eq!(a[tl.failure_minute].fault_severity, 1.0);
        let healthy_vib: f64 = a[3000..4000].iter().map(|s| s.vibration_mm_s).sum::<f64>() / 1000.0;
        let failed_vib: f64 = a[5800..6000].iter().map(|s| s.vibration_mm_s).sum::<f64>() / 200.0;
        assert!(failed_vib > healthy_vib + 3.0, "{failed_vib} vs {healthy_vib}");
    }

    #[test]
    fn single_mode_alerts_before_failure_without_false_alerts() {
        let r = run_predictive_maintenance_demo(7, AccuracyMode::Single);
        assert_eq!(r.members, 1);
        assert_eq!(r.compute_multiplier, 1);
        assert_eq!(r.false_alerts, 0, "threshold {}", r.threshold_mm_s);
        let lead = r.lead_time_minutes.expect("must alert before failure");
        assert!(lead >= 60, "lead time only {lead} min");
        assert!(r.alert_minute.unwrap() >= r.fault_start_minute);
    }

    #[test]
    fn ensemble_mode_alerts_before_failure_without_false_alerts() {
        let r = run_predictive_maintenance_demo(7, AccuracyMode::Ensemble);
        assert_eq!(r.members, 4);
        assert_eq!(r.compute_multiplier, 4);
        assert_eq!(r.false_alerts, 0, "threshold {}", r.threshold_mm_s);
        let lead = r.lead_time_minutes.expect("must alert before failure");
        assert!(lead >= 60, "lead time only {lead} min");
    }
}
