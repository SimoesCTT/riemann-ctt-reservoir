use riemann_ctt_reservoir::{AccuracyMode, AccuracyModel, Config, narma10};

fn main() {
    let (inputs, targets) = narma10(999, 3200);
    let cfg = Config { seed: 999, ..Default::default() };

    // Default: one reservoir, fixed-lambda readout, 1x compute.
    let mut single = AccuracyModel::fit_default(
        1, &cfg, &inputs[..2200], &targets[..2200], 200);
    let single_next = single.step(&inputs[2200]);
    println!(
        "mode={} members={} compute={}x lambdas={:?} next={:.6}",
        single.mode().as_str(),
        single.member_count(),
        single.compute_multiplier(),
        single.lambdas(),
        single_next,
    );

    // Opt-in only: four reservoirs, lambda-selected readouts, mean
    // prediction, roughly 4x compute. Use when forecast errors cost
    // more than the extra compute.
    let mut ensemble = AccuracyModel::fit(
        1, &cfg, &inputs[..2200], &targets[..2200], 200,
        AccuracyMode::Ensemble);
    let ensemble_next = ensemble.step(&inputs[2200]);
    println!(
        "mode={} members={} compute={}x lambdas={:?} next={:.6}",
        ensemble.mode().as_str(),
        ensemble.member_count(),
        ensemble.compute_multiplier(),
        ensemble.lambdas(),
        ensemble_next,
    );
}
