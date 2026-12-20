import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "benchmarks"))
from ctt_reservoir import (GAMMA_ZEROS, CTTReservoir, ESNBaseline,  # noqa: E402
                           RidgeReadout, SpectralField, frequencies)


def test_gamma_table():
    assert len(GAMMA_ZEROS) == 128
    assert abs(GAMMA_ZEROS[0] - 14.1347251417) < 1e-6
    assert np.all(np.diff(GAMMA_ZEROS) > 0)


def test_frequency_variants():
    for kind in ["gamma", "log", "random", "shuffled"]:
        f = frequencies(kind, 48, seed=1)
        assert len(f) == 48 and f.min() >= 0.005 and f.max() <= 0.40 + 1e-9
    g = frequencies("gamma", 48)
    s = frequencies("shuffled", 48, seed=1)
    assert np.allclose(np.sort(g), np.sort(s))  # same set, permuted


def test_field_divergence_free_and_bounded():
    field = SpectralField(n=6)
    rng = np.random.default_rng(0)
    for _ in range(50):
        forcing = (rng.standard_normal((3, 6, 6, 6))
                   + 1j * rng.standard_normal((3, 6, 6, 6)))
        w_hat = field.step(forcing)
    kdotw = np.sum(field.k * w_hat, axis=0)
    assert np.max(np.abs(kdotw)) < 1e-8
    assert np.isfinite(w_hat).all()


def test_reservoir_echo_state_and_determinism():
    rng = np.random.default_rng(2)
    u = rng.standard_normal((400, 1)) * 0.5
    r1, r2 = CTTReservoir(1, seed=3), CTTReservoir(1, seed=3)
    f1 = r1.run(u)
    # Perturbed initial state must wash out (echo-state property).
    r2.z[:] = 5 + 5j
    r2.field.omega_hat[:] = 2 + 1j
    f2 = np.array([r2.step(u[t]) for t in range(len(u))])
    assert np.max(np.abs(f1[-1] - f2[-1])) < 1e-3
    r3 = CTTReservoir(1, seed=3)
    assert np.allclose(f1, r3.run(u))


def test_readout_learns_linear_task():
    rng = np.random.default_rng(4)
    u = rng.uniform(0, 0.5, (1500, 1))
    uu = u.ravel()
    y = 0.5 * uu + 0.3 * np.roll(uu, 1) + 0.2 * np.roll(uu, 2)
    model = CTTReservoir(1, seed=0)
    feats = model.run(u, washout=100)
    readout = RidgeReadout().fit(feats[:1000], y[100:1100])
    pred = readout.predict(feats[1000:]).ravel()
    nrmse = np.sqrt(np.mean((pred - y[1100:]) ** 2)) / np.std(y[1100:])
    assert nrmse < 0.35


def test_esn_baseline_runs():
    esn = ESNBaseline(2, seed=0)
    feats = esn.run(np.random.default_rng(0).standard_normal((100, 2)))
    assert feats.shape == (100, 256) and np.isfinite(feats).all()


def test_gamma_log_and_modes():
    for kind in ["gamma_log", "shuffled_log", "random_log"]:
        f = frequencies(kind, 48, seed=1)
        assert len(f) == 48 and f.min() >= 0.005 and f.max() <= 0.40 + 1e-9
    g = frequencies("gamma_log", 48)
    s = frequencies("shuffled_log", 48, seed=1)
    assert np.allclose(np.sort(g), np.sort(s))
    u = np.random.default_rng(0).standard_normal((60, 3)) * 0.3
    for kw in [dict(mode="osc_only"), dict(mode="field_only"),
               dict(quad=True), dict(substeps=2), dict(damping=("q", 5.0))]:
        m = CTTReservoir(3, freq_kind="gamma_log", **kw)
        feats = m.run(u)
        assert feats.shape == (60, m.feature_dim)
        assert np.isfinite(feats).all()


def test_assignment_and_phase_controls():
    base = CTTReservoir(3, freq_kind="gamma", seed=5)
    perm = CTTReservoir(3, freq_kind="gamma", seed=5, permute_freqs=True)
    # Same frequency set, different assignment; input rows/forcing draws
    # untouched (only the freq-to-index pairing changed).
    assert np.allclose(np.sort(base.freqs), np.sort(perm.freqs))
    assert not np.allclose(base.freqs, perm.freqs)
    assert np.allclose(base.w_in, perm.w_in)
    assert np.allclose(base.forcing_map, perm.forcing_map)
    # Independent permutation streams give independent assignments.
    perm2 = CTTReservoir(3, freq_kind="gamma", seed=5, permute_freqs=True,
                         perm_seed=5 + 9002)
    assert not np.allclose(perm.freqs, perm2.freqs)
    # Works for log too (log set, permuted assignment).
    logp = CTTReservoir(3, freq_kind="log", seed=5, permute_freqs=True)
    assert np.allclose(np.sort(logp.freqs), frequencies("log", 48))
    # Random phases: same weight magnitudes, different phases, same freqs.
    rp = CTTReservoir(3, freq_kind="gamma", seed=5, phase_mode="random")
    assert np.allclose(np.abs(base.w_in), np.abs(rp.w_in))
    assert not np.allclose(base.w_in, rp.w_in)
    assert np.allclose(base.freqs, rp.freqs)
    u = np.random.default_rng(0).standard_normal((40, 3)) * 0.3
    for m in (perm, perm2, logp, rp):
        feats = m.run(u)
        assert feats.shape == (40, m.feature_dim)
        assert np.isfinite(feats).all()


def test_phase_native_audio_features():
    from fsdd import (analytic_waveform_features, complex_mel_features,
                      mag_dphase_features)
    sr = 8000
    t = np.arange(sr) / sr
    x = np.cos(2 * np.pi * 440 * t)
    f = analytic_waveform_features(x, decim=1)
    assert np.max(np.abs(f[100:-100, 0] - x[100:-100])) < 1e-6
    assert abs(f[100:-100, 2].mean() - 1.0) < 1e-6  # unit envelope
    assert analytic_waveform_features(x, decim=32).shape == (250, 3)
    cm = complex_mel_features(x, sr)
    cmm = complex_mel_features(x, sr, with_mag=True)
    md = mag_dphase_features(x, sr)
    assert cm.shape[1] == 48 and cmm.shape[1] == 72 and md.shape[1] == 72
    assert cm.shape[0] == cmm.shape[0] == md.shape[0]
    for a in (cm, cmm, md):
        assert np.isfinite(a).all()
    # Phase is really carried: time-shifting the waveform changes the
    # complex-mel features beyond a magnitude-only representation.
    xs = np.roll(x, 37)
    assert not np.allclose(cm, complex_mel_features(xs, sr))


def test_coh_stride():
    u = np.random.default_rng(0).standard_normal((40, 2)) * 0.3
    a = CTTReservoir(2, seed=1, quad=True)
    b = CTTReservoir(2, seed=1, quad=True, coh_stride=24)
    fa, fb = a.run(u), b.run(u)
    assert fa.shape == fb.shape == (40, a.feature_dim)
    assert np.isfinite(fb).all() and not np.allclose(fa, fb)
    # Default stride reproduces v2 neighbour coherence exactly.
    c = CTTReservoir(2, seed=1, quad=True, coh_stride=1)
    assert np.allclose(fa, c.run(u))


def test_regime_conditioned_steady_offset():
    from ctt_reservoir import RegimeConditionedModel
    rng = np.random.default_rng(11)
    t = np.arange(1600)
    regime = np.column_stack([np.sin(t / 37.0), np.cos(t / 53.0)])
    monitored = np.column_stack([
        0.8 * regime[:, 0] + 0.3 * regime[:, 1] ** 2,
        -0.5 * regime[:, 1] + 0.2 * regime[:, 0] * regime[:, 1],
    ]) + rng.normal(0, 0.01, (1600, 2))
    model = RegimeConditionedModel(seed=0, washout=100).fit(
        regime[:1000], monitored[:1000])
    healthy = model.anomaly_scores(regime[1000:], monitored[1000:])
    # Steady fault offset the regime does not explain.
    fault = monitored[1000:] + np.array([0.6, -0.4])
    fault_scores = model.anomaly_scores(regime[1000:], fault)
    assert np.median(fault_scores) > 5 * np.median(healthy)
    resid = model.residuals(regime[1000:], fault)
    assert abs(np.median(resid[:, 0]) - 0.6) < 0.15
    # Regime shift with the same healthy relation stays quiet.
    regime2 = regime[1000:] * 1.4
    monitored2 = np.column_stack([
        0.8 * regime2[:, 0] + 0.3 * regime2[:, 1] ** 2,
        -0.5 * regime2[:, 1] + 0.2 * regime2[:, 0] * regime2[:, 1],
    ])
    shifted = model.anomaly_scores(regime2, monitored2)
    assert np.median(shifted) < np.median(fault_scores)
