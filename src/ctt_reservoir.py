"""Riemann-CTT reservoir: zeta-zero resonator bank + spectral fluid field.

Architecture (prototype, measured results in RESULTS.md):
  input -> complex oscillator bank tuned to Riemann zeta-zero heights gamma_n
        -> forcing of a 3-component vorticity field on a periodic grid
        -> pseudo-spectral Navier-Stokes-style step (Biot-Savart velocity
           recovery, advection + vortex stretching, divergence-free
           projection, exact diffusion, 2/3 dealiasing)
        -> linear ridge readout (the only trained part)

Frequency variants for ablation: 'gamma' (zeta zeros), 'log' (log-spaced),
'random' (uniform random), 'shuffled' (gamma set, assignment permuted).
Only numpy is required.
"""
from __future__ import annotations

import numpy as np

# Imaginary parts gamma_n of the first 128 non-trivial Riemann zeta zeros
# (standard tabulated values, generated with mpmath zetazero).
GAMMA_ZEROS = np.array([
    14.1347251417, 21.0220396388, 25.0108575801, 30.4248761259,
    32.9350615877, 37.5861781588, 40.9187190121, 43.3270732809,
    48.0051508812, 49.7738324777, 52.9703214777, 56.4462476971,
    59.3470440026, 60.8317785246, 65.1125440481, 67.0798105295,
    69.5464017112, 72.0671576745, 75.7046906991, 77.1448400689,
    79.3373750202, 82.9103808541, 84.7354929805, 87.4252746131,
    88.8091112076, 92.4918992706, 94.6513440405, 95.8706342282,
    98.8311942182, 101.3178510057, 103.7255380405, 105.4466230523,
    107.1686111843, 111.0295355432, 111.8746591770, 114.3202209155,
    116.2266803209, 118.7907828660, 121.3701250024, 122.9468292936,
    124.2568185543, 127.5166838796, 129.5787042000, 131.0876885309,
    133.4977372030, 134.7565097534, 138.1160420545, 139.7362089521,
    141.1237074040, 143.1118458076, 146.0009824868, 147.4227653426,
    150.0535204208, 150.9252576122, 153.0246938112, 156.1129092942,
    157.5975918176, 158.8499881714, 161.1889641376, 163.0307096872,
    165.5370691879, 167.1844399782, 169.0945154156, 169.9119764794,
    173.4115365196, 174.7541915234, 176.4414342977, 178.3774077761,
    179.9164840203, 182.2070784844, 184.8744678484, 185.5987836777,
    187.2289225835, 189.4161586560, 192.0266563607, 193.0797266038,
    195.2653966795, 196.8764818410, 198.0153096763, 201.2647519437,
    202.4935945141, 204.1896718031, 205.3946972022, 207.9062588878,
    209.5765097169, 211.6908625954, 213.3479193597, 214.5470447835,
    216.1695385083, 219.0675963490, 220.7149188393, 221.4307055547,
    224.0070002546, 224.9833246696, 227.4214442797, 229.3374133055,
    231.2501887005, 231.9872352532, 233.6934041789, 236.5242296658,
    237.7698204809, 239.5554775733, 241.0491577962, 242.8232719342,
    244.0708984971, 247.1369900749, 248.1019900601, 249.5736896447,
    251.0149477950, 253.0699867480, 255.3062564549, 256.3807136944,
    258.6104394915, 259.8744069897, 260.8050845046, 263.5738939049,
    265.5578518389, 266.6149737815, 267.9219150828, 269.9704490240,
    271.4940556416, 273.4596091884, 275.5874926493, 276.4520495031,
    278.2507435298, 279.2292509277, 282.4651147651, 283.2111857332,
], dtype=float)


def frequencies(kind: str, n: int, seed: int = 0,
                f_lo: float = 0.005, f_hi: float = 0.40) -> np.ndarray:
    """Resonator frequencies in cycles/step, mapped into [f_lo, f_hi].

    'gamma' is the legacy linear map. 'gamma_log' maps log(gamma) linearly
    onto log(f): resonator banks are normally spaced in log-frequency, and
    this preserves the irregular *ratios* between consecutive zero heights
    instead of crushing the low end. 'shuffled_log' is the same frequency
    set with assignment permuted; 'random_log' draws uniformly in log-f,
    the fair random competitor to a log-spaced bank.
    """
    if kind in ("gamma", "shuffled"):
        g = GAMMA_ZEROS[:n].copy()
        lo, hi = g.min(), g.max()
        if kind == "shuffled":
            np.random.default_rng(seed + 777).shuffle(g)
        return f_lo + (f_hi - f_lo) * (g - lo) / (hi - lo)
    if kind in ("gamma_log", "shuffled_log"):
        g = GAMMA_ZEROS[:n].copy()
        lg = np.log(g)
        lo, hi = lg.min(), lg.max()
        if kind == "shuffled_log":
            np.random.default_rng(seed + 777).shuffle(lg)
        return np.exp(np.log(f_lo)
                      + (np.log(f_hi) - np.log(f_lo)) * (lg - lo) / (hi - lo))
    if kind == "log":
        return np.exp(np.linspace(np.log(f_lo), np.log(f_hi), n))
    if kind == "random":
        return np.sort(np.random.default_rng(seed + 555).uniform(f_lo, f_hi, n))
    if kind == "random_log":
        rng = np.random.default_rng(seed + 555)
        return np.sort(np.exp(rng.uniform(np.log(f_lo), np.log(f_hi), n)))
    raise ValueError(f"unknown frequency kind: {kind!r}")


class SpectralField:
    """Vorticity field omega (3, N, N, N), periodic, pseudo-spectral step."""

    def __init__(self, n: int = 6, alpha: float = 0.03, dt: float = 0.35):
        self.n, self.alpha, self.dt = n, alpha, dt
        k1 = np.fft.fftfreq(n, d=1.0 / n)  # integer wavenumbers
        kx, ky, kz = np.meshgrid(k1, k1, k1, indexing="ij")
        self.k = np.stack([kx, ky, kz]).astype(float)
        self.k2 = np.sum(self.k ** 2, axis=0)
        self.k2_safe = np.where(self.k2 == 0, 1.0, self.k2)
        # 2/3 dealiasing on raw integer wavenumbers (the NS app's mask bug,
        # comparing |2*pi*fftfreq| < 2/3, is deliberately not reproduced).
        kmax = n // 3
        self.dealias = ((np.abs(kx) <= kmax) & (np.abs(ky) <= kmax)
                        & (np.abs(kz) <= kmax))
        self.diffusion = np.exp(-alpha * self.k2 * dt)
        self.omega_hat = np.zeros((3, n, n, n), dtype=complex)
        self._feat_mask = (self.k2 > 0) & (self.k2 <= 5)

    def reset(self):
        self.omega_hat[:] = 0

    def _project(self, v_hat):
        kdotv = np.sum(self.k * v_hat, axis=0) / self.k2_safe
        out = v_hat - self.k * kdotv[None]
        out[:, 0, 0, 0] = 0
        return out

    def step(self, forcing_hat=None):
        n, dt = self.n, self.dt
        w_hat = self.omega_hat
        # Velocity from vorticity: u_hat = i (k x omega_hat) / |k|^2
        u_hat = 1j * np.cross(self.k, w_hat, axis=0) / self.k2_safe[None]
        u_hat[:, 0, 0, 0] = 0
        u = np.fft.ifftn(u_hat, axes=(1, 2, 3)).real
        w = np.fft.ifftn(w_hat, axes=(1, 2, 3)).real
        # Nonlinear term: -(u.grad)omega + (omega.grad)u  (advection+stretching)
        # Batched spectral derivatives: dw[i,j] = d omega_i / d x_j.
        dw = np.fft.ifftn(1j * self.k[None] * w_hat[:, None],
                          axes=(2, 3, 4)).real
        du = np.fft.ifftn(1j * self.k[None] * u_hat[:, None],
                          axes=(2, 3, 4)).real
        nonlin = (np.einsum("j...,ij...->i...", w, du)
                  - np.einsum("j...,ij...->i...", u, dw))
        rhs_hat = np.fft.fftn(nonlin, axes=(1, 2, 3))
        if forcing_hat is not None:
            rhs_hat = rhs_hat + forcing_hat
        w_hat = (w_hat + dt * rhs_hat) * self.diffusion[None]
        w_hat = self._project(w_hat)
        w_hat = w_hat * self.dealias[None]
        # Hard bound: keeps the reservoir in the echo-state regime.
        norm = np.sqrt(np.mean(np.abs(w_hat) ** 2))
        if norm > 4.0:
            w_hat *= 4.0 / norm
        self.omega_hat = w_hat
        return w_hat

    def features(self) -> np.ndarray:
        # Low-mode spectral amplitudes (real+imag): compact, phase-native.
        vals = self.omega_hat[:, self._feat_mask] / self.n ** 3
        return np.concatenate([vals.real.ravel(), vals.imag.ravel()])


class CTTReservoir:
    """mode: 'full' (oscillators+field), 'osc_only', 'field_only'.
    substeps: field layers evolved per input step (forcing split evenly).
    quad: append |z|^2 and neighbour phase-coherence features.
    damping: 'legacy' radius, or ('q', Q) constant-Q resonators,
             radius = exp(-pi*f/Q)  (decay per cycle independent of f).
    phase_mode: 'golden' (golden-angle phase by oscillator index, the
             v1/v2 default) or 'random' (uniform random phase per
             oscillator, drawn from a separate stream so input-weight
             magnitudes and forcing draws are unchanged).
    permute_freqs: permute the frequency assignment against the fixed
             per-index phases / input rows / forcing columns / coherence
             neighbours, with permutation stream perm_seed (default
             seed+9001). Same frequency set, randomised assignment; works
             for any freq_kind (unlike the built-in 'shuffled', whose
             permutation stream is seed+777).
    coh_stride: quad coherence pairs oscillator i with i+coh_stride
             (mod n_osc), i=0..n_osc-2. Default 1 (index neighbours,
             v2). V3 diagnostic: with ordered frequencies stride 1 pairs
             adjacent frequencies (redundant coherence features), which
             is why permuted assignment beat ordered on NARMA-10;
             a large stride pairs distant frequencies instead.
    """

    def __init__(self, input_dim: int, n_osc: int = 48, grid: int = 6,
                 alpha: float = 0.03, freq_kind: str = "gamma",
                 input_gain: float = 1.0, forcing_gain: float = 6.0,
                 field_weight: float = 1.0, seed: int = 0,
                 mode: str = "full", substeps: int = 1, quad: bool = False,
                 damping="legacy", f_lo: float = 0.005, f_hi: float = 0.40,
                 phase_mode: str = "golden", permute_freqs: bool = False,
                 perm_seed: int = None, coh_stride: int = 1):
        assert mode in ("full", "osc_only", "field_only")
        assert phase_mode in ("golden", "random")
        self.input_dim, self.n_osc = input_dim, n_osc
        self.field_weight = field_weight
        self.forcing_gain = forcing_gain
        self.mode, self.substeps, self.quad = mode, substeps, quad
        self.coh_stride = coh_stride
        self._coh_j = (np.arange(n_osc - 1) + coh_stride) % n_osc
        rng = np.random.default_rng(seed)
        freqs = frequencies(freq_kind, n_osc, seed=seed, f_lo=f_lo, f_hi=f_hi)
        if permute_freqs:
            stream = seed + 9001 if perm_seed is None else perm_seed
            np.random.default_rng(stream).shuffle(freqs)
        self.freqs = freqs
        if isinstance(damping, tuple) and damping[0] == "q":
            radius = np.exp(-np.pi * freqs / damping[1])
            radius = np.minimum(radius, 0.999)
        else:
            radius = np.exp(-(0.03 + 0.15 * freqs))
        self.poles = radius * np.exp(2j * np.pi * freqs)
        if phase_mode == "random":
            phase = np.exp(1j * np.random.default_rng(seed + 5555).uniform(
                0, 2 * np.pi, n_osc))
        else:
            phase = np.exp(1j * np.arange(n_osc) * 2.399963)  # golden angle
        w = rng.standard_normal((n_osc, input_dim)) / np.sqrt(input_dim)
        self.w_in = input_gain * phase[:, None] * w
        self.field = SpectralField(n=grid, alpha=alpha)
        k1 = np.fft.fftfreq(grid, d=1.0 / grid)
        modes = [(i, j, l) for i in range(grid) for j in range(grid)
                 for l in range(grid)
                 if 0 < (k1[i] ** 2 + k1[j] ** 2 + k1[l] ** 2) <= 2]
        self.modes = modes
        self._mode_idx = np.array([(c, i, j, l) for (i, j, l) in modes
                                   for c in range(3)])
        m = (rng.standard_normal((3 * len(modes), n_osc))
             + 1j * rng.standard_normal((3 * len(modes), n_osc)))
        self.forcing_map = m / np.sqrt(n_osc)
        # field_only: forcing projected straight from the input.
        mi = (rng.standard_normal((3 * len(modes), input_dim))
              + 1j * rng.standard_normal((3 * len(modes), input_dim)))
        self.forcing_map_in = mi / np.sqrt(input_dim)
        self.z = np.zeros(n_osc, dtype=complex)

    def reset(self):
        self.z[:] = 0
        self.field.reset()

    @property
    def feature_dim(self) -> int:
        d = self.input_dim
        if self.mode != "field_only":
            d += 2 * self.n_osc + (2 * self.n_osc - 1 if self.quad else 0)
        if self.mode != "osc_only":
            d += 6 * int(self.field._feat_mask.sum())
        return d

    def step(self, u: np.ndarray) -> np.ndarray:
        u = np.asarray(u, dtype=float).ravel()
        parts = [u]
        if self.mode != "field_only":
            self.z = self.poles * self.z + self.w_in @ u
            self.z = self.z / (1.0 + 0.05 * np.abs(self.z))
            parts += [self.z.real, self.z.imag]
            if self.quad:
                parts.append(np.abs(self.z) ** 2)
                coh = self.z[:-1] * np.conj(self.z[self._coh_j])
                parts.append(coh.real)
        if self.mode != "osc_only":
            if self.mode == "field_only":
                f = self.forcing_map_in @ u
            else:
                f = self.forcing_map @ self.z
            forcing_hat = np.zeros_like(self.field.omega_hat)
            idx = self._mode_idx
            forcing_hat[idx[:, 0], idx[:, 1], idx[:, 2], idx[:, 3]] = \
                self.forcing_gain * f / self.substeps
            for _ in range(self.substeps):
                self.field.step(forcing_hat)
            parts.append(self.field_weight * self.field.features())
        return np.concatenate(parts)

    def run(self, inputs: np.ndarray, washout: int = 0) -> np.ndarray:
        """inputs: (T, input_dim) -> features (T-washout, feature_dim)."""
        self.reset()
        out = []
        for t in range(len(inputs)):
            feat = self.step(inputs[t])
            if t >= washout:
                out.append(feat)
        return np.array(out)


class ESNBaseline:
    """Classic echo-state network, comparable state size."""

    def __init__(self, input_dim: int, n_units: int = 256,
                 spectral_radius: float = 0.9, leak: float = 0.3,
                 input_gain: float = 1.0, seed: int = 0):
        rng = np.random.default_rng(seed)
        w = rng.standard_normal((n_units, n_units))
        w *= (rng.random((n_units, n_units)) < 0.1)
        ev = np.max(np.abs(np.linalg.eigvals(w)))
        self.w = w * (spectral_radius / ev)
        self.w_in = input_gain * rng.standard_normal((n_units, input_dim)) \
            / np.sqrt(input_dim)
        self.leak, self.n_units = leak, n_units
        self.x = np.zeros(n_units)

    @property
    def feature_dim(self):
        return self.n_units

    def reset(self):
        self.x[:] = 0

    def step(self, u):
        pre = self.w @ self.x + self.w_in @ np.asarray(u, float).ravel()
        self.x = (1 - self.leak) * self.x + self.leak * np.tanh(pre)
        return self.x.copy()

    def run(self, inputs, washout=0):
        self.reset()
        out = []
        for t in range(len(inputs)):
            feat = self.step(inputs[t])
            if t >= washout:
                out.append(feat)
        return np.array(out)


class RidgeReadout:
    """Standardized ridge regression; lambda chosen on a validation tail.
    One eigendecomposition of the covariance serves every lambda."""

    def __init__(self, lambdas=(1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)):
        self.lambdas = lambdas

    @staticmethod
    def _eig(X, Y):
        xm, ym = X.mean(0), Y.mean(0)
        xs = X.std(0); xs[xs == 0] = 1.0
        Xc = (X - xm) / xs
        evals, evecs = np.linalg.eigh(Xc.T @ Xc)
        proj = evecs.T @ (Xc.T @ (Y - ym))
        return xm, xs, ym, evals, evecs, proj, len(X)

    @staticmethod
    def _weights(eig, lam):
        xm, xs, ym, evals, evecs, proj, n = eig
        W = evecs @ (proj / (evals[:, None] + lam * n))
        return xm, xs, ym, W

    def fit(self, X, Y):
        Y = np.asarray(Y, float)
        if Y.ndim == 1:
            Y = Y[:, None]
        n_val = max(50, len(X) // 5)
        eig = self._eig(X[:-n_val], Y[:-n_val])
        best, best_err = None, np.inf
        for lam in self.lambdas:
            pred = self._predict(self._weights(eig, lam), X[-n_val:])
            err = np.mean((pred - Y[-n_val:]) ** 2)
            if err < best_err:
                best, best_err = lam, err
        self.lambda_ = best
        self.params_ = self._weights(self._eig(X, Y), best)
        return self

    @staticmethod
    def _predict(params, X):
        xm, xs, ym, W = params
        return ((X - xm) / xs) @ W + ym

    def predict(self, X):
        return self._predict(self.params_, X)


class RegimeConditionedModel:
    """Opt-in regime-conditioned residual model (v0.9.0).

    One reservoir per regime channel (e.g. RPM, load/TPS), driven only
    by that channel; a fixed-lambda (1e-3, Single-mode) ridge readout
    per monitored channel predicts the monitored value expected under
    the current regime. Residual = actual - regime-expected, so a
    steady fault offset the regime does not explain stays in the
    residual instead of being predicted away by the channel's own
    history (the failure mode of unconditioned one-step residuals).

    Evidence (SimoesCTT/riemann-car-diagnostics, EngineFaultDB,
    healthy-only training): lean/low-voltage detection 0.00 -> 0.28,
    rich mixture ties RMS at 0.48, isolation 0.267 -> 0.387, false
    alarms 0.08 vs RMS 0.00. On SCANIA Component X fleet data no
    method separated fault from healthy; ~40% fewer false alarms
    than RMS. Opt-in only; default Single forecasting is unchanged.
    """

    def __init__(self, seed: int = 0, washout: int = 100, **reservoir_kw):
        self.seed, self.washout = seed, washout
        self.reservoir_kw = reservoir_kw

    def fit(self, regime, monitored):
        regime = np.asarray(regime, float)
        monitored = np.asarray(monitored, float)
        if regime.ndim == 1:
            regime = regime[:, None]
        if monitored.ndim == 1:
            monitored = monitored[:, None]
        assert len(regime) == len(monitored) > self.washout + 50
        self.regime_dim, self.monitored_dim = regime.shape[1], monitored.shape[1]
        self.regime_mean_ = regime.mean(0)
        self.regime_std_ = regime.std(0)
        self.regime_std_[self.regime_std_ == 0] = 1.0
        feats = self._features(regime)
        self.readout_ = RidgeReadout(lambdas=(1e-3,)).fit(
            feats, monitored[self.washout:])
        resid = monitored[self.washout:] - self.readout_.predict(feats)
        self.residual_scale_ = np.maximum(
            np.sqrt(np.mean(resid ** 2, axis=0)), 1e-9)
        return self

    def _features(self, regime):
        z = (regime - self.regime_mean_) / self.regime_std_
        self.reservoirs_ = [
            CTTReservoir(1, seed=self.seed + k, **self.reservoir_kw)
            for k in range(self.regime_dim)]
        parts = [r.run(z[:, k:k + 1], washout=self.washout)
                 for k, r in enumerate(self.reservoirs_)]
        return np.concatenate(parts, axis=1)

    def predict_expected(self, regime):
        regime = np.asarray(regime, float)
        if regime.ndim == 1:
            regime = regime[:, None]
        return self.readout_.predict(self._features(regime))

    def residuals(self, regime, monitored):
        monitored = np.asarray(monitored, float)
        if monitored.ndim == 1:
            monitored = monitored[:, None]
        return monitored[self.washout:] - self.predict_expected(regime)

    def anomaly_scores(self, regime, monitored):
        """Per-step RMS of scale-normalised residuals (post-washout)."""
        r = self.residuals(regime, monitored) / self.residual_scale_
        return np.sqrt(np.mean(r ** 2, axis=1))
