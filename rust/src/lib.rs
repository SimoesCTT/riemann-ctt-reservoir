//! Riemann-CTT Reservoir — Rust port of the Python reference.
//!
//! A bank of complex resonators whose frequencies follow the distribution
//! of Riemann zeta-zero heights (gamma_n) forces a dissipative spectral
//! vorticity field (Biot-Savart velocity recovery, advection + vortex
//! stretching, divergence-free projection, exact diffusion, 2/3
//! dealiasing, hard state bound). Only a linear ridge readout trains.
//!
//! Honest claim (Python RESULTS_V2, fresh seeds 10-19): the
//! gamma-distribution bank beats log-spaced and log-random banks and a
//! comparable ESN on NARMA-10 / Mackey-Glass, matches them on real
//! speaker-independent FSDD digits. Shuffled gamma (same set, permuted
//! assignment) still beats ordered gamma, so "zeros in order are
//! special" is NOT claimed. Std-only, zero dependencies.

use std::f64::consts::PI;

pub mod predictive_maintenance;

/// Imaginary parts gamma_n of the first 128 non-trivial Riemann zeta zeros.
pub const GAMMA_ZEROS: [f64; 128] = [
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
    278.2507435298, 279.2292509277, 282.4651147651, 283.2111857332
];

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct C64 { pub re: f64, pub im: f64 }
impl C64 {
    pub fn new(re: f64, im: f64) -> Self { Self { re, im } }
    pub fn abs(self) -> f64 { self.re.hypot(self.im) }
    pub fn conj(self) -> Self { Self::new(self.re, -self.im) }
    pub fn exp_i(theta: f64) -> Self { Self::new(theta.cos(), theta.sin()) }
}
impl std::ops::Add for C64 { type Output=Self; fn add(self,o:Self)->Self{Self::new(self.re+o.re,self.im+o.im)} }
impl std::ops::Sub for C64 { type Output=Self; fn sub(self,o:Self)->Self{Self::new(self.re-o.re,self.im-o.im)} }
impl std::ops::Mul for C64 { type Output=Self; fn mul(self,o:Self)->Self{Self::new(self.re*o.re-self.im*o.im,self.re*o.im+self.im*o.re)} }
impl std::ops::Mul<f64> for C64 { type Output=Self; fn mul(self,s:f64)->Self{Self::new(self.re*s,self.im*s)} }
impl std::ops::Div<f64> for C64 { type Output=Self; fn div(self,s:f64)->Self{Self::new(self.re/s,self.im/s)} }
impl std::ops::AddAssign for C64 { fn add_assign(&mut self,o:Self){*self=*self+o;} }

/// Deterministic SplitMix64 + Box-Muller. NOTE: stream differs from
/// numpy PCG64, so random weights differ from Python per seed; the
/// deterministic parts (gamma/log frequencies, field maths) match.
pub struct Rng(u64, Option<f64>);
impl Rng {
    pub fn new(seed: u64) -> Self { Self(seed ^ 0x9E3779B97F4A7C15, None) }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    pub fn uniform(&mut self) -> f64 { (self.next_u64() >> 11) as f64 / (1u64<<53) as f64 }
    pub fn normal(&mut self) -> f64 {
        if let Some(v) = self.1.take() { return v; }
        let u1 = self.uniform().max(1e-300); let u2 = self.uniform();
        let r = (-2.0*u1.ln()).sqrt(); let t = 2.0*PI*u2;
        self.1 = Some(r*t.sin()); r*t.cos()
    }
    pub fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() { let j = (self.uniform()*((i+1) as f64)) as usize; v.swap(i, j.min(i)); }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FreqKind { Gamma, Shuffled, GammaLog, ShuffledLog, Log, Random, RandomLog }

pub fn frequencies(kind: FreqKind, n: usize, seed: u64, f_lo: f64, f_hi: f64) -> Vec<f64> {
    assert!(n <= 128 || matches!(kind, FreqKind::Log|FreqKind::Random|FreqKind::RandomLog), "gamma table holds 128 zeros");
    match kind {
        FreqKind::Gamma | FreqKind::Shuffled => {
            let mut g: Vec<f64> = GAMMA_ZEROS[..n].to_vec();
            if kind == FreqKind::Shuffled { Rng::new(seed+777).shuffle(&mut g); }
            let (lo,hi) = (GAMMA_ZEROS[0], GAMMA_ZEROS[n-1]);
            g.iter().map(|x| f_lo + (f_hi-f_lo)*(x-lo)/(hi-lo)).collect()
        }
        FreqKind::GammaLog | FreqKind::ShuffledLog => {
            let mut lg: Vec<f64> = GAMMA_ZEROS[..n].iter().map(|x| x.ln()).collect();
            if kind == FreqKind::ShuffledLog { Rng::new(seed+777).shuffle(&mut lg); }
            let (lo,hi) = (GAMMA_ZEROS[0].ln(), GAMMA_ZEROS[n-1].ln());
            lg.iter().map(|x| (f_lo.ln() + (f_hi.ln()-f_lo.ln())*(x-lo)/(hi-lo)).exp()).collect()
        }
        FreqKind::Log => (0..n).map(|i| {
            if n==1 { f_lo } else { (f_lo.ln() + (f_hi.ln()-f_lo.ln())*i as f64/(n-1) as f64).exp() }
        }).collect(),
        FreqKind::Random => { let mut r=Rng::new(seed+555);
            let mut v:Vec<f64>=(0..n).map(|_| f_lo+(f_hi-f_lo)*r.uniform()).collect();
            v.sort_by(|a,b|a.partial_cmp(b).unwrap()); v }
        FreqKind::RandomLog => { let mut r=Rng::new(seed+555);
            let mut v:Vec<f64>=(0..n).map(|_| (f_lo.ln()+(f_hi.ln()-f_lo.ln())*r.uniform()).exp()).collect();
            v.sort_by(|a,b|a.partial_cmp(b).unwrap()); v }
    }
}

/// Separable naive DFT on an N^3 grid (N small: 6 by default).
/// forward: exp(-2pi i k x / N) unnormalised, like numpy fftn.
/// inverse: exp(+...)/N^3, like numpy ifftn.
fn dft3(data: &mut [C64], n: usize, inverse: bool) {
    // Twiddle table cached per (n, inverse) in thread-local storage:
    // identical values, no per-call allocation (v0.2.0 optimisation).
    thread_local! { static TW: std::cell::RefCell<std::collections::HashMap<(usize,bool), Vec<Vec<C64>>>>
        = std::cell::RefCell::new(std::collections::HashMap::new()); }
    // v0.4: borrow the cached table instead of cloning it per call;
    // identical twiddle values and summation order.
    TW.with(|c| {
        let mut cache = c.borrow_mut();
        let tw = cache.entry((n, inverse)).or_insert_with(|| {
            let sign = if inverse { 1.0 } else { -1.0 };
            (0..n).map(|k| (0..n).map(|x|
                C64::exp_i(sign*2.0*PI*(k*x) as f64/n as f64)).collect()).collect::<Vec<Vec<C64>>>()
        });
        let mut line = vec![C64::default(); n];
        let mut out = vec![C64::default(); n];
        for axis in 0..3 {
            let stride = [n*n, n, 1][axis];
            for base in 0..n*n*n {
                // only process lines once: coordinate along axis == 0
                let coord = (base / stride) % n;
                if coord != 0 { continue; }
                for i in 0..n { line[i] = data[base + i*stride]; }
                for k in 0..n {
                    let mut s = C64::default();
                    for x in 0..n {
                        s += line[x] * tw[k][x];
                    }
                    out[k] = s;
                }
                for i in 0..n { data[base + i*stride] = out[i]; }
            }
        }
    });
    if inverse { let s = 1.0/((n*n*n) as f64); for v in data.iter_mut() { *v = *v * s; } }
}

pub struct SpectralField {
    pub n: usize, pub alpha: f64, pub dt: f64,
    k: Vec<[f64;3]>, k2: Vec<f64>, dealias: Vec<bool>, diffusion: Vec<f64>,
    pub omega_hat: Vec<[C64;3]>, feat_mask: Vec<bool>,
    /// Real spectral differentiation matrix (n x n, row-major), v0.5:
    /// D[x][x'] = -(1/n) sum_m k_signed(m) sin(2 pi m (x-x')/n), the
    /// exact real form of multiplying the DFT by i*k and inverting.
    deriv_mat: Vec<f64>,
}
impl SpectralField {
    pub fn new(n: usize, alpha: f64) -> Self {
        let k1: Vec<f64> = (0..n).map(|i| if i <= n/2 && !(n%2==0 && i==n/2) { i as f64 } else { i as f64 - n as f64 }).collect();
        // numpy fftfreq(6, d=1/6) = [0,1,2,-3,-2,-1]; formula above matches.
        let mut k=Vec::new(); let mut k2=Vec::new(); let mut dealias=Vec::new();
        let mut diffusion=Vec::new(); let mut feat_mask=Vec::new();
        let kmax = (n/3) as f64; let dt = 0.35;
        for i in 0..n { for j in 0..n { for l in 0..n {
            let kv=[k1[i],k1[j],k1[l]]; let kk=kv[0]*kv[0]+kv[1]*kv[1]+kv[2]*kv[2];
            k.push(kv); k2.push(kk);
            dealias.push(kv.iter().all(|x| x.abs()<=kmax));
            diffusion.push((-alpha*kk*dt).exp());
            feat_mask.push(kk>0.0 && kk<=5.0);
        }}}
        let mut deriv_mat = vec![0.0; n*n];
        for x in 0..n { for xp in 0..n {
            deriv_mat[x*n+xp] = -(0..n).map(|mm|
                k1[mm] * (2.0*PI*(mm as f64)*((x as f64)-(xp as f64))/(n as f64)).sin())
                .sum::<f64>() / n as f64;
        }}
        Self { n, alpha, dt, k, k2, dealias, diffusion,
               omega_hat: vec![[C64::default();3]; n*n*n], feat_mask, deriv_mat }
    }
    pub fn reset(&mut self) { for v in self.omega_hat.iter_mut() { *v=[C64::default();3]; } }
    fn project(&self, v: &mut [[C64;3]]) {
        for idx in 0..v.len() {
            if self.k2[idx]==0.0 { v[idx]=[C64::default();3]; continue; }
            let kv=self.k[idx];
            let mut kdotv=C64::default();
            for c in 0..3 { kdotv += v[idx][c]*kv[c]; }
            kdotv = kdotv / self.k2[idx];
            for c in 0..3 { v[idx][c] = v[idx][c] - kdotv*kv[c]; }
        }
    }
    /// One pseudo-spectral step; forcing_hat indexed [mode][component].
    pub fn step(&mut self, forcing_hat: Option<&[[C64;3]]>) {
        let n=self.n; let m=n*n*n;
        // u_hat = i (k x omega_hat)/|k|^2
        let mut u_hat = vec![[C64::default();3]; m];
        for idx in 0..m {
            if self.k2[idx]==0.0 { continue; }
            let (kv,w)=(self.k[idx],self.omega_hat[idx]);
            let cross=[w[2]*kv[1]-w[1]*kv[2], w[0]*kv[2]-w[2]*kv[0], w[1]*kv[0]-w[0]*kv[1]];
            // i*(k x w): cross above is (w x k) components negated check:
            // (k x w)_0 = k1 w2 - k2 w1 = -(w2 k1 - w1 k2). Fix sign below.
            for c in 0..3 { let v=cross[c]*-1.0; u_hat[idx][c]=C64::new(-v.im, v.re)/self.k2[idx]; }
        }
        let to_real = |hat: &[[C64;3]], comp: usize| -> Vec<f64> {
            let mut d: Vec<C64> = hat.iter().map(|v| v[comp]).collect();
            dft3(&mut d, n, true); d.iter().map(|v| v.re).collect()
        };
        // v0.5: derivative fields via the real spectral differentiation
        // matrix applied to the real u/w fields (18 inverse DFTs -> 18
        // small real matrix applications; mathematically identical for
        // the dealias-masked state, summation order differs only).
        let u: Vec<Vec<f64>>=(0..3).map(|c|to_real(&u_hat,c)).collect();
        let w: Vec<Vec<f64>>=(0..3).map(|c|to_real(&self.omega_hat,c)).collect();
        // deriv[field][i][axis] flat: field 0 = w, 1 = u; each m long.
        let mut deriv = vec![0.0; 18*m];
        for (fi, field) in [&w, &u].iter().enumerate() {
            for i in 0..3 { for axis in 0..3 {
                let stride = [n*n, n, 1][axis];
                let out0 = ((fi*3 + i)*3 + axis) * m;
                for base in 0..m {
                    if (base / stride) % n != 0 { continue; }
                    for x in 0..n {
                        let mut s = 0.0;
                        for xp in 0..n {
                            s += self.deriv_mat[x*n + xp] * field[i][base + xp*stride];
                        }
                        deriv[out0 + base + x*stride] = s;
                    }
                }
            }}
        }
        let dw = |i: usize, j: usize, idx: usize| deriv[((0*3 + i)*3 + j)*m + idx];
        let du = |i: usize, j: usize, idx: usize| deriv[((1*3 + i)*3 + j)*m + idx];
        // nonlin_i = sum_j w_j du_i/dx_j - u_j dw_i/dx_j ; fft each component
        let mut rhs = vec![[C64::default();3]; m];
        for i in 0..3 {
            let mut d: Vec<C64> = (0..m).map(|idx| {
                let mut s=0.0; for j in 0..3 { s += w[j][idx]*du(i,j,idx) - u[j][idx]*dw(i,j,idx); }
                C64::new(s,0.0)
            }).collect();
            dft3(&mut d, n, false);
            for idx in 0..m { rhs[idx][i]=d[idx]; }
        }
        if let Some(f)=forcing_hat { for idx in 0..m { for c in 0..3 { rhs[idx][c]+=f[idx][c]; } } }
        let mut w_hat=self.omega_hat.clone();
        for idx in 0..m { for c in 0..3 {
            w_hat[idx][c]=(w_hat[idx][c]+rhs[idx][c]*self.dt)*self.diffusion[idx];
        }}
        self.project(&mut w_hat);
        for idx in 0..m { if !self.dealias[idx] { w_hat[idx]=[C64::default();3]; } }
        let norm=(w_hat.iter().flat_map(|v|v.iter()).map(|v|v.re*v.re+v.im*v.im).sum::<f64>()
                  /(3*m) as f64).sqrt();
        // Python: sqrt(mean(|w_hat|^2)) over all entries = same as above.
        if norm>4.0 { for v in w_hat.iter_mut() { for c in 0..3 { v[c]=v[c]*(4.0/norm); } } }
        self.omega_hat=w_hat;
    }
    pub fn features(&self) -> Vec<f64> {
        let scale=1.0/((self.n*self.n*self.n) as f64);
        let mut re=Vec::new(); let mut im=Vec::new();
        for c in 0..3 { for idx in 0..self.omega_hat.len() {
            if self.feat_mask[idx] { re.push(self.omega_hat[idx][c].re*scale); im.push(self.omega_hat[idx][c].im*scale); }
        }}
        re.extend(im); re
    }
    pub fn max_divergence(&self) -> f64 {
        (0..self.omega_hat.len()).map(|idx| {
            let mut s=C64::default();
            for c in 0..3 { s+=self.omega_hat[idx][c]*self.k[idx][c]; } s.abs()
        }).fold(0.0,f64::max)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode { Full, OscOnly, FieldOnly }

/// Accuracy/compute setting for [`AccuracyModel`].
///
/// `Single` is the default: one reservoir with the fixed
/// `lambda = 1e-3` readout used as the cheap baseline in the v0.6.0
/// confirmatory comparison. `Ensemble` is an explicit opt-in: four
/// reservoirs with validation-tail lambda-selected readouts and mean
/// prediction, exactly as shipped in v0.6.0 as
/// [`ReservoirEnsemble`].
///
/// The ensemble is not a free accuracy upgrade. It costs roughly
/// four times the reservoir/readout compute and memory. In the
/// fresh-seed v0.6.0 comparison it reduced mean error versus the
/// single baseline by 10.1% on frozen Lorenz, 17.5% on NARMA,
/// 76.5% on Mackey-Glass and 11.9% on memory; with learned theta
/// the reductions were 27.4% on Lorenz, 16.2% on NARMA and 27.4%
/// on memory. Those are measured task results, not a guarantee for
/// every series. Choose `Ensemble` when a bad forecast costs more
/// than the extra compute; otherwise keep the cheaper default.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum AccuracyMode {
    /// One reservoir, fixed-lambda readout, 1x compute. Default.
    #[default]
    Single,
    /// Four reservoirs, lambda-selected readouts, mean prediction,
    /// roughly 4x compute. Explicit opt-in only.
    Ensemble,
}

impl AccuracyMode {
    /// Number of reservoirs run by this mode.
    pub fn member_count(self) -> usize {
        match self {
            AccuracyMode::Single => 1,
            AccuracyMode::Ensemble => 4,
        }
    }

    /// Relative reservoir/readout compute versus `Single`.
    pub fn compute_multiplier(self) -> usize {
        self.member_count()
    }

    /// Whether this is the opt-in four-reservoir mode.
    pub fn is_ensemble(self) -> bool {
        matches!(self, AccuracyMode::Ensemble)
    }

    /// Stable lowercase name for configuration files and logs.
    pub fn as_str(self) -> &'static str {
        match self {
            AccuracyMode::Single => "single",
            AccuracyMode::Ensemble => "ensemble",
        }
    }
}

/// Fixed ridge lambda used by the default single-reservoir mode.
/// This is deliberately not validation-selected: lambda selection
/// alone had Lorenz tail catastrophes in V11-V13, while the
/// four-member ensemble is what tamed that tail in V14.
pub const SINGLE_READOUT_LAMBDA: f64 = 1e-3;

#[derive(Clone, Debug)]
pub struct Config {
    pub n_osc: usize, pub grid: usize, pub alpha: f64, pub freq_kind: FreqKind,
    pub input_gain: f64, pub forcing_gain: f64, pub field_weight: f64,
    pub seed: u64, pub mode: Mode, pub substeps: usize, pub quad: bool,
    pub q_factor: Option<f64>, pub f_lo: f64, pub f_hi: f64, pub coh_stride: usize,
    /// v0.4 perturbation learning: per-oscillator log-frequency offsets
    /// (freq *= exp(offset)); empty = all zero (frozen v0.2 behaviour).
    pub freq_log_offsets: Vec<f64>,
    /// Per-oscillator input-coupling phase offsets in radians
    /// (w_in row rotated by exp(i*offset)); empty = all zero.
    /// Deprecated for learning: V6 showed phase-only perturbation does
    /// almost nothing (readout undoes coupling-phase rotation), so V7+
    /// perturbation theta is frequency/global only. Kept for API
    /// compatibility.
    pub phase_offsets: Vec<f64>,
    /// Accuracy/compute setting used by
    /// `AccuracyModel::fit_configured`. Defaults to
    /// `AccuracyMode::Single`; set to `AccuracyMode::Ensemble`
    /// only when the roughly 4x compute cost is worth paying.
    /// `Reservoir::new` itself always constructs one reservoir.
    pub accuracy_mode: AccuracyMode,
}
impl Default for Config {
    /// v4 config: alpha 0.3, constant-Q=5, quadratic features, coh_stride=25
    /// (odd stride: 47 unique distant coherence pairs; confirmed seeds 81-110).
    fn default() -> Self { Self {
        n_osc:48, grid:6, alpha:0.3, freq_kind:FreqKind::Gamma,
        input_gain:1.0, forcing_gain:6.0, field_weight:1.0, seed:0,
        mode:Mode::Full, substeps:1, quad:true, q_factor:Some(5.0),
        f_lo:0.005, f_hi:0.40, coh_stride:25,
        freq_log_offsets:Vec::new(), phase_offsets:Vec::new(),
        accuracy_mode:AccuracyMode::Single } }
}

pub struct Reservoir {
    pub input_dim: usize, cfg: Config, pub freqs: Vec<f64>,
    poles: Vec<C64>, w_in: Vec<Vec<C64>>, forcing_map: Vec<Vec<C64>>,
    forcing_map_in: Vec<Vec<C64>>, modes: Vec<usize>, pub field: SpectralField,
    pub z: Vec<C64>,
}
impl Reservoir {
    pub fn new(input_dim: usize, cfg: Config) -> Self {
        let mut rng=Rng::new(cfg.seed);
        let mut freqs=frequencies(cfg.freq_kind,cfg.n_osc,cfg.seed,cfg.f_lo,cfg.f_hi);
        for (i,f) in freqs.iter_mut().enumerate() {
            if let Some(&o)=cfg.freq_log_offsets.get(i) { *f*=o.exp(); }
        }
        let poles:Vec<C64>=freqs.iter().map(|&f|{
            let radius=match cfg.q_factor {
                Some(q)=>(-PI*f/q).exp().min(0.999),
                None=>(-(0.03+0.15*f)).exp() };
            C64::exp_i(2.0*PI*f)*radius }).collect();
        let w_in:Vec<Vec<C64>>=(0..cfg.n_osc).map(|i|{
            let phase=C64::exp_i(i as f64*2.399963
                + cfg.phase_offsets.get(i).copied().unwrap_or(0.0));
            (0..input_dim).map(|_| phase*(cfg.input_gain*rng.normal()/(input_dim as f64).sqrt())).collect()
        }).collect();
        let field=SpectralField::new(cfg.grid,cfg.alpha);
        let modes:Vec<usize>=(0..cfg.grid*cfg.grid*cfg.grid)
            .filter(|&idx| field.k2[idx]>0.0 && field.k2[idx]<=2.0).collect();
        let nrows=3*modes.len();
        let forcing_map:Vec<Vec<C64>>=(0..nrows).map(|_|
            (0..cfg.n_osc).map(|_| C64::new(rng.normal(),rng.normal())/(cfg.n_osc as f64).sqrt()).collect()).collect();
        let forcing_map_in:Vec<Vec<C64>>=(0..nrows).map(|_|
            (0..input_dim).map(|_| C64::new(rng.normal(),rng.normal())/(input_dim as f64).sqrt()).collect()).collect();
        Self { input_dim, z:vec![C64::default();cfg.n_osc], cfg, freqs, poles,
               w_in, forcing_map, forcing_map_in, modes, field }
    }
    pub fn reset(&mut self) { for v in self.z.iter_mut(){*v=C64::default();} self.field.reset(); }
    pub fn feature_dim(&self) -> usize {
        let mut d=self.input_dim;
        if self.cfg.mode!=Mode::FieldOnly { d+=2*self.cfg.n_osc + if self.cfg.quad {2*self.cfg.n_osc-1} else {0}; }
        if self.cfg.mode!=Mode::OscOnly { d+=self.field.features().len(); }
        d
    }
    pub fn step(&mut self, u:&[f64]) -> Vec<f64> {
        assert_eq!(u.len(),self.input_dim);
        let mut parts:Vec<f64>=u.to_vec();
        if self.cfg.mode!=Mode::FieldOnly {
            for i in 0..self.cfg.n_osc {
                let mut s=C64::default();
                for j in 0..self.input_dim { s+=self.w_in[i][j]*u[j]; }
                let z=self.poles[i]*self.z[i]+s;
                self.z[i]=z/(1.0+0.05*z.abs());
            }
            parts.extend(self.z.iter().map(|v|v.re));
            parts.extend(self.z.iter().map(|v|v.im));
            if self.cfg.quad {
                parts.extend(self.z.iter().map(|v|v.re*v.re+v.im*v.im));
                for i in 0..self.cfg.n_osc-1 {
                    let j=(i+self.cfg.coh_stride)%self.cfg.n_osc;
                    parts.push((self.z[i]*self.z[j].conj()).re);
                }
            }
        }
        if self.cfg.mode!=Mode::OscOnly {
            let (map,src):(&Vec<Vec<C64>>,Vec<C64>)=if self.cfg.mode==Mode::FieldOnly {
                (&self.forcing_map_in, u.iter().map(|&x|C64::new(x,0.0)).collect())
            } else { (&self.forcing_map, self.z.clone()) };
            let m=self.cfg.grid*self.cfg.grid*self.cfg.grid;
            let mut forcing=vec![[C64::default();3];m];
            for (r,row) in map.iter().enumerate() {
                let mut s=C64::default();
                for (j,&v) in src.iter().enumerate() { s+=row[j]*v; }
                let mode=self.modes[r/3]; let comp=r%3;
                forcing[mode][comp]=s*(self.cfg.forcing_gain/self.cfg.substeps as f64);
            }
            for _ in 0..self.cfg.substeps { self.field.step(Some(&forcing)); }
            parts.extend(self.field.features().iter().map(|x|x*self.cfg.field_weight));
        }
        parts
    }
    pub fn run(&mut self, inputs:&[Vec<f64>], washout:usize) -> Vec<Vec<f64>> {
        self.reset(); let mut out=Vec::new();
        for (t,u) in inputs.iter().enumerate() { let f=self.step(u); if t>=washout { out.push(f); } }
        out
    }
}

/// Standardized ridge readout; lambda by validation tail (like Python).
pub struct RidgeReadout { mean:Vec<f64>, scale:Vec<f64>, y_mean:f64, w:Vec<f64>, pub lambda:f64 }
impl RidgeReadout {
    /// Build normal equations once: returns (mean, scale, y_mean, A, b)
    /// where A = Xc^T Xc (no lambda), b = Xc^T (y - y_mean).
    fn normal(x:&[Vec<f64>], y:&[f64]) -> (Vec<f64>,Vec<f64>,f64,Vec<f64>,Vec<f64>) {
        // v0.4: flat Gram matrix, standardised rows on the fly. Same
        // arithmetic order per element as the nested-Vec version.
        let (n,d)=(x.len(),x[0].len());
        // v0.5: row-major mean/scale accumulation; per-column summation
        // order identical to the column-at-a-time version.
        let mut mean=vec![0.0;d];
        for row in x { for j in 0..d { mean[j]+=row[j]; } }
        for v in mean.iter_mut() { *v/=n as f64; }
        let mut var=vec![0.0;d];
        for row in x { for j in 0..d { var[j]+=(row[j]-mean[j]).powi(2); } }
        let scale:Vec<f64>=var.iter().map(|&v|{
            let v=(v/n as f64).sqrt(); if v==0.0 {1.0} else {v} }).collect();
        let y_mean=y.iter().sum::<f64>()/n as f64;
        let mut a=vec![0.0;d*d]; let mut b=vec![0.0;d];
        let mut r=vec![0.0;d];
        for (row,&yy) in x.iter().zip(y) {
            for j in 0..d { r[j]=(row[j]-mean[j])/scale[j]; }
            for i in 0..d {
                b[i]+=r[i]*(yy-y_mean);
                let ri=r[i];
                let arow=&mut a[i*d+i..i*d+d];
                for (aj,&rj) in arow.iter_mut().zip(&r[i..]) { *aj+=ri*rj; }
            }
        }
        for i in 0..d { for j in 0..i { a[i*d+j]=a[j*d+i]; } }
        (mean,scale,y_mean,a,b)
    }
    fn solve_ab(a0:&[f64], b:&[f64], lam:f64, n:usize) -> Vec<f64> {
        // Cholesky solve of (A + lam*n*I) w = b; A is SPD Gram matrix.
        // v0.2.0: replaces Gauss-Jordan, same solution, ~3x fewer flops.
        // v0.4: flat storage, same summation order.
        let d=b.len();
        let mut l=vec![0.0;d*d];
        for i in 0..d {
            for j in 0..=i {
                let mut s=a0[i*d+j] + if i==j {lam*n as f64} else {0.0};
                for k in 0..j { s-=l[i*d+k]*l[j*d+k]; }
                if i==j { l[i*d+j]=s.max(1e-12).sqrt(); }
                else { l[i*d+j]=s/l[j*d+j]; }
            }
        }
        let mut y=vec![0.0;d];
        for i in 0..d { let mut s=b[i]; for k in 0..i { s-=l[i*d+k]*y[k]; } y[i]=s/l[i*d+i]; }
        let mut w=vec![0.0;d];
        for i in (0..d).rev() { let mut s=y[i]; for k in i+1..d { s-=l[k*d+i]*w[k]; } w[i]=s/l[i*d+i]; }
        w
    }
    pub fn fit(x:&[Vec<f64>], y:&[f64]) -> Self {
        let lambdas=[1e-6,1e-5,1e-4,1e-3,1e-2,1e-1,1.0];
        let n_val=(x.len()/5).max(50).min(x.len()-1);
        let (m,s,ym,a,b)=Self::normal(&x[..x.len()-n_val],&y[..y.len()-n_val]);
        let mut best=(f64::INFINITY,lambdas[0]);
        for lam in lambdas {
            let w=Self::solve_ab(&a,&b,lam,x.len()-n_val);
            let err=x[x.len()-n_val..].iter().zip(&y[y.len()-n_val..]).map(|(r,&yy)|{
                let p=ym+r.iter().enumerate().map(|(j,&v)|((v-m[j])/s[j])*w[j]).sum::<f64>();
                (p-yy).powi(2) }).sum::<f64>()/n_val as f64;
            if err<best.0 { best=(err,lam); }
        }
        let (mean,scale,y_mean,a,b)=Self::normal(x,y);
        let w=Self::solve_ab(&a,&b,best.1,x.len());
        Self{mean,scale,y_mean,w,lambda:best.1}
    }
    /// Fit with a fixed lambda (no validation-tail selection). Used as the
    /// cheap inner objective for perturbation learning, where the readout
    /// is refit at every objective evaluation.
    pub fn fit_fixed(x:&[Vec<f64>], y:&[f64], lambda:f64) -> Self {
        let (mean,scale,y_mean,a,b)=Self::normal(x,y);
        let w=Self::solve_ab(&a,&b,lambda,x.len());
        Self{mean,scale,y_mean,w,lambda}
    }
    pub fn predict_one(&self,x:&[f64])->f64{
        self.y_mean+x.iter().enumerate().map(|(j,&v)|((v-self.mean[j])/self.scale[j])*self.w[j]).sum::<f64>()
    }
    pub fn predict(&self,x:&[Vec<f64>])->Vec<f64>{ x.iter().map(|r|self.predict_one(r)).collect() }
    /// (mean, scale, y_mean, w) for converting to raw linear weights.
    pub fn weights(&self) -> (&[f64], &[f64], f64, &[f64]) { (&self.mean, &self.scale, self.y_mean, &self.w) }
}

// ---------- v0.6.0: 4-member ensemble with lambda-selected readouts ----------

/// Four reservoirs sharing one config (including any learned
/// frequency offsets in `cfg`), differing only in internal seed
/// (`cfg.seed + 10000*k`, k=0..4: input coupling and forcing maps
/// differ, gamma frequencies are seed-independent), each with its
/// own validation-tail lambda-selected ridge readout
/// (`RidgeReadout::fit`). Prediction is the mean of the four
/// member predictions.
///
/// Measured (PROTOCOL_V14 / RESULTS_V14, fresh seeds, paired vs
/// single reservoir + fixed lambda=1e-3): frozen Lorenz mean
/// 0.899x (wins 19/20), NARMA 0.825x, Mackey 0.235x, memory
/// 0.881x; with (1+1)-ES-learned theta Lorenz 0.726x, NARMA
/// 0.838x, memory 0.726x; 0 catastrophes. Cost: 4x reservoir
/// runs and readouts vs a single reservoir. Lambda selection
/// alone is NOT recommended (Lorenz tail catastrophes in
/// V11-V13); the ensemble is what tames it.
pub struct ReservoirEnsemble {
    members: Vec<(Reservoir, RidgeReadout)>,
    pub input_dim: usize,
}
impl ReservoirEnsemble {
    /// Fit on aligned series: `targets[t]` is the desired output
    /// at step `t`; the first `washout` steps are discarded.
    /// Leaves member state at the end of the training series, so
    /// `step` continues seamlessly into a following test series.
    pub fn fit(input_dim: usize, cfg: &Config, inputs: &[Vec<f64>],
               targets: &[f64], washout: usize) -> Self {
        assert_eq!(inputs.len(), targets.len());
        assert!(inputs.len() > washout + 100, "need > washout+100 training steps");
        let members = (0..4u64).map(|k| {
            let mut c = cfg.clone();
            c.seed = cfg.seed + 10000 * k;
            let mut reservoir = Reservoir::new(input_dim, c);
            let feats = reservoir.run(inputs, washout);
            let readout = RidgeReadout::fit(&feats, &targets[washout..]);
            (reservoir, readout)
        }).collect();
        Self { members, input_dim }
    }
    pub fn member_count(&self) -> usize { self.members.len() }
    /// Lambda chosen by validation tail for each member.
    pub fn lambdas(&self) -> Vec<f64> {
        self.members.iter().map(|(_, r)| r.lambda).collect()
    }
    pub fn reset(&mut self) {
        for (reservoir, _) in self.members.iter_mut() { reservoir.reset(); }
    }
    /// Advance all members one step; returns mean prediction.
    pub fn step(&mut self, u: &[f64]) -> f64 {
        assert_eq!(u.len(), self.input_dim);
        let sum: f64 = self.members.iter_mut()
            .map(|(reservoir, readout)| readout.predict_one(&reservoir.step(u)))
            .sum();
        sum / self.members.len() as f64
    }
    /// Reset, run a fresh series, return predictions from step
    /// `washout` onward.
    pub fn predict_series(&mut self, inputs: &[Vec<f64>], washout: usize) -> Vec<f64> {
        self.reset();
        inputs.iter().enumerate()
            .filter_map(|(t, u)| {
                let p = self.step(u);
                if t >= washout { Some(p) } else { None }
            }).collect()
    }
}

/// Unified forecasting model with an explicit accuracy/compute
/// setting.
///
/// The default is [`AccuracyMode::Single`]: one reservoir and a
/// fixed-lambda readout. [`AccuracyMode::Ensemble`] must be chosen
/// explicitly and runs the four-member v0.6.0 ensemble at roughly
/// four times the compute. This makes the pricing/performance
/// trade-off visible in customer-facing configuration instead of
/// silently making every user pay for ensemble accuracy.
pub struct AccuracyModel {
    mode: AccuracyMode,
    members: Vec<(Reservoir, RidgeReadout)>,
    pub input_dim: usize,
}

impl AccuracyModel {
    /// Fit with an explicitly chosen accuracy mode.
    ///
    /// `targets[t]` is the desired output at step `t`; the first
    /// `washout` steps are discarded. Member state is left at the
    /// end of the training series, so `step` continues seamlessly
    /// into a following test series.
    pub fn fit(input_dim: usize, cfg: &Config, inputs: &[Vec<f64>],
               targets: &[f64], washout: usize,
               mode: AccuracyMode) -> Self {
        assert_eq!(inputs.len(), targets.len());
        assert!(inputs.len() > washout + 100, "need > washout+100 training steps");
        let members = match mode {
            AccuracyMode::Single => {
                let mut reservoir = Reservoir::new(input_dim, cfg.clone());
                let feats = reservoir.run(inputs, washout);
                let readout = RidgeReadout::fit_fixed(
                    &feats, &targets[washout..], SINGLE_READOUT_LAMBDA);
                vec![(reservoir, readout)]
            }
            AccuracyMode::Ensemble => {
                // Identical construction to ReservoirEnsemble::fit:
                // same member seeds and lambda-selected readouts, so
                // opt-in predictions match v0.6.0 exactly.
                (0..4u64).map(|k| {
                    let mut c = cfg.clone();
                    c.seed = cfg.seed + 10000 * k;
                    let mut reservoir = Reservoir::new(input_dim, c);
                    let feats = reservoir.run(inputs, washout);
                    let readout = RidgeReadout::fit(&feats, &targets[washout..]);
                    (reservoir, readout)
                }).collect()
            }
        };
        Self { mode, members, input_dim }
    }

    /// Fit the default cheap model: `AccuracyMode::Single`.
    pub fn fit_default(input_dim: usize, cfg: &Config,
                       inputs: &[Vec<f64>], targets: &[f64],
                       washout: usize) -> Self {
        Self::fit(input_dim, cfg, inputs, targets, washout,
                  AccuracyMode::default())
    }

    /// Fit using `cfg.accuracy_mode`. A default `Config` therefore
    /// gives the single-reservoir model; ensemble accuracy requires
    /// setting `accuracy_mode: AccuracyMode::Ensemble` explicitly.
    pub fn fit_configured(input_dim: usize, cfg: &Config,
                          inputs: &[Vec<f64>], targets: &[f64],
                          washout: usize) -> Self {
        Self::fit(input_dim, cfg, inputs, targets, washout,
                  cfg.accuracy_mode)
    }

    pub fn mode(&self) -> AccuracyMode { self.mode }
    pub fn member_count(&self) -> usize { self.members.len() }

    /// Relative reservoir/readout compute versus single mode.
    pub fn compute_multiplier(&self) -> usize {
        self.mode.compute_multiplier()
    }

    /// Readout lambda for each member: `[1e-3]` for single mode,
    /// four validation-selected values for ensemble mode.
    pub fn lambdas(&self) -> Vec<f64> {
        self.members.iter().map(|(_, r)| r.lambda).collect()
    }

    pub fn reset(&mut self) {
        for (reservoir, _) in self.members.iter_mut() { reservoir.reset(); }
    }

    /// Advance the model one step. Single mode returns its one
    /// prediction; ensemble mode returns the four-member mean.
    pub fn step(&mut self, u: &[f64]) -> f64 {
        assert_eq!(u.len(), self.input_dim);
        let sum: f64 = self.members.iter_mut()
            .map(|(reservoir, readout)| readout.predict_one(&reservoir.step(u)))
            .sum();
        sum / self.members.len() as f64
    }

    /// Reset, run a fresh series, return predictions from step
    /// `washout` onward.
    pub fn predict_series(&mut self, inputs: &[Vec<f64>],
                          washout: usize) -> Vec<f64> {
        self.reset();
        inputs.iter().enumerate()
            .filter_map(|(t, u)| {
                let p = self.step(u);
                if t >= washout { Some(p) } else { None }
            }).collect()
    }
}

// ---------- v0.9.0: opt-in regime-conditioned residuals ----------

/// Regime-conditioned residual model (opt-in; default Single
/// forecasting is unchanged).
///
/// One reservoir per regime channel (e.g. RPM, load/TPS), driven
/// only by that channel; a fixed-lambda (1e-3, Single-mode) ridge
/// readout per monitored channel predicts the value expected under
/// the current regime. Residual = actual - regime-expected, so a
/// steady fault offset the regime does not explain stays in the
/// residual instead of being predicted away by the channel's own
/// history (the failure mode of unconditioned one-step residuals).
///
/// Evidence (SimoesCTT/riemann-car-diagnostics, EngineFaultDB,
/// healthy-only training): lean/low-voltage detection 0.00 -> 0.28,
/// rich mixture ties RMS at 0.48, isolation 0.267 -> 0.387, false
/// alarms 0.08 vs RMS 0.00. On SCANIA Component X fleet data no
/// method separated fault from healthy; ~40% fewer false alarms
/// than RMS. Not a diagnostic claim.
pub struct RegimeConditionedModel {
    reservoirs: Vec<Reservoir>,
    readouts: Vec<RidgeReadout>,
    regime_mean: Vec<f64>,
    regime_std: Vec<f64>,
    residual_scale: Vec<f64>,
    pub regime_dim: usize,
    pub monitored_dim: usize,
}

impl RegimeConditionedModel {
    /// Fit on healthy data: `regime[t]` operating-point channels,
    /// `monitored[t]` channels to predict from regime alone.
    /// Regime inputs are standardised on the training segment.
    pub fn fit(cfg: &Config, regime: &[Vec<f64>],
               monitored: &[Vec<f64>], washout: usize) -> Self {
        assert_eq!(regime.len(), monitored.len());
        assert!(regime.len() > washout + 50, "need > washout+50 steps");
        let regime_dim = regime[0].len();
        let monitored_dim = monitored[0].len();
        let n = regime.len() as f64;
        let regime_mean: Vec<f64> = (0..regime_dim)
            .map(|k| regime.iter().map(|r| r[k]).sum::<f64>() / n).collect();
        let regime_std: Vec<f64> = (0..regime_dim).map(|k| {
            let v = regime.iter()
                .map(|r| (r[k] - regime_mean[k]).powi(2)).sum::<f64>() / n;
            let s = v.sqrt(); if s == 0.0 { 1.0 } else { s }
        }).collect();
        let mut reservoirs: Vec<Reservoir> = (0..regime_dim).map(|k| {
            let mut c = cfg.clone(); c.seed = cfg.seed + k as u64;
            Reservoir::new(1, c)
        }).collect();
        let feats = Self::features(&mut reservoirs, &regime_mean,
                                   &regime_std, regime, washout);
        let readouts: Vec<RidgeReadout> = (0..monitored_dim).map(|j| {
            let y: Vec<f64> = monitored[washout..].iter().map(|r| r[j]).collect();
            RidgeReadout::fit_fixed(&feats, &y, SINGLE_READOUT_LAMBDA)
        }).collect();
        let residual_scale: Vec<f64> = (0..monitored_dim).map(|j| {
            let mse = feats.iter().zip(&monitored[washout..])
                .map(|(f, r)| (r[j] - readouts[j].predict_one(f)).powi(2))
                .sum::<f64>() / feats.len() as f64;
            mse.sqrt().max(1e-9)
        }).collect();
        Self { reservoirs, readouts, regime_mean, regime_std,
               residual_scale, regime_dim, monitored_dim }
    }

    fn features(reservoirs: &mut [Reservoir], mean: &[f64],
                std: &[f64], regime: &[Vec<f64>],
                washout: usize) -> Vec<Vec<f64>> {
        let per: Vec<Vec<Vec<f64>>> = reservoirs.iter_mut().enumerate()
            .map(|(k, r)| {
                let col: Vec<Vec<f64>> = regime.iter()
                    .map(|row| vec![(row[k] - mean[k]) / std[k]]).collect();
                r.run(&col, washout)
            }).collect();
        (0..per[0].len()).map(|t|
            per.iter().flat_map(|p| p[t].iter().cloned()).collect()
        ).collect()
    }

    pub fn reset(&mut self) {
        for r in self.reservoirs.iter_mut() { r.reset(); }
    }

    /// Expected monitored values for a regime series (post-washout).
    pub fn predict_expected(&mut self, regime: &[Vec<f64>],
                            washout: usize) -> Vec<Vec<f64>> {
        let feats = Self::features(&mut self.reservoirs,
            &self.regime_mean.clone(), &self.regime_std.clone(),
            regime, washout);
        feats.iter().map(|f|
            self.readouts.iter().map(|r| r.predict_one(f)).collect()
        ).collect()
    }

    /// Actual minus regime-expected, post-washout.
    pub fn residuals(&mut self, regime: &[Vec<f64>],
                     monitored: &[Vec<f64>],
                     washout: usize) -> Vec<Vec<f64>> {
        let expected = self.predict_expected(regime, washout);
        expected.iter().zip(&monitored[washout..])
            .map(|(e, a)| a.iter().zip(e).map(|(x, y)| x - y).collect())
            .collect()
    }

    /// Per-step RMS of scale-normalised residuals, post-washout.
    pub fn anomaly_scores(&mut self, regime: &[Vec<f64>],
                          monitored: &[Vec<f64>],
                          washout: usize) -> Vec<f64> {
        self.residuals(regime, monitored, washout).iter().map(|r| {
            (r.iter().zip(&self.residual_scale)
                .map(|(x, s)| (x / s).powi(2)).sum::<f64>()
                / r.len() as f64).sqrt()
        }).collect()
    }

    pub fn residual_scale(&self) -> &[f64] { &self.residual_scale }
}

// ---------- v0.2.0 additions: tasks, ESN baseline, audio front-end, classifier ----------

/// NARMA-10 series (same recurrence/protocol as Python reference).
pub fn narma10(seed: u64, n: usize) -> (Vec<Vec<f64>>, Vec<f64>) {
    let mut rng = Rng::new(seed);
    let u: Vec<f64> = (0..n + 20).map(|_| rng.uniform() * 0.5).collect();
    let mut y = vec![0.0; n + 20];
    for t in 10..n + 19 {
        let s: f64 = y[t - 9..=t].iter().sum();
        y[t + 1] = 0.3 * y[t] + 0.05 * y[t] * s + 1.5 * u[t - 9] * u[t] + 0.1;
    }
    (u[20..].iter().map(|&x| vec![x]).collect(), y[20..].to_vec())
}

/// Mackey-Glass, tau=17, 10-step-ahead target (Python protocol).
pub fn mackey_glass(seed: u64, n: usize) -> (Vec<Vec<f64>>, Vec<f64>) {
    let mut rng = Rng::new(seed);
    let (dt, horizon) = (0.1f64, 10usize);
    let total = (n + horizon) * 10 + 2000;
    let mut x = vec![0.0; total];
    for v in x[..2000].iter_mut() { *v = 1.2 + 0.01 * rng.normal(); }
    let delay = 170usize;
    for t in 1999..total - 1 {
        let xd = x[t - delay];
        x[t + 1] = x[t] + dt * (0.2 * xd / (1.0 + xd.powi(10)) - 0.1 * x[t]);
    }
    let series: Vec<f64> = x[2000..].iter().step_by(10).cloned().collect();
    (series[..n].iter().map(|&v| vec![v]).collect(), series[horizon..horizon + n].to_vec())
}

/// Classic echo-state network baseline, sparse (10%), spectral radius set
/// by power iteration (no eigendecomposition; std-only).
pub struct Esn { w: Vec<Vec<(usize, f64)>>, w_in: Vec<Vec<f64>>, leak: f64, pub x: Vec<f64> }
impl Esn {
    pub fn new(input_dim: usize, n_units: usize, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let mut w: Vec<Vec<(usize, f64)>> = Vec::new();
        for _ in 0..n_units { let mut row=Vec::new();
            for j in 0..n_units { if rng.uniform() < 0.1 { row.push((j, rng.normal())); } }
            w.push(row); }
        // power iteration for spectral radius estimate
        let mut v: Vec<f64> = (0..n_units).map(|_| rng.normal()).collect();
        let mut radius = 1.0;
        for _ in 0..200 {
            let mut nv = vec![0.0; n_units];
            for i in 0..n_units { for &(j, wij) in &w[i] { nv[i] += wij * v[j]; } }
            radius = nv.iter().map(|a| a * a).sum::<f64>().sqrt()
                / v.iter().map(|a| a * a).sum::<f64>().sqrt().max(1e-12);
            let norm = nv.iter().map(|a| a * a).sum::<f64>().sqrt().max(1e-12);
            v = nv.iter().map(|a| a / norm).collect();
        }
        let scale = 0.9 / radius.max(1e-12);
        for row in w.iter_mut() { for e in row.iter_mut() { e.1 *= scale; } }
        let w_in = (0..n_units).map(|_| (0..input_dim)
            .map(|_| rng.normal() / (input_dim as f64).sqrt()).collect()).collect();
        Self { w, w_in, leak: 1.0, x: vec![0.0; n_units] }
    }
    pub fn step(&mut self, u: &[f64]) -> Vec<f64> {
        let mut nx = vec![0.0; self.x.len()];
        for i in 0..self.x.len() {
            let mut s: f64 = self.w[i].iter().map(|&(j, wij)| wij * self.x[j]).sum();
            s += self.w_in[i].iter().zip(u).map(|(a, b)| a * b).sum::<f64>();
            nx[i] = (1.0 - self.leak) * self.x[i] + self.leak * s.tanh();
        }
        self.x = nx; self.x.clone()
    }
    pub fn run(&mut self, inputs: &[Vec<f64>], washout: usize) -> Vec<Vec<f64>> {
        for v in self.x.iter_mut() { *v = 0.0; }
        inputs.iter().enumerate().filter_map(|(t, u)| {
            let f = self.step(u); if t >= washout { Some(f) } else { None }
        }).collect()
    }
}

/// Multi-class ridge readout (one-vs-rest, shared normal equations,
/// lambda by validation tail on mean squared one-hot error).
pub struct RidgeClassifier { mean: Vec<f64>, scale: Vec<f64>, w: Vec<Vec<f64>>, bias: Vec<f64> }
impl RidgeClassifier {
    pub fn fit(x: &[Vec<f64>], labels: &[usize], n_classes: usize) -> Self {
        let lambdas = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0];
        let n_val = (x.len() / 5).max(50).min(x.len() - 1);
        let solve_all = |xs: &[Vec<f64>], ls: &[usize], lam: f64| {
            // reuse RidgeReadout::normal per class would rebuild A; build once here
            let (n, d) = (xs.len(), xs[0].len());
            let mean: Vec<f64> = (0..d).map(|j| xs.iter().map(|r| r[j]).sum::<f64>() / n as f64).collect();
            let scale: Vec<f64> = (0..d).map(|j| {
                let v = (xs.iter().map(|r| (r[j] - mean[j]).powi(2)).sum::<f64>() / n as f64).sqrt();
                if v == 0.0 { 1.0 } else { v } }).collect();
            let xc: Vec<Vec<f64>> = xs.iter().map(|r| (0..d).map(|j| (r[j] - mean[j]) / scale[j]).collect()).collect();
            // Dual form (n << d for pooled audio): K = Xc Xc^T, alpha solves
            // (K + lam*n*I) alpha = y-ym, w = Xc^T alpha. Same ridge solution.
            let mut kmat = vec![0.0; n*n];
            for i in 0..n { for j in i..n {
                let v: f64 = xc[i].iter().zip(&xc[j]).map(|(a,b)| a*b).sum();
                kmat[i*n+j]=v; kmat[j*n+i]=v; } }
            let mut ws = Vec::new(); let mut bias = Vec::new();
            for c in 0..n_classes {
                let y: Vec<f64> = ls.iter().map(|&l| if l == c { 1.0 } else { 0.0 }).collect();
                let ym = y.iter().sum::<f64>() / n as f64;
                let rhs: Vec<f64> = y.iter().map(|v| v-ym).collect();
                let alpha = RidgeReadout::solve_ab(&kmat, &rhs, lam, n);
                let w: Vec<f64> = (0..d).map(|j|
                    xc.iter().zip(&alpha).map(|(r,&a)| r[j]*a).sum()).collect();
                ws.push(w); bias.push(ym);
            }
            (mean, scale, ws, bias)
        };
        let mut best = (f64::INFINITY, lambdas[0]);
        for lam in lambdas {
            let (m, s, ws, bias) = solve_all(&x[..x.len() - n_val], &labels[..labels.len() - n_val], lam);
            let err: f64 = x[x.len() - n_val..].iter().zip(&labels[labels.len() - n_val..]).map(|(r, &l)| {
                (0..n_classes).map(|c| {
                    let p = bias[c] + r.iter().enumerate().map(|(j, &v)| ((v - m[j]) / s[j]) * ws[c][j]).sum::<f64>();
                    (p - if l == c { 1.0 } else { 0.0 }).powi(2)
                }).sum::<f64>()
            }).sum::<f64>() / n_val as f64;
            if err < best.0 { best = (err, lam); }
        }
        let (mean, scale, w, bias) = solve_all(x, labels, best.1);
        Self { mean, scale, w, bias }
    }
    pub fn predict_one(&self, x: &[f64]) -> usize {
        (0..self.w.len()).max_by(|&a, &b| {
            let score = |c: usize| self.bias[c]
                + x.iter().enumerate().map(|(j, &v)| ((v - self.mean[j]) / self.scale[j]) * self.w[c][j]).sum::<f64>();
            score(a).partial_cmp(&score(b)).unwrap()
        }).unwrap()
    }
}

/// Audio front-end (std-only): Hann-windowed DFT frames -> mel filterbank.
/// Returns per-frame complex mel-band values (weighted sum of DFT bins),
/// from which magnitude / log-mel / phase variants are derived. Keeping
/// the complex form lets callers run envelope-preserving phase ablations
/// (constant per-band rotation changes phase, not magnitude/envelope).
pub fn complex_mel_frames(wave: &[f64], sample_rate: f64, win: usize, hop: usize, n_mel: usize)
    -> Vec<Vec<C64>> {
    let hz2mel = |f: f64| 2595.0 * (1.0 + f / 700.0).log10();
    let mel2hz = |m: f64| 700.0 * (10f64.powf(m / 2595.0) - 1.0);
    let (lo, hi) = (hz2mel(50.0), hz2mel(sample_rate / 2.0));
    let pts: Vec<f64> = (0..n_mel + 2).map(|i| mel2hz(lo + (hi - lo) * i as f64 / (n_mel + 1) as f64)).collect();
    let bin = |f: f64| (f * win as f64 / sample_rate).floor() as usize;
    let mut frames = Vec::new();
    let mut start = 0;
    while start + win <= wave.len() {
        // cached DFT twiddles + Hann window (identical values, v0.2.0)
        thread_local! { static DFT: std::cell::RefCell<std::collections::HashMap<usize,(Vec<Vec<C64>>,Vec<f64>)>>
            = std::cell::RefCell::new(std::collections::HashMap::new()); }
        let (tw, hann) = DFT.with(|c| c.borrow_mut().entry(win).or_insert_with(|| {
            let tw = (0..=win/2).map(|k| (0..win).map(|t|
                C64::exp_i(-2.0 * PI * (k * t) as f64 / win as f64)).collect()).collect();
            let hann = (0..win).map(|t| 0.5 - 0.5 * (2.0 * PI * t as f64 / (win - 1) as f64).cos()).collect();
            (tw, hann)
        }).clone());
        let spec: Vec<C64> = (0..=win / 2).map(|k| {
            let mut s = C64::default();
            for t in 0..win { s += tw[k][t] * (wave[start + t] * hann[t]); }
            s
        }).collect();
        let frame: Vec<C64> = (0..n_mel).map(|m| {
            let (a, b, c) = (bin(pts[m]), bin(pts[m + 1]), bin(pts[m + 2]));
            let mut s = C64::default();
            for k in a..=c.min(win / 2) {
                let wgt = if k <= b { if b > a { (k - a) as f64 / (b - a) as f64 } else { 1.0 } }
                          else if c > b { (c - k) as f64 / (c - b) as f64 } else { 0.0 };
                s += spec[k] * wgt;
            }
            s
        }).collect();
        frames.push(frame);
        start += hop;
    }
    frames
}

/// Log-mel magnitude frames, per-utterance mean-normalised (v2/v3 input).
pub fn log_mel_frames(wave: &[f64], sample_rate: f64) -> Vec<Vec<f64>> {
    let frames = complex_mel_frames(wave, sample_rate, 256, 128, 24);
    let mut out: Vec<Vec<f64>> = frames.iter().map(|f|
        f.iter().map(|v| (v.abs() + 1e-6).ln()).collect()).collect();
    if !out.is_empty() {
        for j in 0..24 {
            let m = out.iter().map(|r| r[j]).sum::<f64>() / out.len() as f64;
            for r in out.iter_mut() { r[j] -= m; }
        }
    }
    out
}

/// Complex-mel frames as [re, im] pairs scaled by per-frame magnitude,
/// optionally with a constant per-band phase rotation (seeded) — the
/// envelope-preserving phase ablation: magnitudes are unchanged.
pub fn complex_mel_input(wave: &[f64], sample_rate: f64, rotate_seed: Option<u64>) -> Vec<Vec<f64>> {
    let frames = complex_mel_frames(wave, sample_rate, 256, 128, 24);
    let rotations: Vec<C64> = match rotate_seed {
        Some(seed) => { let mut r = Rng::new(seed);
            (0..24).map(|_| C64::exp_i(r.uniform() * 2.0 * PI)).collect() }
        None => vec![C64::new(1.0, 0.0); 24],
    };
    frames.iter().map(|f| {
        let scale = (f.iter().map(|v| v.abs()).sum::<f64>() / 24.0).max(1e-9);
        let mut row = Vec::with_capacity(48);
        for (j, v) in f.iter().enumerate() {
            let v = *v * rotations[j] / scale;
            row.push(v.re); row.push(v.im);
        }
        row
    }).collect()
}

/// Raw-waveform input: block-averaged by `factor`, scalar sequence.
pub fn waveform_input(wave: &[f64], factor: usize) -> Vec<Vec<f64>> {
    wave.chunks(factor).map(|c| vec![c.iter().sum::<f64>() / c.len() as f64]).collect()
}

/// Mean/std/last pooling of per-step features (audio protocol).
pub fn pool(feats: &[Vec<f64>]) -> Vec<f64> {
    let d = feats[0].len(); let n = feats.len() as f64;
    let mean: Vec<f64> = (0..d).map(|j| feats.iter().map(|r| r[j]).sum::<f64>() / n).collect();
    let std: Vec<f64> = (0..d).map(|j|
        (feats.iter().map(|r| (r[j] - mean[j]).powi(2)).sum::<f64>() / n).sqrt()).collect();
    let mut out = mean; out.extend(std); out.extend(feats.last().unwrap().iter().cloned()); out
}

// ---------- v0.3.0: phase-coefficient front-end (recorder PDF) ----------

/// CTT constant alpha_RH = ln(phi)/(2*pi) from the Analog-CTT recorder paper.
pub const ALPHA_RH: f64 = 0.07658724063250828; // ln(phi)/(2pi); PDF prints 0.0765872011 (off by 4e-8)

/// Frequencies scaled from zeta zeros as in recorder PDF eq. (2):
/// f_n = f_min * (f_max/f_min)^(gamma_n/gamma_N). Controls: Log (same
/// count/range), Shuffled (same gamma set, permuted assignment).
pub fn phase_coeff_freqs(kind: FreqKind, n: usize, seed: u64, f_min: f64, f_max: f64) -> Vec<f64> {
    match kind {
        FreqKind::Log => (0..n).map(|i| if n == 1 { f_min }
            else { f_min * (f_max / f_min).powf(i as f64 / (n - 1) as f64) }).collect(),
        _ => {
            let mut g: Vec<f64> = GAMMA_ZEROS[..n].to_vec();
            if kind == FreqKind::Shuffled { Rng::new(seed + 777).shuffle(&mut g); }
            let gmax = GAMMA_ZEROS[n - 1];
            g.iter().map(|x| f_min * (f_max / f_min).powf(x / gmax)).collect()
        }
    }
}

/// Temporal-wedge survival weight, recorder PDF eq. (4), tau = 11 ns.
/// At audio frequencies alpha_RH*omega*tau ~ 1e-4, so this is ~1
/// everywhere in band: a no-op for audio, kept for fidelity, not effect.
pub fn temporal_wedge_weight(freq_hz: f64) -> f64 {
    let omega = 2.0 * PI * freq_hz;
    if (ALPHA_RH * omega * 11e-9).cos() > ALPHA_RH / (2.0 * PI) { 1.0 } else { 0.0 }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PhaseFeat { Full, AmpOnly, PhaseOnly }

/// Phase-coefficient frames: Hann-windowed projection (Goertzel) onto
/// `freqs`, soft sigmoid noise gate (PDF eq. 10, kappa=10, floor =
/// ALPHA_RH * per-frame median amplitude), then per band:
/// Full = [gated log-amp (per-utterance mean-normalised), cos dphi, sin dphi]
/// where dphi = phase-advance deviation from expected advance at f_n
/// (baseband derotation; absolute phase rotates too fast to learn from).
/// AmpOnly drops phase (magnitude control), PhaseOnly drops amplitude.
pub fn phase_coeff_frames(wave: &[f64], sample_rate: f64, freqs: &[f64],
                          win: usize, hop: usize, feat: PhaseFeat) -> Vec<Vec<f64>> {
    let coeffs = phase_coeffs_raw(wave, sample_rate, freqs, win, hop);
    let nb = freqs.len();
    // gated log amplitudes
    let mut logamp: Vec<Vec<f64>> = coeffs.iter().map(|frame| {
        let mut amps: Vec<f64> = frame.iter().map(|v| v.abs()).collect();
        let mut sorted = amps.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let floor = ALPHA_RH * sorted[sorted.len() / 2];
        for a in amps.iter_mut() {
            let gate = 1.0 / (1.0 + (-10.0 * (*a - floor) / floor.max(1e-12)).exp());
            *a *= gate;
        }
        amps.iter().map(|a| (a + 1e-9).ln()).collect()
    }).collect();
    if !logamp.is_empty() {
        for j in 0..nb {
            let m = logamp.iter().map(|r| r[j]).sum::<f64>() / logamp.len() as f64;
            for r in logamp.iter_mut() { r[j] -= m; }
        }
    }
    coeffs.iter().enumerate().map(|(t, frame)| {
        let mut row = Vec::new();
        if feat != PhaseFeat::PhaseOnly { row.extend_from_slice(&logamp[t]); }
        if feat != PhaseFeat::AmpOnly {
            for j in 0..nb {
                let dphi = if t == 0 { 0.0 } else {
                    let expected = 2.0 * PI * freqs[j] * hop as f64 / sample_rate;
                    let d = (frame[j] * coeffs[t - 1][j].conj()).im
                        .atan2((frame[j] * coeffs[t - 1][j].conj()).re) - expected;
                    (d + PI).rem_euclid(2.0 * PI) - PI
                };
                row.push(dphi.cos()); row.push(dphi.sin());
            }
        }
        row
    }).collect()
}

/// Raw complex phase coefficients X_n(tau), PDF eq. (7): Hann STFT
/// evaluated exactly at the scaled-zero frequencies (Goertzel).
pub fn phase_coeffs_raw(wave: &[f64], sample_rate: f64, freqs: &[f64],
                        win: usize, hop: usize) -> Vec<Vec<C64>> {
    let hann: Vec<f64> = (0..win).map(|t|
        0.5 - 0.5 * (2.0 * PI * t as f64 / (win - 1) as f64).cos()).collect();
    let mut frames = Vec::new();
    let mut start = 0;
    while start + win <= wave.len() {
        frames.push(freqs.iter().map(|&f| {
            let mut s = C64::default();
            for t in 0..win {
                s += C64::exp_i(-2.0 * PI * f * t as f64 / sample_rate)
                    * (wave[start + t] * hann[t]);
            }
            s * (2.0 / win as f64)
        }).collect());
        start += hop;
    }
    frames
}

/// Reconstruction from phase coefficients (PDF eq. 12 adapted):
/// overlap-add of Hann-windowed sinusoids at freqs with stored
/// amplitude/phase, normalised by window overlap sum.
pub fn phase_coeff_reconstruct(coeffs: &[Vec<C64>], freqs: &[f64], sample_rate: f64,
                               win: usize, hop: usize, out_len: usize) -> Vec<f64> {
    let hann: Vec<f64> = (0..win).map(|t|
        0.5 - 0.5 * (2.0 * PI * t as f64 / (win - 1) as f64).cos()).collect();
    let mut out = vec![0.0; out_len];
    let mut wsum = vec![0.0; out_len];
    for (fi, frame) in coeffs.iter().enumerate() {
        let start = fi * hop;
        for t in 0..win {
            if start + t >= out_len { break; }
            let mut s = 0.0;
            for (j, &f) in freqs.iter().enumerate() {
                // coeff phase is referenced to frame start (Goertzel above)
                s += (frame[j] * C64::exp_i(2.0 * PI * f * t as f64 / sample_rate)).re;
            }
            out[start + t] += hann[t] * s;
            wsum[start + t] += hann[t];
        }
    }
    for i in 0..out_len { if wsum[i] > 1e-9 { out[i] /= wsum[i]; } }
    out
}

// ---------- v0.3.0: trainable phase network (backprop through oscillators) ----------

/// Trainable version of the oscillator bank: complex input coupling,
/// per-oscillator pole radius and frequency, and readout over
/// [Re z, Im z, |z|^2, Re(z_i conj z_{i+stride})] all train by Adam
/// with exact BPTT gradients (gradient-checked in tests). Initialised
/// from a frequency bank (gamma/log/shuffled) so init effect is testable.
/// No saturating denominator: radius is parameterised < 0.999, stable.
pub struct TrainablePhaseNet {
    pub n_osc: usize, stride: usize,
    log_radius: Vec<f64>, freq: Vec<f64>, w_in: Vec<C64>,
    readout: Vec<f64>, bias: f64, // readout len 4*n_osc-? : re,im,pow,coh(n)
    pub init_freq: Vec<f64>,
}
impl TrainablePhaseNet {
    pub fn new(kind: FreqKind, n_osc: usize, seed: u64) -> Self {
        let cfg = Config::default();
        let freq = frequencies(kind, n_osc, seed, cfg.f_lo, cfg.f_hi);
        let mut rng = Rng::new(seed);
        let log_radius = freq.iter().map(|&f| {
            let r = (-PI * f / 5.0).exp().min(0.999);
            (r / (1.0 - r)).ln() // logit
        }).collect();
        let w_in = (0..n_osc).map(|i| {
            C64::exp_i(i as f64 * 2.399963) * rng.normal()
        }).collect();
        Self { n_osc, stride: 25 % n_osc.max(1), log_radius,
               init_freq: freq.clone(), freq, w_in,
               readout: vec![0.0; 4 * n_osc + 2], bias: 0.0 }
    }
    fn radius(&self, i: usize) -> f64 { 0.999 / (1.0 + (-self.log_radius[i]).exp()) }
    fn pole(&self, i: usize) -> C64 { C64::exp_i(2.0 * PI * self.freq[i]) * self.radius(i) }
    fn features(&self, z: &[C64], u: f64) -> Vec<f64> {
        let n = self.n_osc; let mut f = Vec::with_capacity(4 * n + 2);
        f.push(u); f.push(u * u);
        f.extend(z.iter().map(|v| v.re));
        f.extend(z.iter().map(|v| v.im));
        f.extend(z.iter().map(|v| v.re * v.re + v.im * v.im));
        for i in 0..n { let j = (i + self.stride) % n; f.push((z[i] * z[j].conj()).re); }
        f
    }
    /// Forward over scalar input series; returns predictions.
    pub fn predict_series(&self, u: &[f64]) -> Vec<f64> {
        let mut z = vec![C64::default(); self.n_osc];
        u.iter().map(|&x| {
            for i in 0..self.n_osc { z[i] = self.pole(i) * z[i] + self.w_in[i] * x; }
            let f = self.features(&z, x);
            self.bias + f.iter().zip(&self.readout).map(|(a, b)| a * b).sum::<f64>()
        }).collect()
    }
    pub fn frequencies_now(&self) -> &[f64] { &self.freq }
    /// Per-step readout features over a scalar series (for ridge init).
    pub fn features_series(&self, u: &[f64]) -> Vec<Vec<f64>> {
        let mut z = vec![C64::default(); self.n_osc];
        u.iter().map(|&x| {
            for i in 0..self.n_osc { z[i] = self.pole(i) * z[i] + self.w_in[i] * x; }
            self.features(&z, x)
        }).collect()
    }
    /// Initialise readout from a ridge fit on current frozen features,
    /// then train() fine-tunes everything jointly.
    pub fn ridge_init_readout(&mut self, u: &[f64], y: &[f64], washout: usize) {
        let feats = self.features_series(u);
        let ridge = RidgeReadout::fit(&feats[washout..], &y[washout..]);
        let (mean, scale, ym, w) = ridge.weights();
        self.bias = ym - w.iter().zip(mean).zip(scale).map(|((wj, mj), sj)| wj * mj / sj).sum::<f64>();
        self.readout = w.iter().zip(scale).map(|(wj, sj)| wj / sj).collect();
    }

    // Parameter vector packing for Adam / gradient check.
    pub fn params(&self) -> Vec<f64> {
        let mut p = Vec::new();
        p.extend(&self.log_radius); p.extend(&self.freq);
        for w in &self.w_in { p.push(w.re); p.push(w.im); }
        p.extend(&self.readout); p.push(self.bias); p
    }
    pub fn set_params(&mut self, p: &[f64]) {
        let n = self.n_osc;
        self.log_radius = p[0..n].to_vec();
        self.freq = p[n..2 * n].to_vec();
        for i in 0..n { self.w_in[i] = C64::new(p[2 * n + 2 * i], p[2 * n + 2 * i + 1]); }
        self.readout = p[4 * n..8 * n + 2].to_vec();
        self.bias = p[8 * n + 2];
    }
    /// MSE loss (after washout) and exact gradient wrt packed params.
    pub fn loss_and_grad(&self, u: &[f64], y: &[f64], washout: usize) -> (f64, Vec<f64>) {
        let n = self.n_osc; let t_len = u.len();
        // forward, store z
        let mut zs: Vec<Vec<C64>> = Vec::with_capacity(t_len);
        let mut z = vec![C64::default(); n];
        let mut preds = Vec::with_capacity(t_len);
        for &x in u {
            for i in 0..n { z[i] = self.pole(i) * z[i] + self.w_in[i] * x; }
            zs.push(z.clone());
            let f = self.features(&z, x);
            preds.push(self.bias + f.iter().zip(&self.readout).map(|(a, b)| a * b).sum::<f64>());
        }
        let m = (t_len - washout) as f64;
        let loss = (washout..t_len).map(|t| (preds[t] - y[t]).powi(2)).sum::<f64>() / m;
        // gradients
        let mut g_readout = vec![0.0; 4 * n + 2];
        let mut g_bias = 0.0;
        let mut dz_next = vec![C64::default(); n]; // dL/dz_t from future (complex, Wirtinger-style pair)
        let mut g_logr = vec![0.0; n];
        let mut g_freq = vec![0.0; n];
        let mut g_win = vec![C64::default(); n];
        for t in (0..t_len).rev() {
            let z = &zs[t];
            // dL/dz from readout at t
            let mut dz = dz_next.clone();
            if t >= washout {
                let d = 2.0 * (preds[t] - y[t]) / m;
                g_bias += d;
                let f = self.features(z, u[t]);
                for k in 0..4 * n + 2 { g_readout[k] += d * f[k]; }
                for i in 0..n {
                    // re, im, pow terms
                    dz[i].re += d * (self.readout[2 + i] + 2.0 * z[i].re * self.readout[2 + 2 * n + i]);
                    dz[i].im += d * (self.readout[2 + n + i] + 2.0 * z[i].im * self.readout[2 + 2 * n + i]);
                    // coherence: term i: Re(z_i conj(z_j)); term i' where j'=i
                    let j = (i + self.stride) % n;
                    dz[i].re += d * self.readout[2 + 3 * n + i] * z[j].re;
                    dz[i].im += d * self.readout[2 + 3 * n + i] * z[j].im;
                    let ip = (i + n - self.stride) % n;
                    dz[i].re += d * self.readout[2 + 3 * n + ip] * z[ip].re;
                    dz[i].im += d * self.readout[2 + 3 * n + ip] * z[ip].im;
                }
            }
            // backprop z_t = pole*z_{t-1} + w*u_t
            let z_prev: Vec<C64> = if t == 0 { vec![C64::default(); n] } else { zs[t - 1].clone() };
            dz_next = vec![C64::default(); n];
            for i in 0..n {
                let pole = self.pole(i);
                // dL/dpole (complex): dz * conj(z_prev) componentwise via real calculus:
                // z = pole*zp; dL/dpole_re = dz.re*zp.re + dz.im*zp.im? derive:
                // z.re = pr*zp.re - pi*zp.im; z.im = pr*zp.im + pi*zp.re
                // dL/dpr = dz.re*zp.re + dz.im*zp.im
                // dL/dpi = -dz.re*zp.im + dz.im*zp.re
                let dpr = dz[i].re * z_prev[i].re + dz[i].im * z_prev[i].im;
                let dpi = -dz[i].re * z_prev[i].im + dz[i].im * z_prev[i].re;
                // pole = r*(cos,sin), theta=2pi f
                let (r, th) = (self.radius(i), 2.0 * PI * self.freq[i]);
                let dr = dpr * th.cos() + dpi * th.sin();
                let dth = -dpr * r * th.sin() + dpi * r * th.cos();
                // r = 0.999*sigmoid(logr)
                let sig = 1.0 / (1.0 + (-self.log_radius[i]).exp());
                g_logr[i] += dr * 0.999 * sig * (1.0 - sig);
                g_freq[i] += dth * 2.0 * PI;
                // w_in: z += w*u (u real)
                g_win[i].re += dz[i].re * u[t];
                g_win[i].im += dz[i].im * u[t];
                // dz_prev = conj(pole) * dz (real-calculus adjoint)
                dz_next[i] = C64::new(pole.re * dz[i].re + pole.im * dz[i].im,
                                      -pole.im * dz[i].re + pole.re * dz[i].im);
            }
        }
        let mut g = Vec::new();
        g.extend(&g_logr); g.extend(&g_freq);
        for w in &g_win { g.push(w.re); g.push(w.im); }
        g.extend(&g_readout); g.push(g_bias);
        (loss, g)
    }
    /// Adam training on (u,y); returns final train MSE.
    pub fn train(&mut self, u: &[f64], y: &[f64], washout: usize, epochs: usize, lr: f64) -> f64 {
        let mut p = self.params();
        let (mut mt, mut vt) = (vec![0.0; p.len()], vec![0.0; p.len()]);
        // per-group lr scale: freq moves slowly (phase wraps), readout fast
        let n = self.n_osc;
        let scale: Vec<f64> = (0..p.len()).map(|k|
            if k < n { 0.1 } else if k < 2 * n { 0.005 } else { 0.05 }).collect();
        let mut loss = f64::NAN;
        for epoch in 1..=epochs {
            self.set_params(&p);
            let (l, mut g) = self.loss_and_grad(u, y, washout);
            loss = l;
            // global-norm gradient clipping (BPTT stability, v0.3.0)
            let gn = g.iter().map(|v| v * v).sum::<f64>().sqrt();
            if gn > 1.0 { for v in g.iter_mut() { *v /= gn; } }
            for k in 0..p.len() {
                mt[k] = 0.9 * mt[k] + 0.1 * g[k];
                vt[k] = 0.999 * vt[k] + 0.001 * g[k] * g[k];
                let mh = mt[k] / (1.0 - 0.9f64.powi(epoch as i32));
                let vh = vt[k] / (1.0 - 0.999f64.powi(epoch as i32));
                p[k] -= lr * scale[k] * mh / (vh.sqrt() + 1e-8);
            }
        }
        self.set_params(&p);
        loss
    }
    /// Adam with validation early stopping: gradient on u[..len-val],
    /// restore params with best MSE on the validation tail. Prevents
    /// BPTT divergence on some tasks/seeds (observed Mackey-Glass v5).
    pub fn train_early_stop(&mut self, u: &[f64], y: &[f64], washout: usize,
                            val_len: usize, epochs: usize, lr: f64) -> usize {
        let split = u.len() - val_len;
        let eval = |net: &Self| -> f64 {
            let pred = net.predict_series(u);
            pred[split..].iter().zip(&y[split..]).map(|(p, t)| (p - t).powi(2)).sum::<f64>()
                / val_len as f64
        };
        let mut best = (eval(self), self.params(), 0usize);
        let mut p = self.params();
        let (mut mt, mut vt) = (vec![0.0; p.len()], vec![0.0; p.len()]);
        let n = self.n_osc;
        let scale: Vec<f64> = (0..p.len()).map(|k|
            if k < n { 0.1 } else if k < 2 * n { 0.005 } else { 0.05 }).collect();
        for epoch in 1..=epochs {
            self.set_params(&p);
            let (_, mut g) = self.loss_and_grad(&u[..split], &y[..split], washout);
            let gn = g.iter().map(|v| v * v).sum::<f64>().sqrt();
            if gn > 1.0 { for v in g.iter_mut() { *v /= gn; } }
            for k in 0..p.len() {
                mt[k] = 0.9 * mt[k] + 0.1 * g[k];
                vt[k] = 0.999 * vt[k] + 0.001 * g[k] * g[k];
                let mh = mt[k] / (1.0 - 0.9f64.powi(epoch as i32));
                let vh = vt[k] / (1.0 - 0.999f64.powi(epoch as i32));
                p[k] -= lr * scale[k] * mh / (vh.sqrt() + 1e-8);
            }
            if epoch % 5 == 0 {
                self.set_params(&p);
                let v = eval(self);
                if v < best.0 { best = (v, p.clone(), epoch); }
            }
        }
        self.set_params(&best.1);
        best.2
    }
}

// ---------- v0.4.0: perturbation learning (derivative-free) ----------
//
// Americo's suggestion after BPTT failed (v5): learn by perturbation.
// These optimisers minimise a scalar objective over a parameter vector
// theta (here: per-oscillator log-frequency + phase offsets and global
// log-scales around the frozen reservoir; theta=0 is exactly v0.2).
// No gradients, no backprop through time: the reservoir structure and
// the ridge readout stay intact, only theta moves. All three return
// the best theta *evaluated* on the objective (best-on-validation
// checkpointing) and the number of objective evaluations used, so a
// random-search control with the same budget is the honest comparator.

fn clamp_theta(theta: &mut [f64], bounds: &[f64]) {
    for (t, &b) in theta.iter_mut().zip(bounds) { *t = t.clamp(-b, b); }
}

/// SPSA (Spall): simultaneous perturbation stochastic approximation.
/// 2 objective evaluations per iteration regardless of dimension.
/// Gains a_k = a/(k+1+10)^0.602, c_k = c/(k+1)^0.101 (standard exponents).
pub fn perturb_spsa(objective: &mut dyn FnMut(&[f64]) -> f64, dim: usize,
                    iters: usize, a: f64, c: f64, seed: u64,
                    bounds: &[f64]) -> (Vec<f64>, f64, usize) {
    let mut rng = Rng::new(seed);
    let mut theta = vec![0.0; dim];
    let (mut best_theta, mut best_f) = (theta.clone(), f64::INFINITY);
    for k in 0..iters {
        let ak = a / (k as f64 + 11.0).powf(0.602);
        let ck = c / (k as f64 + 1.0).powf(0.101);
        let delta: Vec<f64> = (0..dim)
            .map(|_| if rng.uniform() < 0.5 { -1.0 } else { 1.0 }).collect();
        let mut tp: Vec<f64> = theta.iter().zip(&delta).map(|(t, d)| t + ck * d).collect();
        let mut tm: Vec<f64> = theta.iter().zip(&delta).map(|(t, d)| t - ck * d).collect();
        clamp_theta(&mut tp, bounds); clamp_theta(&mut tm, bounds);
        let fp = objective(&tp); let fm = objective(&tm);
        if fp < best_f { best_f = fp; best_theta = tp; }
        if fm < best_f { best_f = fm; best_theta = tm; }
        for i in 0..dim {
            theta[i] -= ak * (fp - fm) / (2.0 * ck * delta[i]);
        }
        clamp_theta(&mut theta, bounds);
    }
    (best_theta, best_f, 2 * iters)
}

/// Antithetic NES (natural evolution strategies): Gaussian perturbations,
/// gradient estimated from mirrored pairs, plain SGD step on theta.
pub fn perturb_nes(objective: &mut dyn FnMut(&[f64]) -> f64, dim: usize,
                   gens: usize, pairs: usize, sigma: f64, lr: f64, seed: u64,
                   bounds: &[f64]) -> (Vec<f64>, f64, usize) {
    let mut rng = Rng::new(seed);
    let mut theta = vec![0.0; dim];
    let (mut best_theta, mut best_f) = (theta.clone(), f64::INFINITY);
    for _ in 0..gens {
        let mut grad = vec![0.0; dim];
        for _ in 0..pairs {
            let eps: Vec<f64> = (0..dim).map(|_| rng.normal()).collect();
            let mut tp: Vec<f64> = theta.iter().zip(&eps).map(|(t, e)| t + sigma * e).collect();
            let mut tm: Vec<f64> = theta.iter().zip(&eps).map(|(t, e)| t - sigma * e).collect();
            clamp_theta(&mut tp, bounds); clamp_theta(&mut tm, bounds);
            let fp = objective(&tp); let fm = objective(&tm);
            if fp < best_f { best_f = fp; best_theta = tp; }
            if fm < best_f { best_f = fm; best_theta = tm; }
            for i in 0..dim { grad[i] += (fp - fm) / (2.0 * sigma) * eps[i] / pairs as f64; }
        }
        for i in 0..dim { theta[i] -= lr * grad[i]; }
        clamp_theta(&mut theta, bounds);
    }
    (best_theta, best_f, 2 * pairs * gens)
}

/// (1+1)-ES hill climbing with 1/5-rule-style sigma adaptation.
/// `active` masks which coordinates may move (e.g. phase-only or
/// global-scalars-only); inactive coordinates stay at 0. The initial
/// theta=0 evaluation counts toward the budget.
pub fn perturb_evo11(objective: &mut dyn FnMut(&[f64]) -> f64, dim: usize,
                     evals: usize, sigma0: f64, seed: u64,
                     bounds: &[f64], active: &[bool]) -> (Vec<f64>, f64, usize) {
    let mut rng = Rng::new(seed);
    let mut theta = vec![0.0; dim];
    let mut f = objective(&theta);
    let mut sigma = sigma0;
    for _ in 1..evals {
        let mut cand = theta.clone();
        for i in 0..dim { if active[i] { cand[i] += sigma * rng.normal(); } }
        clamp_theta(&mut cand, bounds);
        let fc = objective(&cand);
        if fc < f {
            theta = cand; f = fc;
            sigma *= 0.2f64.exp();          // success: widen
        } else {
            sigma *= (-0.05f64).exp();      // failure: narrow (targets ~20% success)
        }
        sigma = sigma.clamp(1e-4, 1.0);
    }
    (theta, f, evals)
}

/// Jacobi eigendecomposition of a symmetric matrix (flat row-major).
/// Returns (eigenvalues, eigenvector matrix columns flat row-major:
/// v[row*n+col] is component `row` of eigenvector `col`).
fn jacobi_eigen(a_in: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = a_in.to_vec();
    let mut v = vec![0.0; n*n];
    for i in 0..n { v[i*n+i] = 1.0; }
    for _sweep in 0..100 {
        let mut off = 0.0;
        for i in 0..n { for j in (i+1)..n { off += a[i*n+j]*a[i*n+j]; } }
        if off < 1e-24 { break; }
        for p in 0..n { for q in (p+1)..n {
            let apq = a[p*n+q];
            if apq.abs() < 1e-300 { continue; }
            let theta = 0.5 * (a[q*n+q] - a[p*n+p]) / apq;
            let t = theta.signum() / (theta.abs() + (theta*theta + 1.0).sqrt());
            let c = 1.0 / (t*t + 1.0).sqrt();
            let s = t * c;
            for k in 0..n {
                let (akp, akq) = (a[k*n+p], a[k*n+q]);
                a[k*n+p] = c*akp - s*akq;
                a[k*n+q] = s*akp + c*akq;
            }
            for k in 0..n {
                let (apk, aqk) = (a[p*n+k], a[q*n+k]);
                a[p*n+k] = c*apk - s*aqk;
                a[q*n+k] = s*apk + c*aqk;
            }
            for k in 0..n {
                let (vkp, vkq) = (v[k*n+p], v[k*n+q]);
                v[k*n+p] = c*vkp - s*vkq;
                v[k*n+q] = s*vkp + c*vkq;
            }
        }}
    }
    ((0..n).map(|i| a[i*n+i]).collect(), v)
}

/// Full CMA-ES (Hansen's (mu/mu_w, lambda)-CMA with rank-one + rank-mu
/// covariance update and CSA step-size control), starting at theta=0.
/// Population lambda = 4 + floor(3 ln dim). Samples are clamped to
/// `bounds` before evaluation (and the clamped point is what the
/// update sees). The theta=0 evaluation counts toward `evals`; whole
/// generations run while they fit in the remaining budget, so the
/// number of evaluations used may be less than `evals` by < lambda.
/// Returns (best theta evaluated, its objective, evaluations used).
pub fn perturb_cma(objective: &mut dyn FnMut(&[f64]) -> f64, dim: usize,
                   evals: usize, sigma0: f64, seed: u64,
                   bounds: &[f64]) -> (Vec<f64>, f64, usize) {
    let n = dim;
    let lambda = 4 + (3.0 * (n as f64).ln()) as usize;
    let mu = lambda / 2;
    let mut weights: Vec<f64> = (0..mu)
        .map(|i| ((mu as f64 + 0.5) / (i as f64 + 1.0)).ln()).collect();
    let wsum: f64 = weights.iter().sum();
    for w in weights.iter_mut() { *w /= wsum; }
    let mueff = 1.0 / weights.iter().map(|w| w*w).sum::<f64>();
    let nf = n as f64;
    let cc = (4.0 + mueff/nf) / (nf + 4.0 + 2.0*mueff/nf);
    let cs = (mueff + 2.0) / (nf + mueff + 5.0);
    let c1 = 2.0 / ((nf + 1.3).powi(2) + mueff);
    let cmu = (2.0 * (mueff - 2.0 + 1.0/mueff) / ((nf + 2.0).powi(2) + mueff))
        .min(1.0 - c1);
    let damps = 1.0 + 2.0 * (((mueff - 1.0)/(nf + 1.0)).sqrt() - 1.0).max(0.0) + cs;
    let chi_n = nf.sqrt() * (1.0 - 1.0/(4.0*nf) + 1.0/(21.0*nf*nf));

    let mut rng = Rng::new(seed);
    let mut mean = vec![0.0; n];
    let mut sigma = sigma0;
    let mut pc = vec![0.0; n];
    let mut ps = vec![0.0; n];
    // C = B diag(d^2) B^T ; inv_sqrt_c = B diag(1/d) B^T
    let mut cov = vec![0.0; n*n];
    let mut bmat = vec![0.0; n*n];
    let mut dvec = vec![1.0; n];
    let mut inv_sqrt_c = vec![0.0; n*n];
    for i in 0..n { cov[i*n+i] = 1.0; bmat[i*n+i] = 1.0; inv_sqrt_c[i*n+i] = 1.0; }

    let mut used = 0usize;
    let mut best_theta = mean.clone();
    let mut best_f = objective(&mean);
    used += 1;
    let mut gen = 0usize;
    while used + lambda <= evals {
        gen += 1;
        // sample lambda offspring: x = mean + sigma * B * (d . z)
        let mut pop: Vec<(f64, Vec<f64>)> = Vec::with_capacity(lambda);
        for _ in 0..lambda {
            let z: Vec<f64> = (0..n).map(|_| rng.normal()).collect();
            let mut x = mean.clone();
            for i in 0..n {
                let mut s = 0.0;
                for j in 0..n { s += bmat[i*n+j] * dvec[j] * z[j]; }
                x[i] += sigma * s;
            }
            clamp_theta(&mut x, bounds);
            let f = objective(&x);
            used += 1;
            if f < best_f { best_f = f; best_theta = x.clone(); }
            pop.push((f, x));
        }
        pop.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        let old_mean = mean.clone();
        for i in 0..n {
            mean[i] = (0..mu).map(|k| weights[k] * pop[k].1[i]).sum();
        }
        let y: Vec<f64> = mean.iter().zip(&old_mean).map(|(m, o)| (m - o) / sigma).collect();
        // evolution path ps (step-size)
        let inv_y: Vec<f64> = (0..n).map(|i|
            (0..n).map(|j| inv_sqrt_c[i*n+j] * y[j]).sum()).collect();
        let ps_coef = (cs * (2.0 - cs) * mueff).sqrt();
        for i in 0..n { ps[i] = (1.0 - cs) * ps[i] + ps_coef * inv_y[i]; }
        let ps_norm = ps.iter().map(|v| v*v).sum::<f64>().sqrt();
        let hsig = if ps_norm / (1.0 - (1.0 - cs).powi(2 * gen as i32)).sqrt() / chi_n
                      < 1.4 + 2.0/(nf + 1.0) { 1.0 } else { 0.0 };
        // evolution path pc (covariance)
        let pc_coef = (cc * (2.0 - cc) * mueff).sqrt();
        for i in 0..n { pc[i] = (1.0 - cc) * pc[i] + hsig * pc_coef * y[i]; }
        // covariance update: rank-one + rank-mu
        let delta_hsig = (1.0 - hsig) * cc * (2.0 - cc);
        let mut new_cov = vec![0.0; n*n];
        for i in 0..n { for j in 0..n {
            let mut s = (1.0 - c1 - cmu) * cov[i*n+j]
                + c1 * (pc[i]*pc[j] + delta_hsig * cov[i*n+j]);
            for k in 0..mu {
                let yi = (pop[k].1[i] - old_mean[i]) / sigma;
                let yj = (pop[k].1[j] - old_mean[j]) / sigma;
                s += cmu * weights[k] * yi * yj;
            }
            new_cov[i*n+j] = s;
        }}
        // symmetrise, then eigendecompose
        for i in 0..n { for j in 0..n {
            cov[i*n+j] = 0.5 * (new_cov[i*n+j] + new_cov[j*n+i]);
        }}
        let (evals_c, evecs) = jacobi_eigen(&cov, n);
        bmat = evecs;
        for i in 0..n { dvec[i] = evals_c[i].max(1e-20).sqrt(); }
        for i in 0..n { for j in 0..n {
            inv_sqrt_c[i*n+j] = (0..n)
                .map(|k| bmat[i*n+k] * bmat[j*n+k] / dvec[k]).sum();
        }}
        // step-size update (CSA)
        sigma *= ((cs / damps) * (ps_norm / chi_n - 1.0)).exp();
        sigma = sigma.clamp(1e-6, 2.0);
    }
    (best_theta, best_f, used)
}

