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
    let tw: Vec<Vec<C64>> = TW.with(|c| c.borrow_mut().entry((n, inverse)).or_insert_with(|| {
        let sign = if inverse { 1.0 } else { -1.0 };
        (0..n).map(|k| (0..n).map(|x|
            C64::exp_i(sign*2.0*PI*(k*x) as f64/n as f64)).collect()).collect()
    }).clone());
    for axis in 0..3 {
        let stride = [n*n, n, 1][axis];
        let mut line = vec![C64::default(); n];
        let mut out = vec![C64::default(); n];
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
    if inverse { let s = 1.0/((n*n*n) as f64); for v in data.iter_mut() { *v = *v * s; } }
}

pub struct SpectralField {
    pub n: usize, pub alpha: f64, pub dt: f64,
    k: Vec<[f64;3]>, k2: Vec<f64>, dealias: Vec<bool>, diffusion: Vec<f64>,
    pub omega_hat: Vec<[C64;3]>, feat_mask: Vec<bool>,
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
        Self { n, alpha, dt, k, k2, dealias, diffusion,
               omega_hat: vec![[C64::default();3]; n*n*n], feat_mask }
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
        let u: Vec<Vec<f64>>=(0..3).map(|c|to_real(&u_hat,c)).collect();
        let w: Vec<Vec<f64>>=(0..3).map(|c|to_real(&self.omega_hat,c)).collect();
        // derivatives dw[i][j], du[i][j] as real fields
        let deriv = |hat: &[[C64;3]]| -> Vec<Vec<Vec<f64>>> {
            (0..3).map(|i| (0..3).map(|j| {
                let mut d: Vec<C64> = (0..m).map(|idx| {
                    let v=hat[idx][i]*self.k[idx][j]; C64::new(-v.im, v.re) // i*k*hat
                }).collect();
                dft3(&mut d, n, true); d.iter().map(|v|v.re).collect()
            }).collect()).collect()
        };
        let dw=deriv(&self.omega_hat); let du=deriv(&u_hat);
        // nonlin_i = sum_j w_j du_i/dx_j - u_j dw_i/dx_j ; fft each component
        let mut rhs = vec![[C64::default();3]; m];
        for i in 0..3 {
            let mut d: Vec<C64> = (0..m).map(|idx| {
                let mut s=0.0; for j in 0..3 { s += w[j][idx]*du[i][j][idx] - u[j][idx]*dw[i][j][idx]; }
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

#[derive(Clone, Debug)]
pub struct Config {
    pub n_osc: usize, pub grid: usize, pub alpha: f64, pub freq_kind: FreqKind,
    pub input_gain: f64, pub forcing_gain: f64, pub field_weight: f64,
    pub seed: u64, pub mode: Mode, pub substeps: usize, pub quad: bool,
    pub q_factor: Option<f64>, pub f_lo: f64, pub f_hi: f64, pub coh_stride: usize,
}
impl Default for Config {
    /// v4 config: alpha 0.3, constant-Q=5, quadratic features, coh_stride=25
    /// (odd stride: 47 unique distant coherence pairs; confirmed seeds 81-110).
    fn default() -> Self { Self {
        n_osc:48, grid:6, alpha:0.3, freq_kind:FreqKind::Gamma,
        input_gain:1.0, forcing_gain:6.0, field_weight:1.0, seed:0,
        mode:Mode::Full, substeps:1, quad:true, q_factor:Some(5.0),
        f_lo:0.005, f_hi:0.40, coh_stride:25 } }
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
        let freqs=frequencies(cfg.freq_kind,cfg.n_osc,cfg.seed,cfg.f_lo,cfg.f_hi);
        let poles:Vec<C64>=freqs.iter().map(|&f|{
            let radius=match cfg.q_factor {
                Some(q)=>(-PI*f/q).exp().min(0.999),
                None=>(-(0.03+0.15*f)).exp() };
            C64::exp_i(2.0*PI*f)*radius }).collect();
        let w_in:Vec<Vec<C64>>=(0..cfg.n_osc).map(|i|{
            let phase=C64::exp_i(i as f64*2.399963);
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
    fn normal(x:&[Vec<f64>], y:&[f64]) -> (Vec<f64>,Vec<f64>,f64,Vec<Vec<f64>>,Vec<f64>) {
        let (n,d)=(x.len(),x[0].len());
        let mean:Vec<f64>=(0..d).map(|j|x.iter().map(|r|r[j]).sum::<f64>()/n as f64).collect();
        let scale:Vec<f64>=(0..d).map(|j|{
            let v=(x.iter().map(|r|(r[j]-mean[j]).powi(2)).sum::<f64>()/n as f64).sqrt();
            if v==0.0 {1.0} else {v} }).collect();
        let y_mean=y.iter().sum::<f64>()/n as f64;
        let xc:Vec<Vec<f64>>=x.iter().map(|r|(0..d).map(|j|(r[j]-mean[j])/scale[j]).collect()).collect();
        let mut a=vec![vec![0.0;d];d]; let mut b=vec![0.0;d];
        for (r,&yy) in xc.iter().zip(y) {
            for i in 0..d {
                b[i]+=r[i]*(yy-y_mean);
                for j in i..d { a[i][j]+=r[i]*r[j]; }
            }
        }
        for i in 0..d { for j in 0..i { a[i][j]=a[j][i]; } }
        (mean,scale,y_mean,a,b)
    }
    fn solve_ab(a0:&[Vec<f64>], b:&[f64], lam:f64, n:usize) -> Vec<f64> {
        // Cholesky solve of (A + lam*n*I) w = b; A is SPD Gram matrix.
        // v0.2.0: replaces Gauss-Jordan, same solution, ~3x fewer flops.
        let d=b.len();
        let mut l=vec![vec![0.0;d];d];
        for i in 0..d {
            for j in 0..=i {
                let mut s=a0[i][j] + if i==j {lam*n as f64} else {0.0};
                for k in 0..j { s-=l[i][k]*l[j][k]; }
                if i==j { l[i][j]=s.max(1e-12).sqrt(); }
                else { l[i][j]=s/l[j][j]; }
            }
        }
        let mut y=vec![0.0;d];
        for i in 0..d { let mut s=b[i]; for k in 0..i { s-=l[i][k]*y[k]; } y[i]=s/l[i][i]; }
        let mut w=vec![0.0;d];
        for i in (0..d).rev() { let mut s=y[i]; for k in i+1..d { s-=l[k][i]*w[k]; } w[i]=s/l[i][i]; }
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
    pub fn predict_one(&self,x:&[f64])->f64{
        self.y_mean+x.iter().enumerate().map(|(j,&v)|((v-self.mean[j])/self.scale[j])*self.w[j]).sum::<f64>()
    }
    pub fn predict(&self,x:&[Vec<f64>])->Vec<f64>{ x.iter().map(|r|self.predict_one(r)).collect() }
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
            let mut kmat = vec![vec![0.0; n]; n];
            for i in 0..n { for j in i..n {
                let v: f64 = xc[i].iter().zip(&xc[j]).map(|(a,b)| a*b).sum();
                kmat[i][j]=v; kmat[j][i]=v; } }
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
