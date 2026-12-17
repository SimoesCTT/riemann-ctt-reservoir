"""V3 benchmarks (private): phase-assignment control + phase-native audio.

Question 1 — was shuffled-gamma beating ordered gamma (v2) assignment
luck? In v1/v2 the golden-angle input phases, input-weight rows, forcing
columns and quad coherence-neighbour pairs are all fixed by oscillator
index, so 'shuffled' = a random pairing of the gamma frequency set to
those fixed per-index quantities. V3 separates set / order / assignment:
  gamma_ordered      v2 gamma (ascending freq, golden phase by index)
  gamma_shuffled777  v2 shuffled (permutation stream seed+777)
  gamma_perm9001-04  four independent assignment permutations
  gamma_randphase    ordered freqs, random phases (phase pairing only)
  log_ordered / log_perm9001   same control on the log-spaced set
  random_log / esn   v2 competitors
Regression headline: 30 fresh seeds 20-49 (v2 headline was 10-19,
tuning 0-2), NARMA-10 + Mackey-Glass +10, paired per seed (same data,
same model draws; only the named factor changes).

Question 2 — phase-native / waveform audio vs mel magnitudes, same
speaker-independent FSDD protocol as v2 (2 of 6 speakers held out
rotating, every 2nd utterance, 1000 train / 500 test, mean/std/last
pooling, ridge readout). Inputs:
  mel         v2 24-dim log-mel magnitudes (phase discarded)
  cmel        48-dim [Re,Im] complex mel bands (absolute phase kept)
  cmel_bb     cmel derotated to baseband per band centre (48)
  cmel_bb_mag cmel_bb + log-mel (72)
  cmel_gn / cmel_bb_gn  global-norm variants (spectral envelope kept;
               per-band norm destroys it — see tuning rows)
  mag_dphase  log-mel + cos/sin phase-advance deviation (72)
  wave16/32   analytic waveform block-averaged x16/x32, [Re,Im,|.|]
Pre-registered selection: input/gain/decimation chosen ONLY on tuning
seeds 0-2 (gamma ordered); headline on fresh seeds 20-29. Phase-native
headline input = best tuning mean among the phase-native configs
configs; waveform headline = best among wave configs. Headline audio
also reruns the assignment control on mel (ordered/shuffled777/
perm9001/log/esn) and on the selected phase-native input
(gamma/perm9001/log).

Writes benchmarks/results_v3.json incrementally. Private: do not publish.
Usage: python3 benchmarks/run_v3.py [reg|tune|audio|reg2|all]
"""
import json
import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ctt_reservoir import CTTReservoir, ESNBaseline, RidgeReadout  # noqa: E402
from run_benchmarks import mackey_glass, narma10  # noqa: E402

IMP = {"alpha": 0.3, "damping": ("q", 5.0), "quad": True}
IMP_AUDIO = {**IMP, "input_gain": 4.0}
REG_SEEDS = list(range(20, 50))       # 30 fresh
AUDIO_SEEDS = list(range(20, 30))     # 10 fresh
TUNE_SEEDS = [0, 1, 2]                # tuning only, never headline
OUT = Path(__file__).with_name("results_v3.json")

# name -> (freq_kind, extra kwargs template; perm_offset is seed-relative)
REG_CONDITIONS = {
    "gamma_ordered": ("gamma", {}),
    "gamma_shuffled777": ("shuffled", {}),
    "gamma_perm9001": ("gamma", {"permute_freqs": True, "perm_offset": 9001}),
    "gamma_perm9002": ("gamma", {"permute_freqs": True, "perm_offset": 9002}),
    "gamma_perm9003": ("gamma", {"permute_freqs": True, "perm_offset": 9003}),
    "gamma_perm9004": ("gamma", {"permute_freqs": True, "perm_offset": 9004}),
    "gamma_randphase": ("gamma", {"phase_mode": "random"}),
    "log_ordered": ("log", {}),
    "log_perm9001": ("log", {"permute_freqs": True, "perm_offset": 9001}),
    "random_log": ("random_log", {}),
    "esn": ("esn", {}),
    # diagnostic: does the permutation gap survive without quad features
    # (whose coherence term pairs index-neighbours: adjacent frequencies
    # when ordered, distant frequencies when permuted)?
    "gamma_ordered_noquad": ("gamma", {"quad": False}),
    "gamma_perm9001_noquad": ("gamma", {"quad": False,
                                        "permute_freqs": True,
                                        "perm_offset": 9001}),
    "gamma_ordered_coh24": ("gamma", {"coh_stride": 24}),
    "log_ordered_coh24": ("log", {"coh_stride": 24}),
}

_AUDIO = {}


def _kwargs(template, seed):
    kw = dict(template)
    if "perm_offset" in kw:
        kw["perm_seed"] = seed + kw.pop("perm_offset")
    return kw


def reg_job(args):
    name, task, seed = args
    kind, template = REG_CONDITIONS[name]
    gen = narma10 if task == "narma" else mackey_glass
    u, y = gen(3700, seed)
    if kind == "esn":
        model = ESNBaseline(1, n_units=384, leak=1.0, seed=seed)
    else:
        model = CTTReservoir(1, freq_kind=kind, seed=seed,
                             **{**IMP, **_kwargs(template, seed)})
    feats = model.run(u, washout=200)
    y = y[200:]
    readout = RidgeReadout().fit(feats[:2500], y[:2500])
    pred = readout.predict(feats[2500:3500]).ravel()
    return float(np.sqrt(np.mean((pred - y[2500:3500]) ** 2))
                 / np.std(y[2500:3500]))


def build_caches():
    """Phase-native/waveform FSDD caches in /tmp (dataset not vendored)."""
    from fsdd import (FSDD_DIR, analytic_waveform_features,
                      baseband_complex_mel_features, complex_mel_features,
                      frame_features, load_wav, mag_dphase_features)
    names = ["cmel", "cmel_bb", "cmel_bb_mag", "cmel_gn", "cmel_bb_gn",
             "mag_dphase", "wave16", "wave32"]
    if (all(Path(f"/tmp/fsdd_v3_{n}.npz").exists() for n in names)
            and Path("/tmp/fsdd_clean.npz").exists()):
        return
    data = {n: [] for n in names}
    labels, speakers, mel = [], [], []
    for path in sorted(FSDD_DIR.glob("*.wav")):
        label, speaker, _ = path.stem.split("_")
        x, sr = load_wav(path)
        labels.append(int(label)); speakers.append(speaker)
        mel.append(frame_features(x, sr))
        data["cmel"].append(complex_mel_features(x, sr).astype(np.float32))
        data["cmel_bb"].append(
            baseband_complex_mel_features(x, sr).astype(np.float32))
        data["cmel_bb_mag"].append(
            baseband_complex_mel_features(x, sr, True).astype(np.float32))
        data["cmel_gn"].append(complex_mel_features(
            x, sr, norm="global").astype(np.float32))
        data["cmel_bb_gn"].append(baseband_complex_mel_features(
            x, sr, norm="global").astype(np.float32))
        data["mag_dphase"].append(mag_dphase_features(x, sr).astype(np.float32))
        data["wave16"].append(analytic_waveform_features(x, 16).astype(np.float32))
        data["wave32"].append(analytic_waveform_features(x, 32).astype(np.float32))
    np.savez("/tmp/fsdd_clean.npz", labels=np.array(labels),
             speakers=np.array(speakers),
             feats=np.array(mel, dtype=object))
    for n in names:
        np.savez(f"/tmp/fsdd_v3_{n}.npz", labels=np.array(labels),
                 speakers=np.array(speakers),
                 feats=np.array(data[n], dtype=object))
        print("cache", n, flush=True)


def _init_audio():
    d = np.load("/tmp/fsdd_clean.npz", allow_pickle=True)
    _AUDIO["mel"] = (d["labels"], d["speakers"], d["feats"])
    for n in ("cmel", "cmel_bb", "cmel_bb_mag", "cmel_gn", "cmel_bb_gn",
              "mag_dphase", "wave16", "wave32"):
        d = np.load(f"/tmp/fsdd_v3_{n}.npz", allow_pickle=True)
        assert (d["labels"] == _AUDIO["mel"][0]).all()
        assert (d["speakers"] == _AUDIO["mel"][1]).all()
        _AUDIO[n] = (d["labels"], d["speakers"], d["feats"])


def audio_job(args):
    """args: (input_name, cond_name, seed, gain). cond_name keys into
    REG_CONDITIONS for kind/template (esn handled)."""
    input_name, cond, seed, gain = args
    labels, speakers, feats = _AUDIO[input_name]
    sp = sorted(set(speakers))
    test_sp = {sp[seed % 6], sp[(seed + 1) % 6]}
    tr = [i for i in range(len(labels)) if speakers[i] not in test_sp][::2]
    te = [i for i in range(len(labels)) if speakers[i] in test_sp][::2]
    kind, template = REG_CONDITIONS[cond]
    dim = feats[0].shape[1]
    if kind == "esn":
        model = ESNBaseline(dim, n_units=384, leak=1.0, seed=seed,
                            input_gain=gain / 4.0)
    else:
        model = CTTReservoir(dim, freq_kind=kind, seed=seed,
                             **{**IMP, "input_gain": gain,
                                **_kwargs(template, seed)})
    def pooled(idxs):
        X = []
        for i in idxs:
            f = model.run(feats[i].astype(float))
            X.append(np.concatenate([f.mean(0), f.std(0), f[-1]]))
        return np.array(X)
    Xtr, Xte = pooled(tr), pooled(te)
    readout = RidgeReadout().fit(Xtr, np.eye(10)[labels[tr]])
    pred = np.argmax(readout.predict(Xte), axis=1)
    return float(np.mean(pred == labels[te]))


_TCRIT = {2: 4.303, 9: 2.262, 29: 2.045}


def summarise(vals):
    v = np.array(vals, float)
    t = _TCRIT.get(len(v) - 1, 1.96)
    return {"per_seed": [round(float(x), 4) for x in v],
            "mean": round(float(v.mean()), 4),
            "std": round(float(v.std(ddof=1)), 4),
            "ci95": round(float(t * v.std(ddof=1) / np.sqrt(len(v))), 4)}


def paired(a_vals, b_vals, lower_better=True):
    """Paired per-seed comparison a vs b. diff = a-b."""
    a, b = np.array(a_vals, float), np.array(b_vals, float)
    d = a - b
    n = len(d)
    t = _TCRIT.get(n - 1, 1.96)
    wins = int(np.sum(d < 0) if lower_better else np.sum(d > 0))
    losses = int(np.sum(d > 0) if lower_better else np.sum(d < 0))
    m = wins + losses
    # two-sided exact sign test
    k = min(wins, losses)
    p = min(1.0, 2 * sum(math.comb(m, i) for i in range(k + 1)) / 2 ** m) if m else 1.0
    return {"mean_diff_a_minus_b": round(float(d.mean()), 4),
            "ci95": round(float(t * d.std(ddof=1) / np.sqrt(n)), 4),
            "a_wins": wins, "b_wins": losses, "n": n,
            "sign_test_p": round(float(p), 4)}


def load_out():
    if OUT.exists():
        return json.loads(OUT.read_text())
    return {"_meta": {
        "config": "alpha=0.3,Q=5,quad; audio gain per input (tuned 0-2)",
        "reg_seeds": REG_SEEDS, "audio_seeds": AUDIO_SEEDS,
        "tune_seeds": TUNE_SEEDS,
        "note": "headline seeds fresh (v2 headline 10-19); tuning 0-2 only"}}


def save(out):
    OUT.write_text(json.dumps(out, indent=2))


def run_reg(pool, out, t0):
    out.setdefault("regression", {})
    for name in REG_CONDITIONS:
        if name in out["regression"]:
            continue
        entry = {}
        for task in ("narma", "mackey"):
            vals = pool.map(reg_job, [(name, task, s) for s in REG_SEEDS])
            entry[task] = summarise(vals)
        out["regression"][name] = entry
        save(out)
        print("reg", name, entry["narma"]["mean"], entry["mackey"]["mean"],
              f"{time.time()-t0:.0f}s", flush=True)
    # perm-average pseudo-condition: mean of the 4 perm draws per seed
    for task in ("narma", "mackey"):
        perms = [out["regression"][f"gamma_perm900{i}"][task]["per_seed"]
                 for i in (1, 2, 3, 4)]
        avg = np.mean(perms, axis=0)
        out["regression"].setdefault("gamma_perm_mean4", {})[task] = \
            summarise(avg)
    pairs = [("gamma_ordered", "gamma_shuffled777"),
             ("gamma_ordered", "gamma_perm_mean4"),
             ("gamma_ordered", "gamma_randphase"),
             ("gamma_perm_mean4", "log_perm9001"),
             ("gamma_ordered", "log_ordered"),
             ("gamma_ordered", "random_log"),
             ("gamma_ordered", "esn"),
             ("log_ordered", "log_perm9001"),
             ("gamma_shuffled777", "gamma_perm_mean4"),
             ("gamma_ordered_noquad", "gamma_perm9001_noquad"),
             ("gamma_ordered", "gamma_ordered_noquad")]
    out["regression_paired"] = {}
    for a, b in pairs:
        out["regression_paired"][f"{a} vs {b}"] = {
            task: paired(out["regression"][a][task]["per_seed"],
                         out["regression"][b][task]["per_seed"])
            for task in ("narma", "mackey")}
    save(out)


TUNE_CONFIGS = ([(n, g) for n in ("cmel", "cmel_bb", "cmel_bb_mag",
                                   "cmel_gn", "cmel_bb_gn", "mag_dphase")
                 for g in (2.0, 4.0)]
                + [(n, g) for n in ("wave16", "wave32")
                   for g in (4.0, 8.0)])


def run_tune(pool, out, t0):
    out.setdefault("audio_tuning", {})
    for input_name, gain in TUNE_CONFIGS:
        key = f"{input_name}_gain{gain:g}"
        if key in out["audio_tuning"]:
            continue
        vals = pool.map(audio_job, [(input_name, "gamma_ordered", s, gain)
                                    for s in TUNE_SEEDS])
        out["audio_tuning"][key] = summarise(vals)
        save(out)
        print("tune", key, out["audio_tuning"][key]["mean"],
              f"{time.time()-t0:.0f}s", flush=True)
    phase = [(k, v["mean"]) for k, v in out["audio_tuning"].items()
             if not k.startswith("wave")]
    wave = [(k, v["mean"]) for k, v in out["audio_tuning"].items()
            if k.startswith("wave")]
    def parse(key):
        name, g = key.rsplit("_gain", 1)
        return name, float(g)
    out["audio_selected"] = {
        "phase_native": dict(zip(("input", "gain"),
                                 parse(max(phase, key=lambda kv: kv[1])[0]))),
        "waveform": dict(zip(("input", "gain"),
                             parse(max(wave, key=lambda kv: kv[1])[0]))),
        "rule": "max tuning mean on seeds 0-2, gamma_ordered; "
                "headline seeds 20-29 untouched by selection"}
    save(out)
    print("selected", out["audio_selected"], flush=True)


def run_audio(pool, out, t0):
    sel = out["audio_selected"]
    pn, pg = sel["phase_native"]["input"], sel["phase_native"]["gain"]
    wn, wg = sel["waveform"]["input"], sel["waveform"]["gain"]
    # (label, input, condition, gain); mel gain 4 = v2 config
    jobs = [("mel_gamma_ordered", "mel", "gamma_ordered", 4.0),
            ("mel_gamma_shuffled777", "mel", "gamma_shuffled777", 4.0),
            ("mel_gamma_perm9001", "mel", "gamma_perm9001", 4.0),
            ("mel_log_ordered", "mel", "log_ordered", 4.0),
            ("mel_esn", "mel", "esn", 4.0),
            (f"{pn}_gamma_ordered", pn, "gamma_ordered", pg),
            (f"{pn}_gamma_perm9001", pn, "gamma_perm9001", pg),
            (f"{pn}_log_ordered", pn, "log_ordered", pg),
            (f"{wn}_gamma_ordered", wn, "gamma_ordered", wg)]
    out.setdefault("fsdd", {})
    for label, input_name, cond, gain in jobs:
        if label in out["fsdd"]:
            continue
        vals = pool.map(audio_job, [(input_name, cond, s, gain)
                                    for s in AUDIO_SEEDS])
        out["fsdd"][label] = summarise(vals)
        save(out)
        print("fsdd", label, out["fsdd"][label]["mean"],
              f"{time.time()-t0:.0f}s", flush=True)
    pairs = [("mel_gamma_ordered", "mel_gamma_shuffled777"),
             ("mel_gamma_ordered", "mel_gamma_perm9001"),
             ("mel_gamma_ordered", "mel_log_ordered"),
             ("mel_gamma_ordered", "mel_esn"),
             (f"{pn}_gamma_ordered", "mel_gamma_ordered"),
             (f"{pn}_gamma_ordered", f"{pn}_gamma_perm9001"),
             (f"{pn}_gamma_ordered", f"{pn}_log_ordered"),
             (f"{wn}_gamma_ordered", "mel_gamma_ordered")]
    out["fsdd_paired"] = {
        f"{a} vs {b}": paired(out["fsdd"][a]["per_seed"],
                               out["fsdd"][b]["per_seed"],
                               lower_better=False)
        for a, b in pairs}
    save(out)


# Seed 75 excluded: its NARMA-10 target series diverges to inf
# (generator instability, found 2026-12-17 before any reg2 result was
# recorded); replaced by next fresh seed 80 for both tasks so all
# conditions stay paired on 30 seeds.
REG2_SEEDS = [s for s in range(50, 81) if s != 75]
# Baselines included (2026-12-17 daily run) so the coh24 candidate is
# paired against log/random/shuffled/ESN on the same fresh seeds,
# per the standing honest-protocol rule.
REG2_CONDITIONS = ["gamma_ordered", "gamma_perm9001",
                   "gamma_ordered_coh24", "log_ordered_coh24",
                   "gamma_shuffled777", "log_ordered", "random_log", "esn"]


def run_reg2(pool, out, t0):
    """Confirmatory: strided coherence hypothesis, fresh seeds 50-79."""
    out["_meta"]["reg2_seeds"] = REG2_SEEDS
    out["_meta"]["reg2_seed_note"] = (
        "seed 75 excluded (NARMA target diverges to inf), replaced by 80")
    out.setdefault("regression_confirm", {})
    for name in REG2_CONDITIONS:
        if name in out["regression_confirm"]:
            continue
        entry = {}
        for task in ("narma", "mackey"):
            vals = pool.map(reg_job, [(name, task, s) for s in REG2_SEEDS])
            entry[task] = summarise(vals)
        out["regression_confirm"][name] = entry
        save(out)
        print("reg2", name, entry["narma"]["mean"],
              entry["mackey"]["mean"], f"{time.time()-t0:.0f}s", flush=True)
    pairs = [("gamma_ordered_coh24", "gamma_ordered"),
             ("gamma_ordered_coh24", "gamma_perm9001"),
             ("gamma_ordered_coh24", "log_ordered_coh24"),
             ("gamma_ordered_coh24", "gamma_shuffled777"),
             ("gamma_ordered_coh24", "log_ordered"),
             ("gamma_ordered_coh24", "random_log"),
             ("gamma_ordered_coh24", "esn"),
             ("gamma_ordered", "log_ordered"),
             ("gamma_ordered", "random_log"),
             ("gamma_ordered", "esn")]
    out["regression_confirm_paired"] = {
        f"{a} vs {b}": {task: paired(
            out["regression_confirm"][a][task]["per_seed"],
            out["regression_confirm"][b][task]["per_seed"])
            for task in ("narma", "mackey")} for a, b in pairs}
    save(out)


def main():
    phase = sys.argv[1] if len(sys.argv) > 1 else "all"
    t0 = time.time()
    needs_audio = phase in ("tune", "audio", "all")
    if needs_audio:
        build_caches()
    out = load_out()
    with Pool(4, initializer=_init_audio if needs_audio else None) as pool:
        if phase in ("reg", "all"):
            run_reg(pool, out, t0)
        if phase in ("tune", "all"):
            run_tune(pool, out, t0)
        if phase in ("audio", "all"):
            run_audio(pool, out, t0)
        if phase in ("reg2", "all"):
            run_reg2(pool, out, t0)
    out["_meta"]["last_run_seconds"] = round(time.time() - t0, 1)
    save(out)
    print("wrote", OUT, out["_meta"]["last_run_seconds"], "s")


if __name__ == "__main__":
    main()
