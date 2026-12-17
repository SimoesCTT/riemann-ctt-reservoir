"""V2 benchmarks: improved config, fresh seeds, real audio, ablations.

Improved config (tuned on seeds 0-2 only): alpha=0.3, constant-Q damping
Q=5, quadratic/phase-coherence features. Headline evaluation uses fresh
seeds 10-19 so tuning seeds never appear in the reported means.

Tasks: NARMA-10, Mackey-Glass +10, FSDD real spoken digits
(speaker-independent: 2 of 6 speakers held out, rotating; every 2nd
utterance used -> 1000 train / 500 test). Ablations: osc_only, field_only,
phase-scrambled audio, frame-order-shuffled audio. Sweeps (3 tuning
seeds): alpha, substeps (field layers), n_osc (zeros), gamma vs log.

FSDD framed features are cached in /tmp/fsdd_{clean,scramble}.npz
(build with benchmarks/fsdd.py; dataset itself is not vendored).
Writes benchmarks/results_v2.json. Private prototype: do not publish.
"""
import json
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
# Audio: 24-dim normalised mel input; gain~sqrt(input_dim) undoes the
# 1/sqrt(dim) weight scaling (tuned seed 0: gain4 76.4% vs gain1 73.0%).
IMP_AUDIO = {**IMP, "input_gain": 4.0}
KINDS = ["gamma", "gamma_log", "log", "random_log", "shuffled_log", "esn"]
SEEDS = list(range(10, 20))

_AUDIO = {}


def _init_audio():
    for name in ("clean", "scramble"):
        d = np.load(f"/tmp/fsdd_{name}.npz", allow_pickle=True)
        _AUDIO[name] = (d["labels"], d["speakers"], d["feats"])


def reg_job(args):
    kind, task, seed, kw = args
    gen = narma10 if task == "narma" else mackey_glass
    u, y = gen(3700, seed)
    if kind == "esn":
        model = ESNBaseline(1, n_units=384, leak=1.0, seed=seed)
    else:
        model = CTTReservoir(1, freq_kind=kind, seed=seed, **kw)
    feats = model.run(u, washout=200)
    y = y[200:]
    readout = RidgeReadout().fit(feats[:2500], y[:2500])
    pred = readout.predict(feats[2500:3500]).ravel()
    return float(np.sqrt(np.mean((pred - y[2500:3500]) ** 2))
                 / np.std(y[2500:3500]))


def audio_job(args):
    kind, seed, kw, variant = args  # variant: clean|scramble|frameshuffle
    labels, speakers, feats = _AUDIO["scramble" if variant == "scramble"
                                     else "clean"]
    sp = sorted(set(speakers))
    test_sp = {sp[seed % 6], sp[(seed + 1) % 6]}
    tr = [i for i in range(len(labels)) if speakers[i] not in test_sp][::2]
    te = [i for i in range(len(labels)) if speakers[i] in test_sp][::2]
    if kind == "esn":
        model = ESNBaseline(24, n_units=384, leak=1.0, seed=seed)
    else:
        model = CTTReservoir(24, freq_kind=kind, seed=seed, **kw)
    rng = np.random.default_rng(seed + 4242)

    def pooled(idxs):
        X = []
        for i in idxs:
            seq = feats[i]
            if variant == "frameshuffle":
                seq = seq[rng.permutation(len(seq))]
            f = model.run(seq)
            X.append(np.concatenate([f.mean(0), f.std(0), f[-1]]))
        return np.array(X)

    Xtr, Xte = pooled(tr), pooled(te)
    readout = RidgeReadout().fit(Xtr, np.eye(10)[labels[tr]])
    pred = np.argmax(readout.predict(Xte), axis=1)
    return float(np.mean(pred == labels[te]))


def summarise(vals):
    v = np.array(vals)
    return {"per_seed": [round(float(x), 4) for x in v],
            "mean": round(float(v.mean()), 4),
            "std": round(float(v.std(ddof=1)), 4),
            "ci95": round(float(1.96 * v.std(ddof=1) / np.sqrt(len(v))), 4)}


def main():
    t0 = time.time()
    out = {"_meta": {"improved_config": "alpha=0.3,Q=5,quad",
                     "headline_seeds": SEEDS,
                     "note": "tuned on seeds 0-2; headline seeds fresh"}}
    with Pool(3, initializer=_init_audio) as pool:
        # --- headline regression, 10 fresh seeds ---
        out["regression"] = {}
        for kind in KINDS:
            kw = {} if kind == "esn" else IMP
            entry = {}
            for task in ("narma", "mackey"):
                vals = pool.map(reg_job,
                                [(kind, task, s, kw) for s in SEEDS])
                entry[task] = summarise(vals)
            out["regression"][kind] = entry
            print("reg", kind, entry["narma"]["mean"],
                  entry["mackey"]["mean"], f"{time.time()-t0:.0f}s",
                  flush=True)
        # --- legacy config reference (gamma/log, 10 seeds) ---
        out["regression_legacy"] = {}
        for kind in ("gamma", "log"):
            entry = {}
            for task in ("narma", "mackey"):
                vals = pool.map(reg_job,
                                [(kind, task, s, {}) for s in SEEDS])
                entry[task] = summarise(vals)
            out["regression_legacy"][kind] = entry
            print("reg-legacy", kind, entry["narma"]["mean"],
                  entry["mackey"]["mean"], flush=True)
        # --- field/oscillator ablation, regression ---
        out["ablation_regression"] = {}
        for mode in ("osc_only", "field_only"):
            kw = {**IMP, "mode": mode}
            entry = {}
            for task in ("narma", "mackey"):
                vals = pool.map(reg_job,
                                [("gamma", task, s, kw) for s in SEEDS])
                entry[task] = summarise(vals)
            out["ablation_regression"][mode] = entry
            print("abl-reg", mode, entry["narma"]["mean"],
                  entry["mackey"]["mean"], flush=True)
        # --- sweeps, tuning seeds 0-2, gamma vs log ---
        sweeps = {
            "alpha": [{"alpha": a} for a in (0.01, 0.03, 0.1, 0.3, 0.6)],
            "substeps": [{"substeps": s} for s in (1, 2, 4)],
            "n_osc": [{"n_osc": n} for n in (24, 48, 96, 128)],
        }
        out["sweeps"] = {}
        for name, variants in sweeps.items():
            out["sweeps"][name] = []
            for delta in variants:
                kw = {**IMP, **delta}
                row = {"delta": {k: v for k, v in delta.items()}}
                for kind in ("gamma", "log"):
                    for task in ("narma", "mackey"):
                        vals = pool.map(
                            reg_job,
                            [(kind, task, s, kw) for s in (0, 1, 2)])
                        row[f"{kind}_{task}"] = round(float(np.mean(vals)), 4)
                out["sweeps"][name].append(row)
                print("sweep", name, row, flush=True)
        # --- real audio, 10 seeds ---
        out["fsdd"] = {}
        for kind in KINDS:
            kw = {} if kind == "esn" else IMP_AUDIO
            vals = pool.map(audio_job,
                            [(kind, s, kw, "clean") for s in SEEDS])
            out["fsdd"][kind] = summarise(vals)
            print("fsdd", kind, out["fsdd"][kind]["mean"],
                  f"{time.time()-t0:.0f}s", flush=True)
        # --- audio ablations, gamma, 10 seeds ---
        out["fsdd_ablation"] = {}
        abl = [("osc_only", {**IMP_AUDIO, "mode": "osc_only"}, "clean"),
               ("field_only", {**IMP_AUDIO, "mode": "field_only"}, "clean"),
               ("phase_scramble", IMP_AUDIO, "scramble"),
               ("frame_shuffle", IMP_AUDIO, "frameshuffle")]
        for name, kw, variant in abl:
            vals = pool.map(audio_job,
                            [("gamma", s, kw, variant) for s in SEEDS])
            out["fsdd_ablation"][name] = summarise(vals)
            print("fsdd-abl", name, out["fsdd_ablation"][name]["mean"],
                  f"{time.time()-t0:.0f}s", flush=True)
    out["_meta"]["seconds"] = round(time.time() - t0, 1)
    path = Path(__file__).with_name("results_v2.json")
    path.write_text(json.dumps(out, indent=2))
    print("wrote", path, out["_meta"]["seconds"], "s")


if __name__ == "__main__":
    main()
