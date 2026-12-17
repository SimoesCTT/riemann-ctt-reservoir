#!/usr/bin/env python3
"""V7 LSTM/GRU baselines (numpy only). See PROTOCOL_V7.md.

Same series as the Rust bench (benchmarks/series_v7.txt dumped by
bench_v7 from the Rust task generators), same splits: washout 200,
train 1500, validation 500, test 1000. Input/target standardised by
train-segment (200:1700) statistics. Adam, grad clip 1.0, truncated
BPTT chunk 64, state carried across chunks, online Adam step per
chunk, max 60 epochs, early stopping patience 8 on validation.
Retrain on train+validation for the selected epoch count from the
same initialisation, then test. Jobs are batched (same cell/hidden/lr)
for speed; each job has its own parameters and data.

Usage: python3 benchmarks/lstm_gru_v7.py [selftest|tune|final]
"""
import sys, time
import numpy as np

TASKS = ["narma", "mackey", "lorenz", "memory"]
CHUNK = 64
MAX_EPOCHS = 60
PATIENCE = 8

def load_series(path="benchmarks/series_v7.txt"):
    data = {}
    with open(path) as f:
        for line in f:
            t, seed, i, u, y = line.split()
            key = (t, int(seed))
            if key not in data:
                data[key] = (np.zeros(3200), np.zeros(3200))
            data[key][0][int(i)] = float(u)
            data[key][1][int(i)] = float(y)
    return data

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))

class Batch:
    """B independent RNNs (same cell/hidden/lr), trained in lockstep."""
    def __init__(self, cell, hidden, lr, jobs, data):
        # jobs: list of (task, seed)
        self.cell, self.H, self.lr, self.jobs = cell, hidden, lr, jobs
        self.B = len(jobs)
        H = hidden
        self.gates = 4 if cell == "lstm" else 3
        self.W = np.zeros((self.B, 1 + H, self.gates * H))
        self.b = np.zeros((self.B, self.gates * H))
        self.head = np.zeros((self.B, H))
        self.head_b = np.zeros(self.B)
        for bi, (task, seed) in enumerate(jobs):
            rng = np.random.default_rng(
                np.random.SeedSequence([seed, TASKS.index(task),
                                        0 if cell == "lstm" else 1]))
            lim = np.sqrt(6.0 / (1 + H + self.gates * H))
            self.W[bi] = rng.uniform(-lim, lim, self.W.shape[1:])
            lim_h = np.sqrt(6.0 / (H + 1))
            self.head[bi] = rng.uniform(-lim_h, lim_h, H)
            if cell == "lstm":
                self.b[bi, H:2*H] = 1.0  # forget-gate bias
        self.xs, self.ys, self.y_mean, self.y_std = [], [], [], []
        for task, seed in jobs:
            u, y = data[(task, seed)]
            um, us = u[200:1700].mean(), u[200:1700].std()
            ym, ys = y[200:1700].mean(), y[200:1700].std()
            self.xs.append((u - um) / us)
            self.ys.append((y - ym) / ys)
            self.y_mean.append(ym); self.y_std.append(ys)
        self.xs = np.array(self.xs).T   # (3200, B)
        self.ys = np.array(self.ys).T
        self.y_mean = np.array(self.y_mean); self.y_std = np.array(self.y_std)
        self.params = [self.W, self.b, self.head, self.head_b]
        self.reset_adam()

    def reset_adam(self):
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.adam_t = 0

    def n_params(self):
        return int(sum(p[0].size if p.ndim > 1 else 1 for p in self.params))

    def step(self, x, h, c):
        """x:(B,) h,c:(B,H) -> h_new, c_new, cache"""
        H = self.H
        concat = np.concatenate([x[:, None], h], axis=1)          # (B,1+H)
        pre = np.einsum('bi,bij->bj', concat, self.W) + self.b     # (B,gates*H)
        if self.cell == "lstm":
            i = sigmoid(pre[:, 0:H]); f = sigmoid(pre[:, H:2*H])
            g = np.tanh(pre[:, 2*H:3*H]); o = sigmoid(pre[:, 3*H:4*H])
            c_new = f * c + i * g
            tanh_c = np.tanh(c_new)
            h_new = o * tanh_c
            cache = (concat, i, f, g, o, c, tanh_c)
            return h_new, c_new, cache
        else:
            r = sigmoid(pre[:, 0:H]); z = sigmoid(pre[:, H:2*H])
            # n = tanh(x*Wx_n + b_n + r * (h @ Wh_n))  (PyTorch form)
            a = x[:, None] * self.W[:, 0, 2*H:] + self.b[:, 2*H:]
            s = np.einsum('bi,bij->bj', h, self.W[:, 1:, 2*H:])
            n = np.tanh(a + r * s)
            h_new = (1 - z) * n + z * h
            cache = (concat, r, z, n, s, h)
            return h_new, c, cache

    def predict_range(self, upto):
        """Forward 0..upto, return standardised predictions (upto,B)."""
        h = np.zeros((self.B, self.H)); c = np.zeros((self.B, self.H))
        preds = np.zeros((upto, self.B))
        for t in range(upto):
            h, c, _ = self.step(self.xs[t], h, c)
            preds[t] = np.einsum('bi,bi->b', h, self.head) + self.head_b
        return preds

    def nrmse(self, preds_std, lo, hi, data):
        out = []
        for bi, (task, seed) in enumerate(self.jobs):
            _, y = data[(task, seed)]
            pred = preds_std[lo:hi, bi] * self.y_std[bi] + self.y_mean[bi]
            yt = y[lo:hi]
            out.append(np.sqrt(np.mean((pred - yt) ** 2)) / yt.std())
        return np.array(out)

    def train_chunk(self, lo, hi, h, c, train_end):
        """Forward+backward over [lo,hi), one Adam step if any loss."""
        H = self.H
        caches, hs = [], []
        for t in range(lo, hi):
            h, c, cache = self.step(self.xs[t], h, c)
            caches.append(cache); hs.append(h)
        loss_idx = [t for t in range(lo, hi) if 200 <= t < train_end]
        if not loss_idx:
            return h, c
        n_loss = len(loss_idx)
        grads = [np.zeros_like(p) for p in self.params]
        dh_next = np.zeros((self.B, H)); dc_next = np.zeros((self.B, H))
        for t in reversed(range(lo, hi)):
            cache = caches[t - lo]
            dh = dh_next.copy()
            if 200 <= t < train_end:
                pred = np.einsum('bi,bi->b', hs[t - lo], self.head) + self.head_b
                dpred = 2.0 * (pred - self.ys[t]) / n_loss        # (B,)
                grads[2] += dpred[:, None] * hs[t - lo]
                grads[3] += dpred
                dh += dpred[:, None] * self.head
            if self.cell == "lstm":
                concat, i, f, g, o, c_prev, tanh_c = cache
                dc = dh * o * (1 - tanh_c ** 2) + dc_next
                dpre = np.concatenate([
                    dc * g * i * (1 - i),
                    dc * c_prev * f * (1 - f),
                    dc * i * (1 - g ** 2),
                    dh * tanh_c * o * (1 - o)], axis=1)
                grads[0] += np.einsum('bi,bj->bij', concat, dpre)
                grads[1] += dpre
                dconcat = np.einsum('bj,bij->bi', dpre, self.W)
                dh_next = dconcat[:, 1:]
                dc_next = dc * f
            else:
                concat, r, z, n, s, h_prev = cache
                dz = dh * (h_prev - n)
                dn = dh * (1 - z)
                dh_prev = dh * z
                dq = dn * (1 - n ** 2)
                dr = dq * s
                ds = dq * r
                dpre_rz = np.concatenate([dr * r * (1 - r),
                                          dz * z * (1 - z)], axis=1)
                grads[0][:, :, :2*H] += np.einsum('bi,bj->bij', concat, dpre_rz)
                grads[1][:, :2*H] += dpre_rz
                # n-gate params: W[0,2H:] (input), W[1:,2H:] (hidden), b[2H:]
                grads[0][:, 0, 2*H:] += self.xs[t][:, None] * dq
                grads[0][:, 1:, 2*H:] += np.einsum('bi,bj->bij', h_prev, ds)
                grads[1][:, 2*H:] += dq
                dconcat = np.einsum('bj,bij->bi', dpre_rz, self.W[:, :, :2*H])
                dh_prev = dh_prev + dconcat[:, 1:] \
                    + np.einsum('bj,bij->bi', ds, self.W[:, 1:, 2*H:])
                dh_next = dh_prev
        self.last_grads_raw = [g.copy() for g in grads]
        # per-job grad clip 1.0
        norms = np.zeros(self.B)
        for g in grads:
            norms += np.sum(g.reshape(self.B, -1) ** 2, axis=1)
        scale = np.minimum(1.0, 1.0 / np.maximum(np.sqrt(norms), 1e-12))
        for gi in range(len(grads)):
            shape = [self.B] + [1] * (grads[gi].ndim - 1)
            grads[gi] = grads[gi] * scale.reshape(shape)
        # Adam
        self.adam_t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for pi in range(len(self.params)):
            self.m[pi] = b1 * self.m[pi] + (1 - b1) * grads[pi]
            self.v[pi] = b2 * self.v[pi] + (1 - b2) * grads[pi] ** 2
            mhat = self.m[pi] / (1 - b1 ** self.adam_t)
            vhat = self.v[pi] / (1 - b2 ** self.adam_t)
            self.params[pi] -= self.lr * mhat / (np.sqrt(vhat) + eps)
        self.W, self.b, self.head, self.head_b = self.params
        return h, c

    def train_epochs(self, train_end, epochs, data=None, track_val=False):
        """Returns (best_epoch, best_val_array) if track_val."""
        best_val, best_epoch, bad = None, 0, 0
        for epoch in range(epochs):
            h = np.zeros((self.B, self.H)); c = np.zeros((self.B, self.H))
            for lo in range(0, train_end, CHUNK):
                h, c = self.train_chunk(lo, min(lo + CHUNK, train_end),
                                        h, c, train_end)
            if track_val:
                val = self.nrmse(self.predict_range(2200), 1700, 2200, data)
                if best_val is None or val.mean() < best_val.mean():
                    best_val, best_epoch, bad = val, epoch, 0
                else:
                    bad += 1
                    if bad >= PATIENCE:
                        break
        return best_epoch, best_val

def run_group(cell, hidden, lr, jobs, data):
    """Early-stop on val, retrain train+val, return test/val/epochs."""
    net = Batch(cell, hidden, lr, jobs, data)
    npar = net.n_params()
    best_epoch, best_val = net.train_epochs(1700, MAX_EPOCHS, data, True)
    net2 = Batch(cell, hidden, lr, jobs, data)  # same init
    net2.train_epochs(2200, best_epoch + 1)
    test = net2.nrmse(net2.predict_range(3200), 2200, 3200, data)
    return test, best_val, best_epoch + 1, npar

def selftest():
    # finite-difference gradient check, both cells, one chunk
    rng = np.random.default_rng(0)
    u = rng.normal(size=3200) * 0.5
    y = rng.normal(size=3200) * 0.5
    data = {("narma", 1): (u, y)}
    for cell in ["lstm", "gru"]:
        net = Batch(cell, 4, 0.0, [("narma", 1)], data)  # lr=0: no update
        def chunk_loss():
            h = np.zeros((1, 4)); c = np.zeros((1, 4)); loss = 0.0
            for t in range(192, 256):
                h, c, _ = net.step(net.xs[t], h, c)
                if t >= 200:
                    pred = np.einsum('bi,bi->b', h, net.head) + net.head_b
                    loss += float((pred[0] - net.ys[t, 0]) ** 2)
            return loss / 56
        h = np.zeros((1, 4)); c = np.zeros((1, 4))
        net.train_chunk(192, 256, h, c, 1700)
        analytic = net.last_grads_raw
        rng2 = np.random.default_rng(1)
        for pi, param in enumerate(net.params):
            for _ in range(6):
                idx = tuple(rng2.integers(0, d) for d in param.shape)
                orig = param[idx]; eps = 1e-6
                param[idx] = orig + eps; lp = chunk_loss()
                param[idx] = orig - eps; lm = chunk_loss()
                param[idx] = orig
                fd = (lp - lm) / (2 * eps)
                assert abs(fd - analytic[pi][idx]) < 1e-5 + 1e-4 * abs(fd), \
                    (cell, pi, idx, analytic[pi][idx], fd)
        print(f"selftest {cell} gradient check ok")
        # training reduces val error on a learnable series
        u2 = np.sin(np.arange(3200) * 0.05)
        y2 = np.sin(np.arange(3200) * 0.05 + 0.5)
        data2 = {("narma", 1): (u2, y2)}
        net = Batch(cell, 16, 0.01, [("narma", 1)], data2)
        before = net.nrmse(net.predict_range(2200), 1700, 2200, data2)[0]
        net.train_epochs(1700, 30)
        after = net.nrmse(net.predict_range(2200), 1700, 2200, data2)[0]
        print(f"selftest {cell} val {before:.4f} -> {after:.4f}")
        assert after < before * 0.5, (cell, before, after)
    print("selftest ok")

def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "final"
    if mode == "selftest":
        selftest(); return
    data = load_series()
    t0 = time.time()
    if mode == "tune":
        for cell in ["lstm", "gru"]:
            for hidden in [32, 64]:
                for lr in [0.003, 0.01]:
                    jobs = [(t, 999) for t in TASKS]
                    net = Batch(cell, hidden, lr, jobs, data)
                    best_epoch, best_val = net.train_epochs(
                        1700, MAX_EPOCHS, data, True)
                    for (task, seed), v in zip(jobs, best_val):
                        print(f"TUNE {cell} hidden={hidden} lr={lr} {task} "
                              f"val={v:.4f} epochs={best_epoch+1}", flush=True)
                    print(f"TUNE {cell} hidden={hidden} lr={lr} "
                          f"mean_val={best_val.mean():.4f}", flush=True)
    else:
        # frozen by seed-999 tuning amendment in PROTOCOL_V7.md
        chosen = {"lstm": (64, 0.003), "gru": (32, 0.003)}
        for cell in ["lstm", "gru"]:
            hidden, lr = chosen[cell]
            jobs = [(t, s) for t in TASKS for s in range(151, 161)]
            test, val, epochs, npar = run_group(cell, hidden, lr, jobs, data)
            for (task, seed), te, va in zip(jobs, test, val):
                print(f"V7RNN {cell} {task} {seed} {te:.6f} {va:.6f} "
                      f"hidden={hidden} lr={lr} epochs={epochs} params={npar}",
                      flush=True)
    print(f"# wall {time.time()-t0:.1f}s", file=sys.stderr)

if __name__ == "__main__":
    main()
