#!/usr/bin/env python3
"""Extract log-RMS features for PROTOCOL_REAL_DATA.md.

Data is NOT redistributed in this repo. Download first:
  IMS:  https://data.nasa.gov/docs/legacy/IMS.zip
        (NASA Prognostics Data Repository; IMS, Univ. of
        Cincinnati. Citation: J. Lee et al. (2007) "Bearing
        Data Set", NASA Ames.)
  CWRU: https://engineering.case.edu/sites/default/files/<n>.mat
        (Case Western Reserve University Bearing Data Center,
        12k drive-end files listed in the protocol.)

Usage:
  extract_real_bearing_features.py ims  <extracted_ims_dir>  ims.csv
  extract_real_bearing_features.py cwru <dir_with_mat_files> cwru.csv

Output CSV: series,failed,hours,target,in0,in1,in2
target = log RMS vibration; IMS inputs = peer bearings' log RMS;
CWRU input = fan-end log RMS (in1/in2 empty).
"""
import csv
import math
import os
import sys
from datetime import datetime

# Failed bearings per IMS dataset readme.
IMS_FAILED = {"1st_test": {3, 4}, "2nd_test": {1}, "3rd_test": {3}}
CWRU = {97: ("normal", 0), 98: ("normal", 1), 99: ("normal", 2),
        100: ("normal", 3),
        105: ("inner", 0), 106: ("inner", 1), 107: ("inner", 2),
        108: ("inner", 3),
        118: ("ball", 0), 119: ("ball", 1), 120: ("ball", 2),
        121: ("ball", 3),
        130: ("outer", 0), 131: ("outer", 1), 132: ("outer", 2),
        133: ("outer", 3)}


def rms(vals):
    return math.sqrt(sum(v * v for v in vals) / len(vals))


def _ims_file_rms(path):
    import numpy as np
    a = np.loadtxt(path)
    if a.ndim == 1:
        a = a.reshape(-1, 1)
    col_rms = np.sqrt((a ** 2).mean(axis=0))
    if len(col_rms) == 8:
        return [(col_rms[2 * b] + col_rms[2 * b + 1]) / 2
                for b in range(4)]
    return list(col_rms[:4])


def extract_ims(root, out):
    from multiprocessing import Pool
    rows = []
    # NASA archive note: 3rd_test.rar extracts to 4th_test/txt
    # (6324 files, 2004-03-04..2004-04-18) while the bundled
    # readme describes set 3 as 4448 files ending 2004-04-04.
    # Protocol: score all delivered files, lead to final file.
    layout = {"1st_test": ["1st_test"], "2nd_test": ["2nd_test"],
              "3rd_test": ["3rd_test", "4th_test/txt", "4th_test"]}
    for test, candidates in layout.items():
        d = None
        for cand in candidates:
            cand_path = os.path.join(root, cand)
            if os.path.isdir(cand_path) and any(
                    f[0].isdigit() for f in os.listdir(cand_path)):
                d = cand_path
                break
        if d is None:
            raise SystemExit(f"missing {test} under {root}")
        files = sorted(f for f in os.listdir(d) if f[0].isdigit())
        times = [datetime.strptime(f, "%Y.%m.%d.%H.%M.%S")
                 for f in files]
        with Pool(8) as pool:
            rms_rows = pool.map(_ims_file_rms,
                                [os.path.join(d, f) for f in files])
        t0 = times[0]
        log_rms = [[math.log(max(rms_rows[i][b], 1e-12))
                    for i in range(len(files))] for b in range(4)]
        for b in range(4):
            failed = 1 if (b + 1) in IMS_FAILED[test] else 0
            for i, t in enumerate(times):
                peers = [f"{log_rms[p][i]:.6f}" for p in range(4)
                         if p != b]
                rows.append([f"ims_{test}_b{b+1}", failed,
                             f"{(t - t0).total_seconds() / 3600:.4f}",
                             f"{log_rms[b][i]:.6f}"] + peers)
        print(test, len(files), "snapshots",
              f"{(times[-1] - t0).total_seconds() / 3600:.1f} h",
              flush=True)
    write(out, rows)


def extract_cwru(root, out):
    import numpy as np
    from scipy.io import loadmat
    rows = []
    for num, (cond, load) in sorted(CWRU.items()):
        d = loadmat(os.path.join(root, f"{num}.mat"))
        de = d[f"X{num:03d}_DE_time"].ravel()
        fe = d[f"X{num:03d}_FE_time"].ravel()
        win = 1024
        nw = min(len(de), len(fe)) // win
        for w in range(nw):
            seg_de = de[w * win:(w + 1) * win]
            seg_fe = fe[w * win:(w + 1) * win]
            rows.append([
                f"cwru_{cond}_{load}hp",
                0 if cond == "normal" else 1,
                f"{w * win / 12000 / 3600:.6f}",
                f"{math.log(max(float(np.sqrt((seg_de**2).mean())), 1e-12)):.6f}",
                f"{math.log(max(float(np.sqrt((seg_fe**2).mean())), 1e-12)):.6f}",
                "", ""])
        print(num, cond, load, nw, "windows")
    write(out, rows)


def write(out, rows):
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["series", "failed", "hours", "target",
                    "in0", "in1", "in2"])
        w.writerows(rows)
    print(out, len(rows), "rows")


if __name__ == "__main__":
    kind, root, out = sys.argv[1], sys.argv[2], sys.argv[3]
    (extract_ims if kind == "ims" else extract_cwru)(root, out)
