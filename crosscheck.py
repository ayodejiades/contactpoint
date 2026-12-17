"""A check on real curves that does not use the simulator or the network.

Where a tap shows a sharp attraction dip just before the push, the bottom of the dip
marks contact. We pick those curves by the depth and sharpness of the dip, and compare
each detector's answer with it. We first measure, on simulated taps with a known
answer, how good this reference is. It shares the ringing removal with our method.

Usage: python crosscheck.py   (run detect.py for both samples first)
"""
import json

import joblib
import numpy as np

import detect
from contact import wavemode as W


def dip(x, probe, free, ns):
    """Dip position and whether it is a clear one."""
    y, _ = W.remove_drive(W.inverse_force(x, probe), free)
    lo, hi = detect.approach_window(ns)
    i = lo + y[:, lo:hi].argmin(1)
    rows = np.arange(len(y))
    depth = -y[rows, i]
    noise = y[:, free].std(1)
    w = int(0.05 * ns)
    rise = np.minimum(y[rows, np.clip(i - w, 0, ns - 1)], y[rows, np.clip(i + w, 0, ns - 1)]) - y[rows, i]
    return i.astype(float), (depth > 5 * noise) & (rise > 0.5 * depth)


def main():
    out = {}
    for name in ("sbs_ps", "ps_ldpe_106"):
        real, probe = W.load(name)
        ns = probe["samples"]
        us = 1e6 / probe["fm"] / ns
        saved = joblib.load(f"results/{name}.nets")
        drive, free = detect.drive_stats(real["forward"], ns)
        pred = np.load(f"results/{name}_real.npz")
        nsig = json.load(open(f"results/{name}.json"))["threshold_nsig"]

        rng = np.random.default_rng(11)
        sx, st = detect.generate(rng, 3000, probe, drive)
        si, sc = dip(sx, probe, free, ns)

        x = np.concatenate([real["forward"], real["backward"]])
        ref, clear = dip(x, probe, free, ns)
        ours = np.concatenate([pred["forward"], pred["backward"]])
        settings = (2, 3, 5, 8, 12, 20, 40)
        thr = min((detect.threshold(x, free, ns, s) for s in settings),  # its best against the reference
                  key=lambda t: np.median(np.abs(t - ref)[clear]))
        row = dict(
            reference_error_on_simulation_us=float(np.median(np.abs(si - st)[sc]) * us),
            reference_error_on_simulation_p90_us=float(np.percentile(np.abs(si - st)[sc], 90) * us),
            clear_dip_share_of_real_curves=float(clear.mean()),
            n_real=int(clear.sum()),
        )
        for label, est in (("ours", ours), ("threshold", thr)):
            d = np.abs(est - ref)[clear] * us
            row[label] = dict(median_us=float(np.median(d)), p90_us=float(np.percentile(d, 90)))
        out[name] = row
    json.dump(out, open("results/crosscheck.json", "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
