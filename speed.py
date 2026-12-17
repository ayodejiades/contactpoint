"""Simulation only: does ringing removal still work when the tap rate goes up?

Gunstheimer et al. (arXiv 2506.16226) give about 10% of the cantilever resonance as
the practical limit for WaveMode, because of ringing. Here the SBS-PS probe is tapped
at several fractions of its resonance, a detector is trained at each, and tested on
new simulated curves. Sample count and noise per sample are held fixed, which assumes
a faster digitiser.

Usage: python speed.py   (needs data/sbs_ps.npz)
"""
import json

import numpy as np

import detect
from contact import wavemode as W


def main():
    real, probe = W.load("sbs_ps")
    ns = probe["samples"]
    drive, free = detect.drive_stats(real["forward"], ns)
    out = {}
    for ratio in (0.04, 0.1, 0.2, 0.3):
        pr = dict(probe, fm=ratio * probe["f0"])
        rng = np.random.default_rng(1)
        x_tr, t_tr = detect.generate(rng, 30000, pr, drive)
        x, t = detect.generate(rng, 3000, pr, drive)
        best = min((2, 3, 5, 8, 12, 20, 40),  # the threshold's best setting on this test
                   key=lambda s: np.median(np.abs(detect.threshold(x, free, ns, s) - t)))
        est = {"threshold": detect.threshold(x, free, ns, best)}
        for name, physics in (("net_raw", False), ("net_physics", True)):
            nets = detect.fit_ensemble(detect.net_input(x_tr, pr, free, ns, physics), t_tr, ns)
            est[name] = detect.predict(nets, detect.net_input(x, pr, free, ns, physics), ns)[0]
        # error as a percentage of the tap cycle and as tip height
        smooth = W.inverse_force(x, dict(pr, f0=1e12, q=1e12, k=1.0))
        out[str(ratio)] = {
            k: dict(median_pct_cycle=float(np.median(np.abs(v - t)) / ns * 100),
                    median_nm=float(np.median(detect.height_error(smooth, v, t))))
            for k, v in est.items()}
        print(ratio, out[str(ratio)], flush=True)
    json.dump(out, open("results/speed.json", "w"), indent=2)


if __name__ == "__main__":
    main()
