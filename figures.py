"""Draw the figures used in the README and summaries, from data/ and results/."""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import detect
from contact import wavemode as W

NAMES = {"sbs_ps": "SBS-PS", "ps_ldpe_106": "PS-LDPE"}
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})

# 1. what the physics step does to a real curve
fig, ax = plt.subplots(2, 2, figsize=(10, 6))
for row, (name, label) in zip(ax, NAMES.items()):
    real, probe = W.load(name)
    ns = probe["samples"]
    _, free = detect.drive_stats(real["forward"], ns)
    pred = np.load(f"results/{name}_real.npz")
    i = 70
    x = real["forward"][i : i + 1]
    t = np.arange(ns) * 1e6 / probe["fm"] / ns
    raw, _ = W.remove_drive(x, free)
    force, _ = W.remove_drive(W.inverse_force(x, probe), free)
    for a, y, ylab in ((row[0], raw[0], "deflection - free swing (nm)"), (row[1], force[0], "force, ringing removed (nN)")):
        a.plot(t, y, lw=1)
        a.axvline(np.interp(pred["forward"][i], np.arange(ns), t), color="C3", lw=1, label="our contact point")
        a.axvline(np.interp(pred["forward_threshold"][i], np.arange(ns), t), color="0.5", lw=1, ls="--", label="threshold")
        a.set_ylabel(ylab)
        a.set_xlabel("time in tap cycle (us)")
        a.set_title(f"{label}, one real curve")
    row[1].legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig("figures/ringing.png", dpi=150)

# 2. error against known truth
keys = ["turning_point", "threshold", "clean_threshold", "net_raw", "net_physics"]
labels = ["turning point", "threshold", "threshold, ringing removed", "network only", "ringing removed + network"]
fig, ax = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
for a, (name, label) in zip(ax, NAMES.items()):
    j = json.load(open(f"results/{name}.json"))
    y = np.arange(len(keys))
    for off, split, col in ((-0.3, "test", "C0"), (-0.1, "mismatched", "C1"), (0.1, "real_noise", "C2"),
                            (0.3, "unseen_law", "C3")):
        vals = [j[split][k]["median_nm"] for k in keys]
        a.barh(y + off, vals, 0.2, color=col, label={"test": "matched probe", "mismatched": "wrong probe, 2x noise",
                                                  "real_noise": "real instrument noise",
                                                  "unseen_law": "surface type never trained on"}[split])
        for yy, v in zip(y + off, vals):
            a.text(v * 1.08, yy, f"{v:.1f}", va="center", fontsize=9)
    a.set_xscale("log")
    a.set_xlim(1, 400)
    a.set_yticks(y, labels)
    a.set_title(label)
    a.set_xlabel("median height error (nm, log scale)")
ax[1].legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig("figures/errors.png", dpi=150)

# 4. challenge 1.14
fig, ax = plt.subplots(2, 3, figsize=(11, 5.4), sharex=True)
for row, (name, label) in zip(ax, NAMES.items()):
    c = json.load(open(f"results/{name}_compress.json"))
    for method, lab, style in (("fourier", "keep every k-th point, Fourier", "o-"), ("network", "same points, neural network", "x:"),
                               ("antialias", "ideal filter, then fewer points", "s--")):
        rows = [r for r in c["rows"] if r["method"] == method and r["data_reduction"] <= 12.1]
        red = [r["data_reduction"] for r in rows]
        for a, key, title in zip(row, ["rmse_nm", "adhesion_nN_median_err", "contact_sample_median_err"],
                                 ["curve error (nm)", "adhesion error (relative nN)", "contact point shift (samples)"]):
            a.plot(red, [max(r[key], 1e-3) for r in rows], style, label=lab, ms=4)
            a.set_title(f"{label}: {title}", fontsize=9)
            a.set_yscale("log")
for a in ax[1]:
    a.set_xlabel("data reduction (x)")
ax[0, 0].legend(frameon=False, fontsize=7)
fig.tight_layout()
fig.savefig("figures/compression.png", dpi=150)

# 5. ambiguous cases the flags catch: real curves, ringing removed
fig, ax = plt.subplots(1, 3, figsize=(10, 2.5))
for a, (name, rule, label) in zip(ax, (("ps_ldpe_106b", "wide", "wide error interval"),
                                        ("ps_ldpe_106b", "disagree", "disagrees with threshold"),
                                        ("ps_ldpe_104", "wide", "wide error interval"))):
    real, probe = W.load(name)
    ns = probe["samples"]
    _, free = detect.drive_stats(real["forward"], ns)
    pred = np.load(f"results/{name}_real.npz")
    hit = np.flatnonzero(pred[f"forward_flag_{rule}"])
    i = hit[len(hit) // 2]
    y, _ = W.remove_drive(W.inverse_force(real["forward"][i : i + 1], probe), free)
    t = np.arange(ns) * 1e6 / probe["fm"] / ns
    e, h = pred["forward"][i], pred["forward_half"][i]
    a.plot(t, y[0], lw=1)
    a.axvspan(*np.interp([e - h, e + h], np.arange(ns), t), color="C3", alpha=0.2)
    a.axvline(np.interp(e, np.arange(ns), t), color="C3", lw=1)
    a.axvline(np.interp(pred["forward_clean_threshold"][i], np.arange(ns), t), color="0.4", lw=1, ls="--")
    a.set_title(f"{name}: {label}", fontsize=10)
    a.set_xlabel("time (us)")
ax[0].set_ylabel("relative force (nN)")
fig.tight_layout()
fig.savefig("figures/flagged.png", dpi=150)

# 6. challenge 1.14: one curve rebuilt from a sixth of its points
import compress
real, probe = W.load("ps_ldpe_106")
ns = probe["samples"]
x = real["forward"][70:71]
idx = np.arange(0, ns, 6)
rebuilt = compress.fourier(x[:, idx], ns)
t = np.arange(ns) * 1e6 / probe["fm"] / ns
fig, a = plt.subplots(figsize=(8, 3.6))
a.plot(t, x[0], color="0.7", lw=3, label=f"recorded, {ns} points")
a.plot(t[idx], x[0, idx], "k.", ms=5, label=f"kept, {len(idx)} points")
a.plot(t, rebuilt[0], color="C3", lw=1, label="rebuilt from the kept points")
a.set_xlabel("time in tap cycle (us)")
a.set_ylabel("deflection (nm)")
a.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig("figures/rebuild.png", dpi=150)
