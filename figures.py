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
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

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
keys = ["turning_point", "threshold", "force_minimum", "net_raw", "net_physics"]
labels = ["turning point", "threshold (tuned)", "physics only", "network only", "physics + network"]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.5), sharey=True)
for a, (name, label) in zip(ax, NAMES.items()):
    j = json.load(open(f"results/{name}.json"))
    y = np.arange(len(keys))
    for off, split, col in ((-0.27, "test", "C0"), (0, "mismatched", "C1"), (0.27, "real_noise", "C2")):
        vals = [j[split][k]["median_nm"] for k in keys]
        a.barh(y + off, vals, 0.26, color=col, label={"test": "matched probe", "mismatched": "wrong probe, 2x noise",
                                                  "real_noise": "real instrument noise"}[split])
        for yy, v in zip(y + off, vals):
            a.text(v * 1.08, yy, f"{v:.1f}", va="center", fontsize=7)
    a.set_xscale("log")
    a.set_xlim(1, 400)
    a.set_yticks(y, labels)
    a.set_title(label)
    a.set_xlabel("median height error (nm, log scale)")
ax[1].legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig("figures/errors.png", dpi=150)

# 3. real data: forward against backward scan
fig, ax = plt.subplots(2, 2, figsize=(8, 7.5))
for row, (name, label) in zip(ax, NAMES.items()):
    pred = np.load(f"results/{name}_real.npz")
    real, probe = W.load(name)
    ns = probe["samples"]
    _, free = detect.drive_stats(real["forward"], ns)
    tries = [[detect.threshold(real[d], free, ns, s) for d in ("forward", "backward")]
             for s in (2, 3, 5, 8, 12, 20, 40)]
    best = max(tries, key=lambda p: np.nan_to_num(np.corrcoef(*p)[0, 1], nan=-1))
    for a, (f, b), title in ((row[0], best, "threshold, best setting"),
                             (row[1], (pred["forward"], pred["backward"]), "ours")):
        a.plot(f, b, ".", ms=1, alpha=0.4)
        lo, hi = np.percentile(np.r_[f, b], [0.5, 99.5])
        a.plot([lo, hi], [lo, hi], "k", lw=0.5)
        a.set_xlim(lo, hi)
        a.set_ylim(lo, hi)
        a.set_title(f"{label}, {title}: r = {np.corrcoef(f, b)[0, 1]:.2f}")
        a.set_xlabel("forward scan (sample)")
        a.set_ylabel("backward scan (sample)")
fig.tight_layout()
fig.savefig("figures/consistency.png", dpi=150)

# 5. faster tapping (simulation)
sp = json.load(open("results/speed.json"))
fig, a = plt.subplots(figsize=(6, 3.4))
pct = [float(r) * 100 for r in sp]
for key, lab in (("threshold", "threshold, best setting"), ("net_raw", "network only"), ("net_physics", "physics + network")):
    a.plot(pct, [sp[r][key]["median_nm"] for r in sp], "o-", label=lab)
a.axvline(10, color="0.6", ls="--", lw=1)
a.text(10.5, 0.93, "Nanosurf's stated limit", transform=a.get_xaxis_transform(), fontsize=8, va="top")
a.set_yscale("log")
a.set_xlabel("tap rate (% of probe resonance)")
a.set_ylabel("median height error (nm)")
a.set_title("SBS-PS probe, simulation")
a.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig("figures/speed.png", dpi=150)

# 4. challenge 1.14
fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
for name, label in NAMES.items():
    c = json.load(open(f"results/{name}_compress.json"))
    rows = [r for r in c["rows"] if r["method"] == "fourier"]
    red = [r["data_reduction"] for r in rows]
    for a, key, title in zip(ax, ["peak_force_nN_median_err", "adhesion_nN_median_err", "contact_sample_median_err"],
                             ["peak force error (nN)", "adhesion error (nN)", "contact point shift (samples)"]):
        a.plot(red, [r[key] for r in rows], "o-", label=label)
        a.set_title(title)
        a.set_xlabel("data reduction (x)")
        a.set_xscale("log")
        a.set_yscale("log")
        a.set_xticks([2, 4, 6, 10, 20, 30], [2, 4, 6, 10, 20, 30])
        a.minorticks_off()
ax[0].legend(frameon=False)
fig.tight_layout()
fig.savefig("figures/compression.png", dpi=150)
print("ok")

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
