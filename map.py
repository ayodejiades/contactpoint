"""Contact point over the whole SBS-PS image, ours against the threshold.

Needs the full raw file at data/sbs_ps_full.nhf (90 MB) and results/sbs_ps.nets.
No ground truth here. We report two things an image of a real surface should do:
forward and backward scans agree, and neighbouring pixels agree.
"""
import json

import h5py
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import detect
from contact import wavemode as W


def read(path, sub):
    with h5py.File(path, "r") as f:
        scan = f["group_0000"][sub]
        nx, ny = (int(v) for v in scan.attrs["rect_axis_size"])
        d = next(d for d in scan.values() if d.attrs.get("signal_name", "") == "Fast In Deflection (16bit)")
        raw = d[:].reshape(ny * nx, -1)
    return raw, (ny, nx)


def main():
    _, probe = W.load("sbs_ps")
    ns = probe["samples"]
    saved = joblib.load("results/sbs_ps.nets")
    with open("data/sbs_ps.json") as fh:
        sens = float(json.load(fh)["spm_probe_calibration_deflection_sensitivity"])
    maps = {}
    for sub, direction in (("subgroup_0000", "forward"), ("subgroup_0001", "backward")):
        raw, shape = read("data/sbs_ps_full.nhf", sub)
        x = raw.astype(float) * 5 / 32767 * sens * 1e9
        _, free = detect.drive_stats(x[:4096], ns)
        r, _ = W.remove_drive(x, free)
        force, _ = W.remove_drive(W.inverse_force(x, probe), free)
        ours, _ = detect.predict(saved["nets"], detect.net_input(x, probe, free, ns, True), ns)
        maps[direction] = dict(
            ours=ours.reshape(shape),
            threshold=detect.threshold(x, free, ns).reshape(shape),
            peak=force[:, ns // 4 : int(0.8 * ns)].max(1).reshape(shape),
            adhesion=-force[:, ns // 2 : int(0.85 * ns)].min(1).reshape(shape),
        )
    us = 1e6 / probe["fm"] / ns
    out = {"pixels": int(maps["forward"]["ours"].size)}
    for k in ("threshold", "ours"):
        a, b = maps["forward"][k], maps["backward"][k]
        step = np.abs(np.diff(a, axis=1))
        out[k] = dict(fwd_bwd_r=float(np.corrcoef(a.ravel(), b.ravel())[0, 1]),
                      fwd_bwd_median_us=float(np.median(np.abs(a - b)) * us),
                      neighbour_r=float(np.corrcoef(a[:, :-1].ravel(), a[:, 1:].ravel())[0, 1]),
                      neighbour_median_us=float(np.median(step) * us))
    json.dump(out, open("results/sbs_ps_map.json", "w"), indent=2)
    np.savez_compressed("results/sbs_ps_maps.npz",
                        **{f"{d}_{k}": v.astype(np.float32) for d, m in maps.items() for k, v in m.items()})
    f = maps["forward"]
    panels = [(f["threshold"] * us, "contact time, threshold (us)"), (f["ours"] * us, "contact time, ours (us)"),
              (f["peak"], "peak force (nN)"), (f["adhesion"], "adhesion (nN)")]
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.6))
    for a, (img, title) in zip(ax, panels):
        lo, hi = np.percentile(img, [2, 98])
        fig.colorbar(a.imshow(img, origin="lower", vmin=lo, vmax=hi, cmap="viridis"), ax=a, shrink=0.75)
        a.set_title(title, fontsize=10)
        a.set_xticks([])
        a.set_yticks([])
    fig.tight_layout()
    fig.savefig("figures/map.png", dpi=150)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
