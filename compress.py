"""Challenge 1.14: how few points per force curve give the same answers?

Usage: python compress.py <sbs_ps|ps_ldpe_106>   (run detect.py first)

Keeps every k-th sample of real curves, rebuilds the full curve, and compares
what a user would measure from it with what the full curve gives. Curves are
split by scan line: the basis is learned on even lines, tested on odd lines.
"""
import json
import sys

import joblib
import numpy as np

import detect
from contact import wavemode as W


def fourier(sub, ns):
    """Periodic band-limited interpolation. No training data needed."""
    m = sub.shape[1]
    spec = np.fft.rfft(sub, axis=1)
    if m % 2 == 0:
        spec[:, -1] *= 0.5
    return np.fft.irfft(spec, n=ns, axis=1) * ns / m


def pca_fill(sub, idx, mean, basis, ridge=1e-3):
    """Least-squares fit of learned curve shapes to the kept samples."""
    b = basis[:, idx]
    coef = np.linalg.solve(b @ b.T + ridge * np.eye(len(b)), b @ (sub - mean[idx]).T)
    return mean + coef.T @ basis


def measure(x, probe, free, ns, saved):
    y, _ = W.remove_drive(W.inverse_force(x, probe), free)
    contact, _ = detect.predict(saved["nets"], detect.net_input(x, probe, free, ns, True), ns)
    mid = slice(int(0.25 * ns), int(0.8 * ns))
    return dict(peak_force_nN=y[:, mid].max(1), adhesion_nN=-y[:, ns // 2:int(0.85 * ns)].min(1),
                contact_sample=contact)


def main(name):
    real, probe = W.load(name)
    ns = probe["samples"]
    saved = joblib.load(f"results/{name}.nets")
    _, free = detect.drive_stats(real["forward"], ns)
    x = np.concatenate([real["forward"], real["backward"]])
    line = np.tile(np.repeat(np.arange(8), len(real["forward"]) // 8), 2)
    train, test = x[line % 2 == 0], x[line % 2 == 1]
    mean = train.mean(0)
    basis = np.linalg.svd(train - mean, full_matrices=False)[2]
    full = measure(test, probe, free, ns, saved)
    spread = {k: float(np.std(v)) for k, v in full.items()}

    rows = []
    for step in (2, 4, 6, 10, 12, 17, 20, 30):
        idx = np.arange(0, ns, step)
        sub = test[:, idx]
        rec = {"pca": pca_fill(sub, idx, mean, basis[: min(40, len(idx) - 2)])}
        if ns % step == 0:
            rec["fourier"] = fourier(sub, ns)
        for method, xr in rec.items():
            got = measure(xr, probe, free, ns, saved)
            row = dict(method=method, points=len(idx), data_reduction=ns / len(idx),
                       rmse_nm=float(np.sqrt(np.mean((xr - test) ** 2))))
            for k in full:
                err = np.abs(got[k] - full[k])
                row[k + "_median_err"] = float(np.median(err))
                row[k + "_err_over_spread"] = float(np.median(err) / spread[k])
            rows.append(row)
    out = dict(samples=ns, test_curves=len(test), spread=spread, rows=rows)
    json.dump(out, open(f"results/{name}_compress.json", "w"), indent=2)
    print(name, ns, "samples;", len(test), "held-out curves; spread",
          {k: round(v, 2) for k, v in spread.items()})
    for r in rows:
        print("  %-7s %4d pts (%4.1fx)  rmse %.3f nm | peak %.3f nN  adhesion %.3f nN  contact %.2f samples"
              % (r["method"], r["points"], r["data_reduction"], r["rmse_nm"], r["peak_force_nN_median_err"],
                 r["adhesion_nN_median_err"], r["contact_sample_median_err"]))


if __name__ == "__main__":
    main(sys.argv[1])
