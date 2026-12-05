"""|E_k|(t), field energy and energy conservation for one or more runs, with fitted rates, NuFI and the exact kinetic rate.

    python3 scripts/plot_trace.py runs/twostream7_weno_128 [more run folders] [-o out.png]

References (NuFI, exact root) are taken from the first run's case; default output: <first run>/trace.png.
"""
import argparse
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rundata as R  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="+")
ap.add_argument("-o", "--out")
args = ap.parse_args()

runs = [R.load_run(p) for p in args.runs]
kind, exact, nufi, tmin = R.reference(runs[0]["info"])
has_energy = any("energy" in r for r in runs)
fig, axs = plt.subplots(1, 3 if has_energy else 2, figsize=(16 if has_energy else 11.5, 4.8))

if nufi is not None:
    g = R.fit_rate(kind, *nufi, tmin)
    axs[0].semilogy(*nufi, color=R.INK, lw=2.4, label=f"NuFI  γ = {g:.4f}")
    axs[1].semilogy(nufi[0], (nufi[1] / nufi[1][0]) ** 2, color=R.INK, lw=2.4, label="NuFI (|E_k|² ratio)")
for r, c in zip(runs, R.series_colors(len(runs))):
    t, a = r["t"], r["amp"]
    g = R.fit_rate(kind, t, a, tmin)
    lab = f"{r['name']}  γ = {g:.4f}" if np.isfinite(g) else r["name"]
    axs[0].semilogy(t, a, color=c, lw=1.8, label=lab)
    axs[1].semilogy(t, r["E_energy"] / r["E_energy"][0], color=c, lw=1.8, label=r["name"])
    if np.isfinite(r["nan_time"]):
        axs[0].plot(t[-1], a[-1], "X", ms=10, color=c, mec=R.INK)
    if has_energy and "energy" in r:
        H = r["energy"]
        axs[2].semilogy(t[1:], np.maximum(np.abs(H[1:] / H[0] - 1), 1e-17), color=c, lw=1.8, label=r["name"])

ttl = f"(a) |E_k|   {runs[0]['info'].get('case', '')}"
ttl += f", exact kinetic γ = {exact:.4f}" if np.isfinite(exact) else ""
titles = [ttl, "(b) field energy / initial", "(c) total energy drift |H/H₀ − 1|"]
for ax, title in zip(axs, titles):
    ax.set_title(title, loc="left", fontsize=10.5)
    ax.set_xlabel("t")
    R.style(ax)
    ax.legend(frameon=False, fontsize=8.5)
axs[0].set_ylabel("|E_k|")
fig.tight_layout()
out = args.out or os.path.join(args.runs[0], "trace.png")
fig.savefig(out, dpi=150)
print(out)
