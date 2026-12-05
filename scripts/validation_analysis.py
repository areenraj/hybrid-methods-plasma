"""Tables and figure for the validation runs of examples/validation_sweeps.jl against NuFI and the exact kinetic roots.

    python3 scripts/validation_analysis.py [runs/validation]

Writes <runs>/summary.md and <runs>/damping_sweeps.png. NuFI reference data: data/nufi/.
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.dont_write_bytecode = True
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import fitting as C  # noqa: E402

RUNS = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "runs", "validation")
NUFI = os.path.join(ROOT, "data", "nufi")
NS = (5, 6, 7)
COL = {5: "#1baf7a", 6: "#eda100", 7: "#e87ba4"}


def load(case, N, p):
    d = os.path.join(RUNS, case, f"{N}__{p:.6f}")
    return np.load(os.path.join(d, "t.npy")), np.load(os.path.join(d, "amp.npy")), np.load(os.path.join(d, "meta.npy"))


def sweep(case, params, exact):
    tmin = C.FIT_TMIN_ELECTRON if case == "electron" else C.FIT_TMIN_ION
    rows = []
    for p in params:
        n = C.load_nufi(os.path.join(NUFI, case, f"statistics__{p:.6f}.csv"))
        r = dict(p=p, exact=exact(p), nufi=C.envelope_gamma(n[:, 0], n[:, 7], tmin)[0])
        for N in NS:
            t, a, meta = load(case, N, p)
            r[f"jl{N}"] = C.envelope_gamma(t, a, tmin)[0]
            r[f"lim{N}"] = meta[3] + meta[4]
        rows.append(r)
    return rows


def mean_err(rows, key, ref, pmin=-np.inf):
    return 100 * np.mean([abs(r[key] - r[ref]) / abs(r[ref]) for r in rows if r["p"] >= pmin])


E = sweep("electron", [float(v) for v in np.linspace(0.23, 0.65, 20).round(6)], lambda k: C.exact_electron(k).imag)
I = sweep("ion", [float(v) for v in np.linspace(0.1, 1.25, 16).round(6)], lambda tau: C.exact_ion(tau).imag)

out = ["# Validation: LandauFluid.jl (WENO5-Z, SSPRK(10,4), MOOD) vs NuFI and the exact kinetic roots", "",
       "γ from `fitting.envelope_gamma` (damping) and `fitting.growth_fit` (growth). "
       "Electron: nx = 128, t = 60. Ion: nx = 256, t = 450.", ""]
for name, rows, pname, pmin in (("electron damping rate γ", E, "k", 0.3), ("ion damping rate γ", I, "τ", -np.inf)):
    out += [f"## {name}", "", f"| {pname} | exact | NuFI | 5M | 6M | 7M |", "|---|---|---|---|---|---|"]
    for r in rows:
        out.append(f"| {r['p']:.4g} | {r['exact']:.5f} | {r['nufi']:.5f} | " +
                   " | ".join(f"{r[f'jl{N}']:.5f}" for N in NS) + " |")
    lim = f" over {pname} ≥ {pmin}" if np.isfinite(pmin) else ""
    out += ["", f"Mean |γ − γ_NuFI|/|γ_NuFI|{lim}: " +
            ", ".join(f"{N}M {mean_err(rows, f'jl{N}', 'nufi', pmin):.1f}%" for N in NS) +
            f"; NuFI vs exact {mean_err(rows, 'nufi', 'exact', pmin):.2f}%",
            f"Mean |γ − γ_exact|/|γ_exact|{lim}: " +
            ", ".join(f"{N}M {mean_err(rows, f'jl{N}', 'exact', pmin):.1f}%" for N in NS) +
            f". Limiter activations: {int(sum(r[f'lim{N}'] for r in rows for N in NS))}", ""]

n = C.load_nufi(os.path.join(NUFI, "twostream", "statistics__0.000000.csv"))
fn = C.growth_fit(n[:, 0], n[:, 7])
out += ["## two-stream (±1 beams, T = 0.16, α = 1e-3, k = 0.5; exact kinetic γ = 0.2385)", "",
        "| model | γ | peak \\|E_k\\| | t_peak | ⟨\\|E_k\\|⟩ t∈[35,40] | NaN at | limiter cells | wall [s] |",
        "|---|---|---|---|---|---|---|---|",
        f"| NuFI | {fn['gamma']:.4f} | {fn['a_sat']:.3f} | {fn['t_sat']:.1f} | "
        f"{np.mean(n[(n[:, 0] >= 35) & (n[:, 0] <= 40), 7]):.3f} | – | – | – |"]
for N in NS:
    t, a, meta = load("twostream", N, 0.0)
    f = C.growth_fit(t, a)
    out.append(f"| {N}M | {f['gamma']:.4f} | {f['a_sat']:.3f} | {f['t_sat']:.1f} | "
               f"{np.mean(a[(t >= 35) & (t <= 40)]):.3f} | {'–' if np.isnan(meta[0]) else f'{meta[0]:.1f}'} | "
               f"{int(meta[3] + meta[4])} | {meta[1]:.2f} |")

out += ["", "## multi-beam (linear growth vs theory)", "",
        "| case | kinetic γ | 7M linear theory γ | 7M fitted γ | fit window | peak \\|E_k\\| | NaN at | limiter cells |",
        "|---|---|---|---|---|---|---|---|"]
for case, k, kin, lin in (("bump_on_tail", 0.3, 0.1981, 0.1981), ("eight_beam", 0.5, 0.2556, 0.2556)):
    t, a, meta = load(case, 7, k)
    f = C.growth_fit(t, a)
    out.append(f"| {case} (k = {k}) | {kin:.4f} | {lin:.4f} | {f['gamma']:.4f} | [{f['t0']:.1f}, {f['t1']:.1f}] | "
               f"{f['a_sat']:.3f} | {'–' if np.isnan(meta[0]) else f'{meta[0]:.1f}'} | {int(meta[3] + meta[4])} |")

open(os.path.join(RUNS, "summary.md"), "w").write("\n".join(out) + "\n")
print("\n".join(out))

fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
for ax, rows, xl in ((axs[0], E, "k λ_D"), (axs[1], I, "τ = T_i/T_e")):
    p = [r["p"] for r in rows]
    ax.plot(p, [-r["exact"] for r in rows], color="#8a8984", lw=1.4, label="exact kinetic")
    ax.plot(p, [-r["nufi"] for r in rows], "o", color="#0b0b0b", ms=5, label="NuFI")
    for N in NS:
        ax.plot(p, [-r[f"jl{N}"] for r in rows], "-", color=COL[N], lw=1.6, label=f"{N}-moment")
    ax.set(xlabel=xl, ylabel="damping rate −γ")
    ax.grid(color="#e4e3df", lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9)
axs[0].set_yscale("log")
axs[0].set_title("electron Landau damping", loc="left")
axs[1].set_title("ion-acoustic damping (Boltzmann electrons)", loc="left")
fig.tight_layout()
fig.savefig(os.path.join(RUNS, "damping_sweeps.png"), dpi=150)
print(os.path.join(RUNS, "damping_sweeps.png"))
