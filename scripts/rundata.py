"""Reading run folders written by simulate (src/run.jl), and the matching references."""
import os
import numpy as np

import fitting as F

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]


def series_colors(n):
    if n <= len(SERIES):
        return SERIES[:n]
    import matplotlib.pyplot as plt
    return [plt.cm.Blues(0.35 + 0.6 * i / (n - 1)) for i in range(n)]


def load_run(path):
    run = {"name": os.path.basename(os.path.normpath(path))}
    for f in os.listdir(path):
        if f.endswith(".npy"):
            run[f[:-4]] = np.load(os.path.join(path, f))
    info = {}
    if os.path.exists(os.path.join(path, "info.txt")):
        for line in open(os.path.join(path, "info.txt")):
            k, _, v = line.partition("=")
            v = v.strip()
            try:
                v = float(v)
            except ValueError:
                pass
            info[k.strip()] = v
    run["info"] = info
    run["nan_time"] = float(run.get("nan_time", [np.nan])[0])
    return run


def reference(info):
    """(fit kind, exact kinetic γ, NuFI (t, |E_k|) or None, damping-fit t_min) for a run's case."""
    case, p = info.get("case"), info.get("param")
    if case == "electron":
        kind, exact, tmin = "damping", F.exact_electron(p).imag, F.FIT_TMIN_ELECTRON
    elif case == "ion":
        kind, exact, tmin = "damping", F.exact_ion(p).imag, F.FIT_TMIN_ION
    elif case == "twostream":
        kind, exact, tmin = "growth", F.exact_twostream().imag, None
    else:
        return None, np.nan, None, None
    f = os.path.join(ROOT, "data", "nufi", case, f"statistics__{p:.6f}.csv")
    nufi = None
    if os.path.exists(f):
        d = F.load_nufi(f)
        nufi = (d[:, 0], d[:, 7])
    return kind, exact, nufi, tmin


def fit_rate(kind, t, a, tmin):
    if kind == "growth":
        return F.growth_fit(t, a)["gamma"]
    if kind == "damping":
        return F.envelope_gamma(t, a, tmin)[0]
    return np.nan


def style(ax):
    ax.grid(color=GRID, lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
