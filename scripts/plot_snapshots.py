"""Profiles of ρ, u, T (and q) per species and E(x) at selected times, or a movie over all snapshots.

    python3 scripts/plot_snapshots.py RUN [--times 0 20 30 40] [--fields rho,u,T,E] [--movie out.mp4|out.gif] [--fps 20]

Static output: RUN/snapshots.png (one row per time). Movies need ffmpeg for .mp4; .gif works without it.
"""
import argparse
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import animation  # noqa: E402

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rundata as R  # noqa: E402

FIELDS = {"rho": (0, "ρ"), "u": (1, "u"), "T": (2, "T"), "q": (3, "q"), "E": (None, "E")}

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--times", type=float, nargs="+")
ap.add_argument("--fields", default="rho,u,T,E")
ap.add_argument("--movie")
ap.add_argument("--fps", type=int, default=20)
args = ap.parse_args()

r = R.load_run(args.run)
x, ts, P, E = r["x"], r["snap_t"], r["snap_prim"], r["snap_E"]        # P: (n_snap, n_species, 4, nx)
fields = args.fields.split(",")
ns = P.shape[1]
colors = R.series_colors(ns)


def draw(ax, f, j):
    col, lab = FIELDS[f]
    if col is None:
        return [ax.plot(x, E[j], color=R.INK, lw=1.6)[0]]
    return [ax.plot(x, P[j, s, col], color=colors[s], lw=1.6, label=f"species {s + 1}")[0] for s in range(ns)]


if args.movie:
    fig = plt.figure(figsize=(13, 7.5))
    gs = fig.add_gridspec(2, len(fields))
    axf = [fig.add_subplot(gs[0, i]) for i in range(len(fields))]
    axt = fig.add_subplot(gs[1, :])
    lines = [draw(ax, f, 0) for ax, f in zip(axf, fields)]
    for ax, f in zip(axf, fields):
        ax.set(xlabel="x", title=FIELDS[f][1])
        R.style(ax)
    if ns > 1:
        axf[0].legend(frameon=False, fontsize=8)
    axt.semilogy(r["t"], r["amp"], color=R.SERIES[0], lw=1.6)
    marker = axt.axvline(ts[0], color=R.INK2, lw=1)
    axt.set(xlabel="t", ylabel="|E_k|")
    R.style(axt)
    title = fig.suptitle("")

    def update(j):
        for ax, f, ls in zip(axf, fields, lines):
            col = FIELDS[f][0]
            for s, ln in enumerate(ls):
                ln.set_ydata(E[j] if col is None else P[j, s, col])
            ax.relim()
            ax.autoscale_view()
        marker.set_xdata([ts[j], ts[j]])
        title.set_text(f"{r['name']}   t = {ts[j]:.2f}")
        return [ln for ls in lines for ln in ls] + [marker, title]

    fig.tight_layout()
    anim = animation.FuncAnimation(fig, update, frames=len(ts), blit=False)
    if args.movie.endswith(".gif") or not animation.writers.is_available("ffmpeg"):
        out = os.path.splitext(args.movie)[0] + ".gif"
        writer = animation.PillowWriter(fps=args.fps)
    else:
        out, writer = args.movie, animation.FFMpegWriter(fps=args.fps)
    anim.save(out, writer=writer, dpi=100)
    print(out)
    sys.exit()

times = args.times or list(np.linspace(ts[0], ts[-1], 4))
idx = [int(np.argmin(np.abs(ts - tt))) for tt in times]
fig, axs = plt.subplots(len(idx), len(fields), figsize=(3.6 * len(fields), 2.5 * len(idx)), squeeze=False, sharex=True)
for row, j in enumerate(idx):
    for col, f in enumerate(fields):
        ax = axs[row, col]
        draw(ax, f, j)
        R.style(ax)
        if row == 0:
            ax.set_title(FIELDS[f][1], loc="left")
        if row == len(idx) - 1:
            ax.set_xlabel("x")
    axs[row, 0].set_ylabel(f"t = {ts[j]:.2f}")
if ns > 1:
    axs[0, 0].legend(frameon=False, fontsize=8)
fig.suptitle(r["name"], x=0.01, ha="left")
fig.tight_layout()
out = os.path.join(args.run, "snapshots.png")
fig.savefig(out, dpi=150)
print(out)
