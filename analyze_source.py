"""
Figures for source-driven patches (run_source.py output, source frame).

fig_source_snap.png : density at the final time for each run (source frame;
                      the source moves east at V, the plasma flows west through it)
fig_source_edge.png : local RMS edge displacement (sliding 10 km window, about
                      the nominal edge) vs x along the patch, plasma vs source,
                      north and south edge, time-averaged over the last 40 % of
                      the run (steady driven state). Plasma enters the patch at
                      its east (leading) edge, so growth appears as an increase
                      toward the west (trailing) side.

usage: python analyze_source.py out_prefix run1.pkl [run2.pkl ...]
"""
import sys, pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

import run_gdi

DENSITY_CMAP = LinearSegmentedColormap.from_list(
    "seq_blue", ["#ffffff", "#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b"])
COLOR_N, COLOR_S, INK2 = "#2a78d6", "#eb6834", "#5f5e5a"


WIN = 10e3


def edge_disp(r, n, side):
    """edge position minus nominal edge, columns |x| < half_x - 20 km"""
    g = r["grid"]
    e = run_gdi.edge_location(g, n, r["n0"], r["dn"], side, r["patch_half_x"], x_margin=20e3)
    return e - (1 if side == "north" else -1) * r["patch_half_y"]


def local_rms(x, d):
    """sliding-window RMS about the sliding-window mean"""
    out = np.full_like(d, np.nan)
    for i, xi in enumerate(x):
        w = (np.abs(x - xi) <= WIN / 2) & np.isfinite(d)
        if w.sum() > 3:
            out[i] = np.std(d[w])
    return out


def main(prefix, files):
    runs = [pickle.load(open(f, "rb")) for f in files]
    fig, axes = plt.subplots(len(runs), 1, figsize=(7.2, 2.6 * len(runs) + 0.4),
                             layout="constrained", squeeze=False)
    for ax, r in zip(axes[:, 0], runs):
        g = r["grid"]; t, n, _ = r["snapshots"][-1]
        im = ax.pcolormesh(g.x / 1e3, g.y / 1e3, (n - r["n0"]).T / r["dn"], shading="auto",
                           cmap=DENSITY_CMAP, vmin=0, vmax=1, rasterized=True)
        hx, hy = r["patch_half_x"] / 1e3, r["patch_half_y"] / 1e3
        ax.plot([-hx, hx, hx, -hx, -hx], [-hy, -hy, hy, hy, -hy], "--", color=INK2, lw=0.6)
        ax.set_xlim(-hx - 60, hx + 30); ax.set_ylim(-hy - 30, hy + 30); ax.set_aspect("equal")
        ax.set_ylabel("y (km, north)")
        ax.set_title(rf"$\alpha$ = {r['alpha_rec']:.1e} m$^3$/s, t = {t:.0f} s "
                     f"(source frame; source moves east at {r['source_velocity'][0]:.0f} m/s)",
                     fontsize=9)
    axes[-1, 0].set_xlabel("x (km, east)")
    fig.colorbar(im, ax=axes, shrink=0.7, label=r"$(n-n_0)/\Delta n$")
    fig.savefig(prefix + "_snap.png", dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(runs), figsize=(4.2 * len(runs), 3.4), squeeze=False,
                             sharey=True, layout="constrained")
    for ax, r in zip(axes[0], runs):
        g = r["grid"]
        ts = np.array([s[0] for s in r["snapshots"]])
        late = [s for s in r["snapshots"] if s[0] >= 0.6 * ts[-1]]
        nsrc = np.sqrt(r["source_q"] / r["alpha_rec"])
        for side, c in (("north", COLOR_N), ("south", COLOR_S)):
            rms = np.sqrt(np.nanmean([local_rms(g.x, edge_disp(r, s[1], side)) ** 2
                                      for s in late], axis=0))
            ax.semilogy(g.x / 1e3, rms, color=c, lw=2, label=f"plasma, {side}")
            ax.semilogy(g.x / 1e3, local_rms(g.x, edge_disp(r, nsrc, side)), color=c, lw=1,
                        ls="--", label=f"source, {side}")
        ax.set_title(rf"$\alpha$ = {r['alpha_rec']:.1e} m$^3$/s", fontsize=10)
        ax.set_xlabel("x (km, east)  ← plasma flows west")
        ax.set_xlim(-r["patch_half_x"] / 1e3, r["patch_half_x"] / 1e3)
        ax.grid(alpha=0.25, lw=0.6)
        for sd in ("top", "right"):
            ax.spines[sd].set_visible(False)
    axes[0, 0].set_ylabel("local RMS edge displacement (m)")
    axes[0, 0].legend(fontsize=8)
    fig.savefig(prefix + "_edge.png", dpi=140)
    plt.close(fig)

    # zoom on the north edge, last snapshot
    fig, axes = plt.subplots(len(runs), 1, figsize=(7.2, 1.45 * len(runs) + 0.6),
                             layout="constrained", squeeze=False, sharex=True)
    for ax, r in zip(axes[:, 0], runs):
        g = r["grid"]; t, n, _ = r["snapshots"][-1]
        im = ax.pcolormesh(g.x / 1e3, g.y / 1e3, (n - r["n0"]).T / r["dn"], shading="auto",
                           cmap=DENSITY_CMAP, vmin=0, vmax=0.5, rasterized=True)
        hy = r["patch_half_y"] / 1e3
        ax.axhline(hy, color=INK2, ls="--", lw=0.6)
        ax.set_xlim(-r["patch_half_x"] / 1e3 - 20, r["patch_half_x"] / 1e3 + 10)
        ax.set_ylim(hy - 10, hy + 35); ax.set_aspect("equal")
        ax.set_ylabel("y (km)")
        ax.set_title(rf"north edge, $\alpha$ = {r['alpha_rec']:.1e} m$^3$/s, t = {t:.0f} s, "
                     f"dx = {g.dx/1e3:.3f} km", fontsize=9)
    axes[-1, 0].set_xlabel("x (km, east)")
    fig.colorbar(im, ax=axes, shrink=0.8, label=r"$(n-n_0)/\Delta n$ (saturated at 0.5)")
    fig.savefig(prefix + "_zoom.png", dpi=140)
    plt.close(fig)
    print("wrote", prefix + "_snap.png", prefix + "_edge.png", prefix + "_zoom.png")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
