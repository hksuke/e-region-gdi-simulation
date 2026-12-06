"""
Figures for source-driven patches (run_source.py output, source frame).

fig_source_snap.png : density at the final time for each run (source frame;
                      the source moves east at V, the plasma flows west through it)
<prefix>_<run>.mp4/.gif : animation of the density (whole patch + north-edge zoom)
fig_source_edge.png : local RMS edge displacement (sliding 10 km window, about
                      the nominal edge) vs x along the patch, plasma vs source,
                      north and south edge, time-averaged over the last 40 % of
                      the run (steady driven state). Plasma enters the patch at
                      its east (leading) edge, so growth appears as an increase
                      toward the west (trailing) side.

usage: python analyze_source.py out_prefix run1.pkl [run2.pkl ...]
"""
import os, sys, pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Arial (Helvetica fallback) for all text, including math
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
})

import run_gdi

DENSITY_CMAP = "gray"   # low density black, high density white
COLOR_N, COLOR_S, INK2 = "#2a78d6", "#eb6834", "#5f5e5a"
GUIDE = "#eb6834"   # guide lines on the black/white density maps


WIN = 10e3


def edge_disp(r, n, side):
    """edge position minus nominal edge, columns |x| < half_x - 5 km"""
    g = r["grid"]
    e = run_gdi.edge_location(g, n, r["n0"], r["dn"], side, r["patch_half_x"], x_margin=5e3)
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
    hx, hy = runs[0]["patch_half_x"] / 1e3, runs[0]["patch_half_y"] / 1e3
    sx, sy = (-hx - 60, hx + 30), (-hy - 30, hy + 30)          # snapshot window (km)
    zx, zy = (-hx - 20, hx + 10), (hy - 10, hy + 35)           # north-edge zoom (km)
    fig, axes = plt.subplots(len(runs), 1, squeeze=False, layout="constrained",
                             figsize=(7.2, len(runs) * (5.6 * (sy[1] - sy[0]) / (sx[1] - sx[0]) + 0.5) + 0.3))
    for ax, r in zip(axes[:, 0], runs):
        g = r["grid"]; t, n, _ = r["snapshots"][-1]
        im = ax.pcolormesh(g.x / 1e3, g.y / 1e3, (n - r["n0"]).T / r["dn"], shading="auto",
                           cmap=DENSITY_CMAP, vmin=0, vmax=1, rasterized=True)
        hx, hy = r["patch_half_x"] / 1e3, r["patch_half_y"] / 1e3
        ax.plot([-hx, hx, hx, -hx, -hx], [-hy, -hy, hy, hy, -hy], "--", color=GUIDE, lw=0.6)
        ax.set_xlim(*sx); ax.set_ylim(*sy); ax.set_aspect("equal")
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
    fig, axes = plt.subplots(len(runs), 1, layout="constrained", squeeze=False, sharex=True,
                             figsize=(7.2, len(runs) * (5.6 * (zy[1] - zy[0]) / (zx[1] - zx[0]) + 0.4) + 0.4))
    for ax, r in zip(axes[:, 0], runs):
        g = r["grid"]; t, n, _ = r["snapshots"][-1]
        im = ax.pcolormesh(g.x / 1e3, g.y / 1e3, (n - r["n0"]).T / r["dn"], shading="auto",
                           cmap=DENSITY_CMAP, vmin=0, vmax=0.5, rasterized=True)
        hy = r["patch_half_y"] / 1e3
        ax.axhline(hy, color=GUIDE, ls="--", lw=0.6)
        ax.set_xlim(*zx); ax.set_ylim(*zy); ax.set_aspect("equal")
        ax.set_ylabel("y (km)")
        ax.set_title(rf"north edge, $\alpha$ = {r['alpha_rec']:.1e} m$^3$/s, t = {t:.0f} s, "
                     f"dx = {g.dx/1e3:.3f} km", fontsize=9)
    axes[-1, 0].set_xlabel("x (km, east)")
    fig.colorbar(im, ax=axes, shrink=0.8, label=r"$(n-n_0)/\Delta n$ (saturated at 0.5)")
    fig.savefig(prefix + "_zoom.png", dpi=140)
    plt.close(fig)
    print("wrote", prefix + "_snap.png", prefix + "_edge.png", prefix + "_zoom.png")
    for f, r in zip(files, runs):
        animate(r, os.path.join(os.path.dirname(prefix), "anim_" + os.path.splitext(os.path.basename(f))[0]))


def animate(r, out):
    """density movie in the source frame: whole patch (top) and north-edge zoom
    (bottom, colour range 0-0.5 to show the faint fingers)"""
    from matplotlib.animation import FuncAnimation, FFMpegWriter, PillowWriter
    g = r["grid"]; snaps = r["snapshots"]
    hx, hy = r["patch_half_x"] / 1e3, r["patch_half_y"] / 1e3
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8.0, 7.0), layout="constrained",
                                 height_ratios=[1.6, 1.0])
    ims = []
    for ax, vmax in ((a1, 1.0), (a2, 0.5)):
        im = ax.pcolormesh(g.x / 1e3, g.y / 1e3, (snaps[0][1] - r["n0"]).T / r["dn"],
                           shading="auto", cmap=DENSITY_CMAP, vmin=0, vmax=vmax)
        ims.append(im)
        ax.set_aspect("equal"); ax.set_ylabel("y (km, north)")
        fig.colorbar(im, ax=ax, shrink=0.9, label=r"$(n-n_0)/\Delta n$")
    a1.plot([-hx, hx, hx, -hx, -hx], [-hy, -hy, hy, hy, -hy], "--", color=GUIDE, lw=0.6)
    a1.set_xlim(-hx - 50, hx + 30); a1.set_ylim(-hy - 30, hy + 35)
    a2.axhline(hy, color=GUIDE, ls="--", lw=0.6)
    a2.set_xlim(-hx - 20, hx + 10); a2.set_ylim(hy - 10, hy + 35)
    a2.set_xlabel("x (km, east)")
    a2.set_title("north edge (colour range 0-0.5)", fontsize=9)
    title = a1.set_title("", fontsize=10)
    tlabel = a1.text(0.02, 0.96, "", transform=a1.transAxes, va="top", ha="left",
                     fontsize=14, color="white", bbox=dict(boxstyle="round,pad=0.3", fc="black", ec="white", lw=0.6, alpha=0.75))

    def draw(j):
        t, n, _ = snaps[j]
        for im in ims:
            im.set_array(((n - r["n0"]).T / r["dn"]).ravel())
        tlabel.set_text(f"t = {t:4.0f} s")
        title.set_text(rf"$\alpha$ = {r['alpha_rec']:.1e} m$^3$/s "
                       f"(source frame; source moves east at {r['source_velocity'][0]:.0f} m/s)")
        return ims

    anim = FuncAnimation(fig, draw, frames=len(snaps), interval=125)
    anim.save(out + ".mp4", writer=FFMpegWriter(fps=8, bitrate=3000), dpi=120)
    anim.save(out + ".gif", writer=PillowWriter(fps=8), dpi=80)
    plt.close(fig)
    print("wrote", out + ".mp4", out + ".gif")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
