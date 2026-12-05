"""
Figures/animation from results/gdi_final_result.pkl (written by make_final_results.py).

Everything is shown in the LAB (neutral rest) frame in which the simulation is
run. No bulk ExB translation is added: in this thin-layer model the
Hall-dominated patch polarizes and is nearly stationary (NOTE.md 10.4).

Growth is measured with the Fourier amplitude |A_k| of the edge displacement at
the seeded ripple wavenumber (bulk edge motion excluded), and compared with the
nonlocal linear theory of the same model (linear_theory.py).
"""

import os
import pickle

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import LinearSegmentedColormap

import linear_theory as lt

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

COLOR_N = "#2a78d6"   # categorical slot 1 (north edge)
COLOR_S = "#eb6834"   # categorical slot 2 (south edge)
INK2 = "#5f5e5a"      # secondary ink for reference lines
DENSITY_CMAP = LinearSegmentedColormap.from_list(
    "seq_blue", ["#ffffff", "#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b"])

FIT_T_MAX = 200.0     # s, end of the quasi-linear fit window

with open(os.path.join(RESULTS_DIR, "gdi_final_result.pkl"), "rb") as f:
    result = pickle.load(f)

grid = result["grid"]
n0, dn = result["n0"], result["dn"]
snaps = result["snapshots"]
diag = result["diag"]
t_arr = diag["t"]
patch_half_x = result["patch_half_x"]
patch_half_y = result["patch_half_y"]
k = result["k_target"]


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(alpha=0.25, lw=0.6)


# ---------------- linear-theory reference (x-uniform slab, same edges/domain) ----
y_th = np.linspace(grid.y[0], grid.y[-1], 1201)
n_th, dndy_th = lt.slab_profile(y_th, n0, dn, result["edge_width"], patch_half_y)
s_th, _, _ = lt.most_unstable(y_th, n_th, dndy_th, k, D=result["D_diff"])
gamma_th = s_th.real

# ---------------- growth-rate fit of |A_k| (quasi-linear phase) ----------------
mask = t_arr <= FIT_T_MAX
pN = np.polyfit(t_arr[mask], np.log(diag["ampN"][mask]), 1)
pS = np.polyfit(t_arr[mask], np.log(diag["ampS"][mask]), 1)
gN, gS = pN[0], pS[0]

# ---------------- Figure 1: density snapshots (lab frame) ----------------
sel_times = [0, 100, 300, 600, 1200, 2200]
idxs = [min(range(len(snaps)), key=lambda j: abs(snaps[j][0] - tt)) for tt in sel_times]
xlim = (patch_half_x + 40e3) / 1e3
ylim = (patch_half_y + 50e3) / 1e3
fig, axes = plt.subplots(len(idxs) // 2, 2, figsize=(7.2, 2.3 * len(idxs) // 2 + 0.6), layout="constrained",
                         sharex=True, sharey=True)
for ax, j in zip(axes.flat, idxs):
    t, n, phi = snaps[j]
    im = ax.pcolormesh(grid.x / 1e3, grid.y / 1e3, (n - n0).T / dn, shading="auto",
                       cmap=DENSITY_CMAP, vmin=0.0, vmax=1.0, rasterized=True)
    ax.axhline(patch_half_y / 1e3, color=INK2, lw=0.5, ls="--")
    ax.axhline(-patch_half_y / 1e3, color=INK2, lw=0.5, ls="--")
    ax.set_xlim(-xlim, xlim)
    ax.set_ylim(-ylim, ylim)
    ax.set_aspect("equal")
    ax.text(0.01, 0.97, f"t = {t:.0f} s", transform=ax.transAxes, va="top", fontsize=9)
for ax in axes[:, 0]:
    ax.set_ylabel("y (km, north)")
for ax in axes[-1, :]:
    ax.set_xlabel("x (km, east)")
fig.suptitle("Density evolution, lab frame (dashed: initial edge positions)", fontsize=11)
fig.colorbar(im, ax=axes, shrink=0.6, label=r"$(n-n_0)/\Delta n$")
fig.savefig(os.path.join(RESULTS_DIR, "fig1_snapshots.png"), dpi=140, bbox_inches="tight")
plt.close(fig)
print("wrote fig1_snapshots.png")

# ---------------- Figure 2: growth diagnostics ----------------
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14, 4.2))

ax1.semilogy(t_arr, diag["ampN"] / 1e3, "s-", color=COLOR_N, ms=4, lw=2, label="north edge")
ax1.semilogy(t_arr, diag["ampS"] / 1e3, "o-", color=COLOR_S, ms=4, lw=2, label="south edge")
tt = np.linspace(0, FIT_T_MAX, 50)
ax1.semilogy(tt, np.exp(np.polyval(pN, tt)) / 1e3, "--", color=COLOR_N, lw=1,
             label=rf"fit N: $\gamma$={gN*1e3:+.1f}$\times10^{{-3}}$ s$^{{-1}}$")
ax1.semilogy(tt, np.exp(np.polyval(pS, tt)) / 1e3, "--", color=COLOR_S, lw=1,
             label=rf"fit S: $\gamma$={gS*1e3:+.1f}$\times10^{{-3}}$ s$^{{-1}}$")
ax1.semilogy(tt, diag["ampN"][0] / 1e3 * np.exp(gamma_th * tt), ":", color=INK2, lw=1.5,
             label=rf"linear theory: $\gamma$={gamma_th*1e3:.1f}$\times10^{{-3}}$ s$^{{-1}}$")
ax1.set_xlim(0, 600)
ax1.set_ylim(1e-2, 2e1)
ax1.set_xlabel("t (s)")
ax1.set_ylabel(r"ripple amplitude $|A_k|$ (km)")
ax1.set_title(f"(a) seeded mode, λ = {result['perturb_wavelength']/1e3:.0f} km")
ax1.legend(fontsize=8)

ax2.plot(t_arr, diag["rmsN"] / 1e3, "s-", color=COLOR_N, ms=3, lw=2, label="north edge")
ax2.plot(t_arr, diag["rmsS"] / 1e3, "o-", color=COLOR_S, ms=3, lw=2, label="south edge")
ax2.set_xlabel("t (s)")
ax2.set_ylabel("RMS edge roughness about mean (km)")
ax2.set_title("(b) roughness, all scales (incl. nonlinear)")
ax2.legend(fontsize=8)

ax3.plot(t_arr, (diag["meanN"] - patch_half_y) / 1e3, "s-", color=COLOR_N, ms=3, lw=2,
         label="north edge")
ax3.plot(t_arr, (diag["meanS"] + patch_half_y) / 1e3, "o-", color=COLOR_S, ms=3, lw=2,
         label="south edge")
ax3.set_xlabel("t (s)")
ax3.set_ylabel("mean edge displacement (km, +north)")
ax3.set_title("(c) bulk edge motion (not growth)")
ax3.legend(fontsize=8)

for ax in (ax1, ax2, ax3):
    style(ax)
fig.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "fig2_growth.png"), dpi=140, bbox_inches="tight")
plt.close(fig)
print("wrote fig2_growth.png")
print(f"gamma_N = {gN:+.5f} 1/s, gamma_S = {gS:+.5f} 1/s (fit t <= {FIT_T_MAX:.0f} s); "
      f"linear theory (slab) gamma = {gamma_th:.5f} 1/s")

# ---------------- Animation (lab frame) ----------------
fig, ax = plt.subplots(figsize=(9.0, 4.8))
t0, n_first, _ = snaps[0]
im = ax.pcolormesh(grid.x / 1e3, grid.y / 1e3, (n_first - n0).T / dn, shading="auto",
                   cmap=DENSITY_CMAP, vmin=0.0, vmax=1.0)
ax.axhline(patch_half_y / 1e3, color=INK2, lw=0.5, ls="--")
ax.axhline(-patch_half_y / 1e3, color=INK2, lw=0.5, ls="--")
ax.set_xlim(-xlim, xlim)
ax.set_ylim(-ylim, ylim)
ax.set_xlabel("x (km, east)")
ax.set_ylabel("y (km, north)")
ax.set_aspect("equal")
title = ax.set_title("t = 0 s")
fig.colorbar(im, ax=ax, shrink=0.8, label=r"$(n-n_0)/\Delta n$")


def redraw(j):
    t, n, phi = snaps[j]
    im.set_array(((n - n0).T / dn).ravel())
    title.set_text(f"t = {t:.0f} s  (lab frame)")
    return im, title


anim = FuncAnimation(fig, redraw, frames=len(snaps), interval=250, blit=False)
anim.save(os.path.join(RESULTS_DIR, "gdi_evolution.gif"), writer=PillowWriter(fps=4))
plt.close(fig)
print("wrote gdi_evolution.gif")
