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
from matplotlib.animation import FuncAnimation, PillowWriter, FFMpegWriter

# Arial (Helvetica fallback) for all text, including math
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
})

import linear_theory as lt

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

COLOR_N = "#2a78d6"   # categorical slot 1 (north edge)
COLOR_S = "#eb6834"   # categorical slot 2 (south edge)
INK2 = "#5f5e5a"      # secondary ink for reference lines
GUIDE = "#eb6834"     # guide lines drawn on the black/white density maps
DENSITY_CMAP = "gray"   # low density black, high density white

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
s_th, _, _ = lt.most_unstable(y_th, n_th, dndy_th, k, D=result["D_diff"], D4=result.get("D4", 0.0))
gamma_th = s_th.real
# linear initial-value solution for the same seed on an x-infinite slab
import verify_linear as vl
t_ivp = np.linspace(0, FIT_T_MAX, 41)
ivpN, _ = vl.theory_ivp(t_ivp, lam=result["perturb_wavelength"], Ly=grid.Ly, half=patch_half_y,
                        w=result["edge_width"], D=result["D_diff"], D4=result.get("D4", 0.0),
                        amp=result["perturb_amp"], n0=n0, dn=dn, Ny=801)

# edge diagnostics are meaningless once the 0.5 contour breaks up: mask them
bad = ((np.abs(diag["meanN"] - patch_half_y) > 0.5 * patch_half_y)
       | (np.abs(diag["meanS"] + patch_half_y) > 0.5 * patch_half_y)
       | (diag["rmsN"] > 0.5 * patch_half_y) | (diag["rmsS"] > 0.5 * patch_half_y))
if bad.any():
    bad[np.argmax(bad):] = True
diag = {key: (np.where(bad, np.nan, v) if key != "t" else v) for key, v in diag.items()}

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
    ax.axhline(patch_half_y / 1e3, color=GUIDE, lw=0.6, ls="--")
    ax.axhline(-patch_half_y / 1e3, color=GUIDE, lw=0.6, ls="--")
    ax.set_xlim(-xlim, xlim)
    ax.set_ylim(-ylim, ylim)
    ax.set_aspect("equal")
    ax.text(0.01, 0.97, f"t = {t:.0f} s", transform=ax.transAxes, va="top", fontsize=9, color="white")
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
ax1.semilogy(t_ivp, diag["ampN"][0] / 1e3 * ivpN / ivpN[0], ":", color=INK2, lw=1.5,
             label="linear theory, x-infinite slab (IVP)")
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
for ax in (ax2, ax3):
    if bad.any():
        ax.axvspan(t_arr[np.argmax(bad)], t_arr[-1], color=INK2, alpha=0.12, lw=0)
        ax.text(t_arr[np.argmax(bad)], 0.97, " edge broken up", transform=ax.get_xaxis_transform(),
                va="top", fontsize=8, color=INK2)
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
ax.axhline(patch_half_y / 1e3, color=GUIDE, lw=0.6, ls="--")
ax.axhline(-patch_half_y / 1e3, color=GUIDE, lw=0.6, ls="--")
ax.set_xlim(-xlim, xlim)
ax.set_ylim(-ylim, ylim)
ax.set_xlabel("x (km, east)")
ax.set_ylabel("y (km, north)")
ax.set_aspect("equal")
title = ax.set_title("Density, lab frame")
tlabel = ax.text(0.02, 0.96, "t = 0 s", transform=ax.transAxes, va="top", ha="left",
                 fontsize=14, color="white", bbox=dict(boxstyle="round,pad=0.3", fc="black", ec="white", lw=0.6, alpha=0.75))
fig.colorbar(im, ax=ax, shrink=0.8, label=r"$(n-n_0)/\Delta n$")


def redraw(j):
    t, n, phi = snaps[j]
    im.set_array(((n - n0).T / dn).ravel())
    tlabel.set_text(f"t = {t:4.0f} s")
    return im, tlabel


anim = FuncAnimation(fig, redraw, frames=len(snaps), interval=125, blit=False)
anim.save(os.path.join(RESULTS_DIR, "gdi_evolution.gif"), writer=PillowWriter(fps=8))
anim.save(os.path.join(RESULTS_DIR, "gdi_evolution.mp4"), writer=FFMpegWriter(fps=8, bitrate=3000), dpi=120)
plt.close(fig)
print("wrote gdi_evolution.gif, gdi_evolution.mp4")
