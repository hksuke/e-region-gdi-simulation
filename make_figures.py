import os
import pickle

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

with open(os.path.join(RESULTS_DIR, "gdi_final_result.pkl"), "rb") as f:
    result = pickle.load(f)

grid = result["grid"]
n0, dn = result["n0"], result["dn"]
snaps = result["snapshots"]
t_arr = result["diag_t"]
S = result["diag_south"]
N = result["diag_north"]
patch_half_x = result["patch_half_x"]
patch_half_y = result["patch_half_y"]

# Instability dynamics are simulated in the ion co-moving frame (validated: clean,
# well-resolved N/S growth-rate asymmetry). The patch's actual bulk motion in the
# lab frame is the electron ExB drift v_e0 (~200 m/s eastward) -- we add that back
# in here as a rigid translation for the plots/animation, per the user's request
# that the patch visibly drift east with ExB. See make_final_results.py for why
# this decomposition (bulk ExB convection + relative gradient-drift growth) is
# used instead of directly advecting the density with the electron velocity.
import gdi_simulation as gdi
v_e0x = gdi.v_e0[0]  # ~200 m/s eastward


def patch_box(t):
    """Return (x_min,x_max,y_min,y_max) in km of the nominal (unperturbed) patch
    outline at time t, in the ExB-drifting lab frame."""
    xc = v_e0x * t / 1e3
    return (xc - patch_half_x / 1e3, xc + patch_half_x / 1e3,
            -patch_half_y / 1e3, patch_half_y / 1e3)


# ---------------- growth-rate fit (early, quasi-linear phase) ----------------
mask = (t_arr >= 0) & (t_arr <= 300)
pN = np.polyfit(t_arr[mask], np.log(N[mask]), 1)
pS = np.polyfit(t_arr[mask], np.log(S[mask]), 1)
gN, gS = pN[0], pS[0]

# ---------------- Figure 1: density snapshots (co-moving view + drift annotation) ----------------
sel_times = [0, 100, 300, 600, 1200, 2200]
idxs = [min(range(len(snaps)), key=lambda k: abs(snaps[k][0] - tt)) for tt in sel_times]
fig, axes = plt.subplots(1, len(idxs), figsize=(3.0 * len(idxs), 4.8), sharey=True)
for ax, k in zip(axes, idxs):
    t, n, phi = snaps[k]
    im = ax.pcolormesh(grid.x / 1e3, grid.y / 1e3, (n - n0).T / dn, shading="auto",
                        cmap="RdBu_r", vmin=-0.2, vmax=1.2, rasterized=True)
    drift_km = v_e0x * t / 1e3
    ax.set_title(f"t = {t:.0f} s\n(ExB drift: +{drift_km:.0f} km east)", fontsize=10)
    ax.axhline(patch_half_y / 1e3, color="k", lw=0.4, ls="--")
    ax.axhline(-patch_half_y / 1e3, color="k", lw=0.4, ls="--")
    ax.set_aspect("equal")
axes[0].set_ylabel("y (km, north)")
fig.supxlabel("x (km, relative to patch center)", y=-0.02)
fig.suptitle("North edge: gradient-drift unstable (plumes). South edge: linearly stable,\n"
             "later disturbed by waves radiated from the north-edge instability.\n"
             "View co-moves with the patch, which also drifts bodily east at the ExB speed (~200 m/s).",
             y=1.10, fontsize=11)
fig.colorbar(im, ax=axes, shrink=0.7, label=r"$(n-n_0)/\Delta n$")
fig.savefig(os.path.join(RESULTS_DIR, "fig1_snapshots.png"), dpi=140, bbox_inches="tight")
plt.close(fig)
print("wrote fig1_snapshots.png")

# ---------------- Figure 2: growth diagnostics ----------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

ax1.semilogy(t_arr, N / 1e3, "s-", color="crimson", ms=4, label="north edge (unstable)")
ax1.semilogy(t_arr, S / 1e3, "o-", color="steelblue", ms=4, label="south edge (stable)")
tt = np.linspace(0, 300, 50)
ax1.semilogy(tt, np.exp(np.polyval(pN, tt)) / 1e3, "--", color="crimson", lw=1,
             label=rf"fit: $\gamma_N$={gN*1e3:.2f} $\times10^{{-3}}$ s$^{{-1}}$")
ax1.semilogy(tt, np.exp(np.polyval(pS, tt)) / 1e3, "--", color="steelblue", lw=1,
             label=rf"fit: $\gamma_S$={gS*1e3:.2f} $\times10^{{-3}}$ s$^{{-1}}$")
ax1.set_xlim(0, 500)
ax1.set_xlabel("t (s)")
ax1.set_ylabel("RMS edge displacement (km)")
ax1.set_title("early (quasi-linear) phase")
ax1.legend(fontsize=8)
ax1.grid(alpha=0.3)

ax2.plot(t_arr, N / 1e3, "s-", color="crimson", ms=3, label="north edge")
ax2.plot(t_arr, S / 1e3, "o-", color="steelblue", ms=3, label="south edge")
ax2.set_xlabel("t (s)")
ax2.set_ylabel("RMS edge displacement (km)")
ax2.set_title("full evolution (incl. nonlinear stage)")
ax2.legend(fontsize=8)
ax2.grid(alpha=0.3)

fig.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "fig2_growth.png"), dpi=140, bbox_inches="tight")
plt.close(fig)
print("wrote fig2_growth.png")
print(f"gamma_N = {gN:.5f} 1/s (e-fold {1/gN:.1f} s), gamma_S = {gS:.5f} 1/s (e-fold {1/gS:.1f} s)")

# ---------------- Animation: lab frame, patch bodily drifts east with ExB ----------------
t_last = snaps[-1][0]
x_lab_max = (v_e0x * t_last + patch_half_x + 100e3) / 1e3
x_lab_min = -(patch_half_x + 100e3) / 1e3

fig, ax = plt.subplots(figsize=(9.0, 4.8))
t0, n_first, _ = snaps[0]
im = ax.pcolormesh(grid.x / 1e3, grid.y / 1e3, (n_first - n0).T / dn, shading="auto",
                    cmap="RdBu_r", vmin=-0.2, vmax=1.2)
box, = ax.plot([], [], "k--", lw=0.6)
ax.set_xlim(x_lab_min, x_lab_max)
ax.set_ylim(grid.y.min() / 1e3, grid.y.max() / 1e3)
ax.set_xlabel("x (km, east, lab frame)")
ax.set_ylabel("y (km, north)")
ax.set_aspect("equal")
title = ax.set_title("t = 0 s")
fig.colorbar(im, ax=ax, shrink=0.8, label=r"$(n-n_0)/\Delta n$")


def redraw(k):
    # QuadMesh coordinates from pcolormesh can't be updated in place, so we
    # remove the old mesh and draw a fresh one each frame at the shifted x.
    global im
    im.remove()
    t, n, phi = snaps[k]
    x_shift = grid.x / 1e3 + v_e0x * t / 1e3
    im = ax.pcolormesh(x_shift, grid.y / 1e3, (n - n0).T / dn, shading="auto",
                        cmap="RdBu_r", vmin=-0.2, vmax=1.2)
    xlo, xhi, ylo, yhi = patch_box(t)
    box.set_data([xlo, xhi, xhi, xlo, xlo], [ylo, ylo, yhi, yhi, ylo])
    title.set_text(f"t = {t:.0f} s   (patch center: +{v_e0x*t/1e3:.0f} km east)")
    return im, box, title


anim = FuncAnimation(fig, redraw, frames=len(snaps), interval=250, blit=False)
anim.save(os.path.join(RESULTS_DIR, "gdi_evolution.gif"), writer=PillowWriter(fps=4))
plt.close(fig)
print("wrote gdi_evolution.gif")
