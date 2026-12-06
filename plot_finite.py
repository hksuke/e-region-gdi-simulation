"""Figure for finite_patch.py results: results/finite/fig_finite.png"""
import numpy as np
import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import linear_theory as lt
import verify_linear as vl
import finite_patch as fp

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica"],
                     "mathtext.fontset": "custom", "mathtext.rm": "Arial",
                     "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold"})
SEQ = ["#86b6ef", "#3987e5", "#256abf", "#0d366b"]      # 40, 80, 160, 320 km
INK, INK2 = "#1f1e1c", "#5f5e5a"


def gfit(t, a):
    m = (t >= 50) & (t <= 150)
    return np.polyfit(t[m], np.log(a[m]), 1)[0]


ts = np.arange(0, fp.T + 1, 10.0)
thN, _ = vl.theory_ivp(ts, lam=fp.LAM, Ly=fp.LY, half=fp.HALF_Y, w=fp.W, D=6.0, amp=fp.AMP, Ny=801)

# slab theory with the Ey profile of the 2-D equilibrium at x = 0
y = np.linspace(-80e3, 80e3, 801)
n, dndy = lt.slab_profile(y, 2e10, 8e10, fp.W, fp.HALF_Y)
k = 2 * np.pi / fp.LAM


def ivp_rate(Ey):
    s, V, _ = lt.growth_spectrum(y, n, dndy, k, D=6.0, Ey=Ey)
    c0 = np.linalg.solve(V, 1j * fp.AMP * dndy[1:-1] / 2)
    aN = np.array([np.linalg.norm((V @ (c0 * np.exp(s * t)))[y[1:-1] > 0]) for t in ts])
    return gfit(ts, aN)


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), layout="constrained")
d0 = np.load("results/finite/h0.npz")
ax1.semilogy(ts, thN / thN[0], ":", color=INK2, lw=1.5, label="slab theory (IVP)")
ax1.semilogy(d0["ts"], d0["aN"] / d0["aN"][0], "-", color=INK, lw=2, label="periodic slab")
L, gsim, gth = [], [], []
for h, c in zip((20, 40, 80, 160), SEQ):
    d = np.load(f"results/finite/h{h}.npz")
    ax1.semilogy(d["ts"], d["aN"] / d["aN"][0], "-", color=c, lw=2, label=f"patch {2*h} km long")
    L.append(2 * h); gsim.append(gfit(d["ts"], d["aN"]))
    gth.append(ivp_rate(np.interp(y, d["y"], d["Ey0"])))
ax1.set_xlabel("t (s)"); ax1.set_ylabel("north k-mode amplitude (normalized)")
ax1.set_title("(a) linear growth of the 10 km ripple, north half", fontsize=10)
ax1.legend(fontsize=8)

gslab_sim, gslab_th = gfit(d0["ts"], d0["aN"]), gfit(ts, thN)
ax2.semilogx(L, np.array(gsim) * 1e3, "o-", color=SEQ[2], lw=2, ms=8, label="2-D simulation (patch)")
ax2.semilogx(L, np.array(gth) * 1e3, "s--", color=INK2, lw=1.5, ms=7,
             label="slab theory with the patch's Ey(y) at x = 0")
ax2.axhline(gslab_sim * 1e3, color=INK, lw=1, ls="-", label="periodic slab, simulation")
ax2.axhline(gslab_th * 1e3, color=INK2, lw=1, ls=":", label="slab theory")
ax2.set_xlabel("patch length (km, E-W); width 20 km")
ax2.set_ylabel(r"$\gamma_N$ (t = 50–150 s) ($10^{-3}$ s$^{-1}$)")
ax2.set_xticks(L); ax2.set_xticklabels([str(v) for v in L]); ax2.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax2.set_ylim(0, 35)
ax2.set_title("(b) growth rate vs patch length", fontsize=10)
ax2.legend(fontsize=8, loc="lower right")
for ax in (ax1, ax2):
    ax.grid(alpha=0.25, lw=0.6)
    for sd in ("top", "right"):
        ax.spines[sd].set_visible(False)
fig.savefig("results/finite/fig_finite.png", dpi=140)
print("sim", np.round(gsim, 4), "theory(2D Ey)", np.round(gth, 4), "slab", round(gslab_sim, 4), round(gslab_th, 4))
