"""
Finite-length patch vs x-infinite slab: linear growth of the seeded ripple.

For each patch length 2*half_x (and an x-periodic slab), two runs are made
from the same patch, with and without a tiny edge ripple (amplitude AMP).
Their difference dn is the exact linear perturbation (the slow evolution of
the finite patch itself cancels). Growth is measured from the k-component
of dn (Hann window over |x| < XWIN) integrated over the north / south half.
The equilibrium field at x = 0 is saved for comparison with the slab
equilibrium Ey = C / (A n).

usage: python finite_patch.py run half_x_km out.npz [amp_m [lambda_cut_km [dx_km]]]
       (half_x_km = 0: periodic slab)
       python finite_patch.py summary f1.npz ...
"""
import sys
import numpy as np

import gdi_simulation as gdi
import run_gdi
import linear_theory as lt
import verify_linear as vl

HALF_Y, W, LY, DX, T, AMP, LAM, XWIN, MARGIN = 10e3, 5e3, 160e3, 0.5e3, 200.0, 10.0, 10e3, 15e3, 60e3


def one(half_x, amp, lc=None):
    if half_x > 0:
        Lx = 2 * half_x + 2 * MARGIN
        kw = dict(Nx=int(round(Lx / DX)) + 1, patch_half_x=half_x, periodic_x=False)
    else:
        Lx = 4 * LAM
        kw = dict(Nx=int(round(Lx / DX)), patch_half_x=1e12, periodic_x=True)
    return run_gdi.run(Ny=int(round(LY / DX)) + 1, Lx=Lx, Ly=LY, total_time=T, snapshot_dt=10.0,
                       dt_max=1.0, D_diff=6.0, patch_half_y=HALF_Y, edge_width=W,
                       perturb_amp=amp, verbose=False, lambda_cut=lc, **kw)


def run(half_x, out, amp=AMP, lc=None):
    r1, r0 = one(half_x, amp, lc), one(half_x, 0.0, lc)
    g = r1["grid"]
    k = 2 * np.pi / LAM
    xs = np.abs(g.x) < XWIN if half_x > 0 else np.ones(g.Nx, bool)
    win = np.hanning(xs.sum()) if half_x > 0 else np.ones(xs.sum())
    ph = np.exp(-1j * k * g.x[xs]) * win / win.sum()
    ts, aN, aS = [], [], []
    for (t, n1, _), (_, n0_, _) in zip(r1["snapshots"], r0["snapshots"]):
        d = (n1 - n0_)[xs] / r1["dn"]
        nk = (d * ph[:, None]).sum(0)
        ts.append(t)
        aN.append(np.sqrt(np.sum(np.abs(nk[g.y > 0]) ** 2) * g.dy))
        aS.append(np.sqrt(np.sum(np.abs(nk[g.y < 0]) ** 2) * g.dy))
    # equilibrium field (t = 0, unperturbed) at x = 0
    n_eq = r0["snapshots"][0][1]
    phi = r0["snapshots"][0][2]
    Ex, Ey = gdi.efield_from_potential(g, phi, gdi.E0_vec)
    i0 = np.argmin(np.abs(g.x))
    np.savez(out, half_x=half_x, amp=amp, lc=lc or 0.0, dx=DX, ts=ts, aN=aN, aS=aS, y=g.y, Ex0=Ex[i0], Ey0=Ey[i0], n0col=n_eq[i0])


def summary(files):
    ts = np.arange(0, T + 1, 10.0)
    thN, thS = vl.theory_ivp(ts, lam=LAM, Ly=LY, half=HALF_Y, w=W, D=6.0, amp=AMP, Ny=801)
    y = np.linspace(-LY / 2, LY / 2, 1601)
    n, dndy = lt.slab_profile(y, 2e10, 8e10, W, HALF_Y)
    s, _, Ey_slab = lt.most_unstable(y, n, dndy, 2 * np.pi / LAM, D=6.0)
    jN = np.argmin(np.abs(y - (HALF_Y + W)))
    print(f"slab theory: gamma_max = {s.real:.4f} 1/s; IVP growth N x{thN[-1]/thN[0]:.1f} in {T:.0f} s; "
          f"Ey(y=0) = {Ey_slab[800]*1e3:.2f} mV/m, Ey(half+w) = {Ey_slab[jN]*1e3:.2f} mV/m")
    def g(t, a, lo, hi):
        m = (t >= lo) & (t <= hi)
        return np.polyfit(t[m], np.log(a[m]), 1)[0]
    print(f"{'theory slab IVP':22s} gamma_N(50-150 s) = {g(ts, thN, 50, 150):+.4f}  gamma_S = {g(ts, thS, 50, 150):+.4f}")
    for f in files:
        d = np.load(f)
        t, aN, aS = d["ts"], d["aN"], d["aS"]
        yy = d["y"]
        j0 = np.argmin(np.abs(yy)); jN = np.argmin(np.abs(yy - (HALF_Y + W)))
        name = "periodic slab" if d["half_x"] == 0 else f"patch {2*d['half_x']/1e3:.0f} km long"
        if "amp" in d.files:
            name += f" a={float(d['amp']):g}m lc={float(d['lc'])/1e3:g} dx={float(d['dx'])/1e3:g}"
        print(f"{name:45s} gamma_N(50-150 s) = {g(t, aN, 50, 150):+.4f}  gamma_S = {g(t, aS, 50, 150):+.4f}  "
              f"growth N x{aN[-1]/aN[0]:6.1f} | Ey(0) = {d['Ey0'][j0]*1e3:+.3f} mV/m, "
              f"Ey(half+w) = {d['Ey0'][jN]*1e3:+.2f}, Ex(0) = {d['Ex0'][j0]*1e3:+.2f} mV/m")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        if len(sys.argv) > 6:
            DX = float(sys.argv[6]) * 1e3
        lc = float(sys.argv[5]) * 1e3 if len(sys.argv) > 5 and float(sys.argv[5]) > 0 else None
        run(float(sys.argv[2]) * 1e3, sys.argv[3], float(sys.argv[4]) if len(sys.argv) > 4 else AMP, lc)
    else:
        summary(sys.argv[2:])
