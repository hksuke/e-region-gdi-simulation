"""
Linear-regime verification of the 2-D code against linear_theory.py.

Setup: x-periodic domain (one ripple wavelength), x-uniform slab equilibrium
(same tanh edges as the patch), a tiny sinusoidal displacement of both slab
edges, lab frame (no Galilean shift). We measure the growth rate and phase
velocity of the k-mode separately on the north (y>0) and south (y<0) halves
and compare with the nonlocal eigenvalue solution of the same model.

usage: python verify_linear.py dx_km integrator dt_max [D] [lam_km]
"""

import sys
import time
import numpy as np

import gdi_simulation as gdi
import linear_theory as lt


def step(grid, n, dt, integrator, D):
    def vel(nn):
        phi, _, _ = gdi.build_and_solve_potential(grid, nn, gdi.A_coeff, gdi.Bc_coeff, gdi.E0_vec)
        Ex, Ey = gdi.efield_from_potential(grid, phi, gdi.E0_vec)
        M = gdi.M_i
        return M[0, 0] * Ex + M[0, 1] * Ey, M[1, 0] * Ex + M[1, 1] * Ey

    vx, vy = vel(n)
    n1 = gdi.advect_step(grid, n, vx, vy, dt, D=D)
    if integrator == "euler":
        return n1
    vx, vy = vel(n1)
    n2 = gdi.advect_step(grid, n1, vx, vy, dt, D=D)
    return 0.5 * (n + n2)


def run_case(dx, integrator, dt_max, D=0.0, lam=10e3, Ly=200e3, half=50e3, w=5e3,
             amp=1e-4, t_end=400.0, n0=2e10, dn=8e10, verbose=False):
    Nx = int(round(lam / dx))
    Ny = int(round(Ly / dx)) + 1
    grid = gdi.Grid(lam, Ly, Nx, Ny, periodic_x=True)
    k = 2 * np.pi / lam
    X, Y = grid.X, grid.Y
    yN = half + amp * np.sin(k * X)
    yS = -half + amp * np.sin(k * X)
    n = n0 + dn * 0.5 * (np.tanh((Y - yS) / w) - np.tanh((Y - yN) / w))

    phase = np.exp(-1j * k * grid.x)[:, None]
    north, south = grid.y > 0, grid.y < 0
    ts, aN, aS, nks, drift = [], [], [], [], []
    nmean0 = n.mean(axis=0)
    t = 0.0
    t0 = time.time()
    while t < t_end - 1e-9:
        nk = (n * phase).mean(axis=0)
        ts.append(t)
        nks.append(nk)
        drift.append(np.max(np.abs(n.mean(axis=0) - nmean0)) / dn)
        for mask, a in ((north, aN), (south, aS)):
            a.append(np.sqrt(np.sum(np.abs(nk[mask]) ** 2) * grid.dy))
        dt = min(dt_max, t_end - t)
        n = step(grid, n, dt, integrator, D)
        t += dt
    ts, aN, aS = map(np.array, (ts, aN, aS))
    # phase of the north mode: projection on the final north profile
    ref = nks[-1] * north
    pN = np.unwrap([np.angle(np.vdot(ref, nk)) for nk in nks])

    win = (ts >= 0.25 * t_end) & (ts <= 0.75 * t_end)
    gN = np.polyfit(ts[win], np.log(aN[win]), 1)[0]
    gS = np.polyfit(ts[win], np.log(aS[win]), 1)[0]
    # n_k ~ exp(-i k v t)  -> v = -dphase/dt / k
    vN = -np.polyfit(ts[win], pN[win], 1)[0] / k
    return dict(gN=gN, gS=gS, vN=vN, wall=time.time() - t0, Nx=Nx, Ny=Ny,
                ts=ts, aN=aN, aS=aS, drift=np.array(drift), amp=amp)


def theory_ivp(ts, lam=10e3, Ly=200e3, half=50e3, w=5e3, D=0.0, D4=0.0, amp=1e-4,
               n0=2e10, dn=8e10, Ny=1201):
    """Linear initial-value solution of the same model for the same initial
    displacement (both edges displaced by amp*sin(kx)). Returns the north/south
    k-mode amplitudes  sqrt(sum |n_k|^2 dy)  at times ts."""
    import scipy.linalg as sla
    y = np.linspace(-Ly / 2, Ly / 2, Ny)
    n, dndy = lt.slab_profile(y, n0, dn, w, half)
    k = 2 * np.pi / lam
    s, V, _ = lt.growth_spectrum(y, n, dndy, k, D=D, D4=D4)
    # displacement eta*sin(kx) of the whole profile -> e^{ikx} coefficient i*eta*n'/2
    c0 = np.linalg.solve(V, 1j * amp * dndy[1:-1] / 2)
    yi = y[1:-1]
    dy = y[1] - y[0]
    aN, aS = [], []
    for t in ts:
        d = V @ (c0 * np.exp(s * t))
        aN.append(np.sqrt(np.sum(np.abs(d[yi > 0]) ** 2) * dy))
        aS.append(np.sqrt(np.sum(np.abs(d[yi < 0]) ** 2) * dy))
    return np.array(aN), np.array(aS)


def theory(lam=10e3, Ly=200e3, half=50e3, w=5e3, D=0.0, n0=2e10, dn=8e10, Ny=1601):
    y = np.linspace(-Ly / 2, Ly / 2, Ny)
    n, dndy = lt.slab_profile(y, n0, dn, w, half)
    k = 2 * np.pi / lam
    s, _, _ = lt.most_unstable(y, n, dndy, k, D=D)
    return s.real, -s.imag / k


if __name__ == "__main__":
    dx = float(sys.argv[1]) * 1e3
    integ = sys.argv[2]
    dt_max = float(sys.argv[3])
    D = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
    lam = float(sys.argv[5]) * 1e3 if len(sys.argv) > 5 else 10e3
    r = run_case(dx, integ, dt_max, D=D, lam=lam)
    print(f"dx={dx/1e3:.3f}km {integ:5s} dt={dt_max:5.2f}s D={D:4.1f} lam={lam/1e3:.0f}km "
          f"(Nx={r['Nx']},Ny={r['Ny']}): gamma_N={r['gN']:+.4e} gamma_S={r['gS']:+.4e} "
          f"v_ph,N={r['vN']:+.1f} m/s  wall={r['wall']:.0f}s", flush=True)
