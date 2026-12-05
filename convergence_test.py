"""
Nonlinear-stage resolution convergence test, with and without the explicit
short-wavelength cutoff (hyperdiffusion, run_gdi.run(lambda_cut=...)).

Setup: x-periodic strip (Lx = 40 km) through a slab patch (same edges/density
as the production patch), 1 km ripple at 10 km plus a 100 m RMS broadband
ripple (2-40 km), identical on every grid. Lab frame, SSP-RK2.

usage:
    python convergence_test.py run  dx_km  lambda_cut_km(0=none)  out.npz
    python convergence_test.py compare  out1.npz out2.npz ...   (finest last)
"""

import sys
import numpy as np

import run_gdi

LX, LY, HALF, T_END, SNAP = 40e3, 200e3, 50e3, 800.0, 100.0


def run(dx, lambda_cut, out):
    Nx = int(round(LX / dx))
    Ny = int(round(LY / dx)) + 1
    r = run_gdi.run(Nx=Nx, Ny=Ny, Lx=LX, Ly=LY, total_time=T_END, snapshot_dt=SNAP,
                    D_diff=6.0, dt_max=2.0, patch_half_x=1e12, patch_half_y=HALF,
                    periodic_x=True, edge_width=5e3, broadband_amp=100.0,
                    lambda_cut=lambda_cut, verbose=True)
    g = r["grid"]
    ts = np.array([s[0] for s in r["snapshots"]])
    prof = np.array([(s[1].mean(axis=0) - r["n0"]) / r["dn"] for s in r["snapshots"]])
    # x-spectrum of the north-half density, averaged over y (power per mode m)
    north = g.y > 0
    spec = np.array([np.mean(np.abs(np.fft.rfft((s[1][:, north] - s[1][:, north].mean(0))
                                                / r["dn"], axis=0) / g.Nx) ** 2, axis=1)
                     for s in r["snapshots"]])
    np.savez(out, ts=ts, y=g.y, prof=prof, spec=spec, dx=dx, D4=r["D4"],
             lambda_cut=lambda_cut or 0.0, **{k: v for k, v in r["diag"].items()})


def compare(files):
    runs = [dict(np.load(f)) for f in files]
    ref = runs[-1]
    yr = ref["y"]
    print(f"reference: dx={ref['dx']/1e3:.3f} km, lambda_cut={ref['lambda_cut']/1e3:.1f} km")
    for r in runs:
        line = f"dx={r['dx']/1e3:5.3f} km  lc={r['lambda_cut']/1e3:3.1f} km |"
        for t in (200.0, 400.0, 800.0):
            i = np.argmin(abs(r["ts"] - t)); j = np.argmin(abs(ref["ts"] - t))
            p = np.interp(yr, r["y"], r["prof"][i])
            err = np.trapezoid(np.abs(p - ref["prof"][j]), yr) / np.trapezoid(np.abs(ref["prof"][0]), yr)
            line += f" t={t:3.0f}: L1(<n>)={err:.3f} rmsN={r['rmsN'][i]/1e3:5.2f}km"
        print(line)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        lc = float(sys.argv[3]) * 1e3
        run(float(sys.argv[2]) * 1e3, lc if lc > 0 else None, sys.argv[4])
    else:
        compare(sys.argv[2:])
