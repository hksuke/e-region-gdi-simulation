"""
Patch maintained by a moving precipitation source (q convecting with ExB) and
recombination; computed in the frame of the source.

usage: python run_source.py out.pkl [key=value ...]
  keys (defaults): alpha=1e-13  dx_km=0.375  Lx_km=160  Ly_km=120
                   half_x_km=20  half_y_km=10  (patch 40 km E-W x 20 km N-S)
                   T=1200  snap=10  lc_km=3 (0 = no cutoff)
                   amp=200  lmin_km=3  lmax_km=40
"""
import sys, pickle, time
import run_gdi

p = dict(alpha=1e-13, dx_km=0.375, Lx_km=160.0, Ly_km=120.0, half_x_km=20.0, half_y_km=10.0,
         T=1200.0, snap=10.0, lc_km=3.0, amp=200.0, lmin_km=3.0, lmax_km=40.0)
out = sys.argv[1]
p.update({k: float(v) for k, v in (a.split("=") for a in sys.argv[2:])})

dx = p["dx_km"] * 1e3
Lx, Ly = p["Lx_km"] * 1e3, p["Ly_km"] * 1e3
t0 = time.time()
r = run_gdi.run(Nx=int(round(Lx / dx)) + 1, Ny=int(round(Ly / dx)) + 1, Lx=Lx, Ly=Ly,
                total_time=p["T"], snapshot_dt=p["snap"], D_diff=6.0, dt_max=2.0,
                patch_half_x=p["half_x_km"] * 1e3, patch_half_y=p["half_y_km"] * 1e3,
                frame="source", alpha_rec=p["alpha"], source_ripple_amp=p["amp"],
                source_ripple_lmin=p["lmin_km"] * 1e3, source_ripple_lmax=p["lmax_km"] * 1e3,
                lambda_cut=p["lc_km"] * 1e3 if p["lc_km"] > 0 else None)
print("wall", time.time() - t0)
with open(out, "wb") as f:
    pickle.dump(r, f)
