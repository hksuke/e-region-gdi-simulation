"""
Patch maintained by a moving precipitation source (q convecting with ExB) and
recombination; computed in the frame of the source.

usage: python run_source.py alpha out.pkl [Nx Ny Lx_km Ly_km T lambda_cut_km src_ripple_m lmin_km]
"""
import sys, pickle, time
import run_gdi

a = float(sys.argv[1]); out = sys.argv[2]
args = sys.argv[3:]
Nx, Ny = (int(args[0]), int(args[1])) if len(args) > 1 else (301, 241)
Lx, Ly = (float(args[2]) * 1e3, float(args[3]) * 1e3) if len(args) > 3 else (450e3, 360e3)
T = float(args[4]) if len(args) > 4 else 1500.0
lc = float(args[5]) * 1e3 if len(args) > 5 and float(args[5]) > 0 else None
amp = float(args[6]) if len(args) > 6 else 200.0
lmin = float(args[7]) * 1e3 if len(args) > 7 else 5e3

t0 = time.time()
r = run_gdi.run(Nx=Nx, Ny=Ny, Lx=Lx, Ly=Ly, total_time=T, snapshot_dt=50.0,
                D_diff=6.0, dt_max=2.0, patch_half_x=100e3, patch_half_y=50e3,
                frame="source", alpha_rec=a, source_ripple_amp=amp,
                source_ripple_lmin=lmin, lambda_cut=lc)
print("wall", time.time() - t0)
with open(out, "wb") as f:
    pickle.dump(r, f)
