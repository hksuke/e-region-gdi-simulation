import os
import time
import pickle

import numpy as np

import gdi_simulation as gdi
import run_gdi as run

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    gdi.print_parameter_summary()
    print()
    # Instability dynamics are computed in the ION co-moving frame: switching the
    # advecting species to the electron (ExB) velocity is mathematically
    # equivalent in the continuum (both continuity equations agree exactly given
    # div(J)=0), but ExB speeds are ~10-30x the ion Pedersen speeds, so at any
    # practical grid resolution the numerical (MUSCL) truncation error scales up
    # with it and swamps the delicate N/S growth-rate asymmetry (verified: even
    # at 241x201 resolution electron-frame advection gives near-identical N/S
    # growth, i.e. numerically dominated rather than physical). We therefore
    # keep the validated ion-frame dynamics and add the bulk electron ExB drift
    # as a rigid eastward translation on top, in make_figures.py -- the standard
    # decomposition of "bulk ExB convection" + "relative-drift gradient-drift
    # growth".
    t0 = time.time()
    result = run.run(
        Nx=301, Ny=241, Lx=450e3, Ly=360e3,
        total_time=2200.0, snapshot_dt=100.0,
        D_diff=6.0, cfl=0.4,
        patch_half_x=100e3, patch_half_y=50e3,
        advect_species="ion",
    )
    print("total wall time:", time.time() - t0)

    out_path = os.path.join(RESULTS_DIR, "gdi_final_result.pkl")
    with open(out_path, "wb") as f:
        pickle.dump(result, f)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
