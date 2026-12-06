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
    # Lab (neutral) frame, SSP-RK2 time stepping, ion-velocity advection.
    # No bulk ExB translation is added anywhere: in this thin-layer model the
    # Hall-dominated patch polarizes and is nearly stationary (NOTE.md 10.4).
    # Patch 40 km (E-W) x 20 km (N-S). dx = 0.375 km with the explicit
    # short-wavelength cutoff lambda_c = 3 km (8 cells; NOTE.md 11.2).
    t0 = time.time()
    result = run.run(
        Nx=533, Ny=427, Lx=200e3, Ly=160e3,
        total_time=2200.0, snapshot_dt=20.0,
        D_diff=6.0, cfl=0.4, dt_max=2.0,
        patch_half_x=20e3, patch_half_y=10e3,
        frame="lab", integrator="rk2", lambda_cut=3e3,
    )
    print("total wall time:", time.time() - t0)

    out_path = os.path.join(RESULTS_DIR, "gdi_final_result.pkl")
    with open(out_path, "wb") as f:
        pickle.dump(result, f)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
