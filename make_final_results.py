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
    # dx = 1.5 km under-resolves the 10 km ripple growth (NOTE.md 10.2):
    # growth rates here are lower bounds, qualitative only.
    t0 = time.time()
    result = run.run(
        Nx=301, Ny=241, Lx=450e3, Ly=360e3,
        total_time=2200.0, snapshot_dt=100.0,
        D_diff=6.0, cfl=0.4, dt_max=2.0,
        patch_half_x=100e3, patch_half_y=50e3,
        frame="lab", integrator="rk2",
    )
    print("total wall time:", time.time() - t0)

    out_path = os.path.join(RESULTS_DIR, "gdi_final_result.pkl")
    with open(out_path, "wb") as f:
        pickle.dump(result, f)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
