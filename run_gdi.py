"""
Driver for the E-region gradient-drift instability (GDI) simulation.

Initial condition: a 100 km x 100 km density-enhanced patch (smoothed edges) with a
small sinusoidal ripple imposed on BOTH the north and the south boundary of the patch.
We then watch, self-consistently, which edge amplifies (unstable, gradient-drift
growth) and which edge decays (stable) as the coupled potential/advection system
evolves.
"""

import time
import numpy as np

import gdi_simulation as gdi


def initial_density(grid, n0, dn, patch_half_x, patch_half_y, edge_width,
                     perturb_amp, perturb_wavelength, seed=0):
    rng = np.random.default_rng(seed)
    phase_s = rng.uniform(0, 2 * np.pi)
    phase_n = rng.uniform(0, 2 * np.pi)

    k = 2 * np.pi / perturb_wavelength
    y_south = -patch_half_y + perturb_amp * np.sin(k * grid.x + phase_s)
    y_north = patch_half_y + perturb_amp * np.sin(k * grid.x + phase_n)

    fx = 0.5 * (np.tanh((grid.x + patch_half_x) / edge_width)
                - np.tanh((grid.x - patch_half_x) / edge_width))

    fy = np.zeros_like(grid.X)
    for i in range(grid.Nx):
        fy[i, :] = 0.5 * (np.tanh((grid.y - y_south[i]) / edge_width)
                           - np.tanh((grid.y - y_north[i]) / edge_width))

    n = n0 + dn * (fx[:, None] * fy)
    return n, y_south, y_north


def edge_location(grid, n, n0, dn, side, patch_half_x, threshold=0.5, x_margin=10.0e3):
    """For each x column safely inside the patch's east/west extent (trimmed by
    x_margin to avoid the corner regions), find the y where the normalized
    density profile (n-n0)/dn last crosses `threshold` moving outward (north:
    increasing y; south: decreasing y) from the patch interior. This directly
    tracks the *shape* of the unstable edge (growing plumes/fingers), which a
    fixed-y Fourier probe cannot: once a finger grows past the probe line its
    magnitude there saturates even though the finger itself keeps lengthening.
    """
    prof = (n - n0) / dn
    y = grid.y
    x_mask = np.abs(grid.x) < (patch_half_x - x_margin)
    result = np.full(grid.Nx, np.nan)
    if side == "north":
        y_mask = y > 0
        y_sub = y[y_mask]
        for i in np.where(x_mask)[0]:
            idx = np.where(prof[i, y_mask] < threshold)[0]
            if len(idx):
                result[i] = y_sub[idx[0]]
    else:
        y_mask = y < 0
        y_sub = y[y_mask]
        for i in np.where(x_mask)[0]:
            idx = np.where(prof[i, y_mask] < threshold)[0]
            if len(idx):
                result[i] = y_sub[idx[-1]]
    return result


def edge_growth_metric(grid, n, n0, dn, patch_half_x, patch_half_y, side):
    """RMS deviation of the tracked edge location from its nominal (unperturbed)
    position -- grows as fingers/plumes lengthen, stays small if the edge stays
    smooth and near its initial location."""
    loc = edge_location(grid, n, n0, dn, side, patch_half_x)
    nominal = patch_half_y if side == "north" else -patch_half_y
    dev = loc - nominal
    dev = dev[np.isfinite(dev)]
    if len(dev) == 0:
        return 0.0
    return float(np.sqrt(np.mean(dev**2)))


def run(Nx=121, Ny=121, Lx=220e3, Ly=220e3, total_time=4000.0,
        snapshot_dt=400.0, cfl=0.4, D_diff=5.0, verbose=True,
        patch_half_x=50.0e3, patch_half_y=50.0e3, advect_species="electron"):
    """advect_species selects which species' velocity is used to transport the
    density (both are mathematically consistent given exact current continuity,
    see module docstring): 'ion' co-moves in the slow (~tens of m/s) ion Pedersen
    drift frame; 'electron' co-moves in the fast (~hundreds of m/s) ExB drift
    frame, i.e. the whole patch drifts bodily eastward with the electron ExB
    velocity while the north/south edges still grow/decay via the same
    gradient-drift physics."""
    grid = gdi.Grid(Lx, Ly, Nx, Ny)

    n0 = 2.0e10     # background electron density, m^-3
    dn = 8.0e10     # density enhancement inside the patch
    edge_width = max(5.0e3, 2.5 * grid.dx)  # smoothing width, resolved by >=2.5 cells
    perturb_amp = 1.0e3   # 1.0 km amplitude ripple on the edges
    perturb_wavelength = 10.0e3  # 10 km ripple wavelength on the north/south edges
    k_target = 2 * np.pi / perturb_wavelength
    patch_half = patch_half_y  # used by the (north/south) edge-growth diagnostics

    n, y_south0, y_north0 = initial_density(
        grid, n0, dn, patch_half_x, patch_half_y, edge_width,
        perturb_amp, perturb_wavelength, seed=1,
    )

    E0y = -gdi.E0_vec[1]  # magnitude (E0_vec[1] is negative -> southward)
    assert gdi.E0_vec[1] < 0

    if advect_species == "electron":
        M_species, v_species0 = gdi.M_e, gdi.v_e0
    elif advect_species == "ion":
        M_species, v_species0 = gdi.M_i, gdi.v_i0
    else:
        raise ValueError("advect_species must be 'ion' or 'electron'")

    t = 0.0
    next_snap = 0.0
    snapshots = []
    diag_t, diag_south, diag_north = [], [], []

    step = 0
    t_wall0 = time.time()
    while t < total_time:
        phi, Sigma_P, Sigma_H = gdi.build_and_solve_potential(
            grid, n, gdi.A_coeff, gdi.Bc_coeff, gdi.E0_vec
        )
        Ex, Ey = gdi.efield_from_potential(grid, phi, gdi.E0_vec)

        # perturbation velocity only (background v_species0 removed -> co-moving
        # frame drifting bodily at v_species0 in the lab frame)
        vx = M_species[0, 0] * Ex + M_species[0, 1] * Ey - v_species0[0]
        vy = M_species[1, 0] * Ex + M_species[1, 1] * Ey - v_species0[1]

        vmax = max(np.max(np.abs(vx)), np.max(np.abs(vy)), 1e-6)
        dt = cfl * min(grid.dx, grid.dy) / vmax
        dt = min(dt, 20.0)
        if t + dt > total_time:
            dt = total_time - t

        if t >= next_snap - 1e-9:
            rms_s = edge_growth_metric(grid, n, n0, dn, patch_half_x, patch_half_y, "south")
            rms_n = edge_growth_metric(grid, n, n0, dn, patch_half_x, patch_half_y, "north")
            diag_t.append(t)
            diag_south.append(rms_s)
            diag_north.append(rms_n)
            snapshots.append((t, n.copy(), phi.copy()))
            if verbose:
                print(f"t={t:8.1f}s  dt={dt:5.2f}s  rms_S={rms_s/1e3:.3f}km  "
                      f"rms_N={rms_n/1e3:.3f}km  vmax={vmax:.2f} m/s  "
                      f"wall={time.time()-t_wall0:.1f}s")
            next_snap += snapshot_dt

        n = gdi.advect_step(grid, n, vx, vy, dt, D=D_diff)
        n = np.clip(n, 1e8, None)
        t += dt
        step += 1

    # final snapshot
    phi, Sigma_P, Sigma_H = gdi.build_and_solve_potential(
        grid, n, gdi.A_coeff, gdi.Bc_coeff, gdi.E0_vec
    )
    rms_s = edge_growth_metric(grid, n, n0, dn, patch_half_x, patch_half_y, "south")
    rms_n = edge_growth_metric(grid, n, n0, dn, patch_half_x, patch_half_y, "north")
    diag_t.append(t)
    diag_south.append(rms_s)
    diag_north.append(rms_n)
    snapshots.append((t, n.copy(), phi.copy()))

    if verbose:
        print(f"Done: {step} steps, wall time {time.time()-t_wall0:.1f}s")

    return dict(
        grid=grid, n0=n0, dn=dn, patch_half=patch_half,
        patch_half_x=patch_half_x, patch_half_y=patch_half_y, edge_width=edge_width,
        perturb_amp=perturb_amp, perturb_wavelength=perturb_wavelength,
        k_target=k_target, y_south0=y_south0, y_north0=y_north0,
        advect_species=advect_species, v_species0=v_species0,
        snapshots=snapshots, diag_t=np.array(diag_t),
        diag_south=np.array(diag_south), diag_north=np.array(diag_north),
    )


if __name__ == "__main__":
    gdi.print_parameter_summary()
    print()
    print("=== quick low-resolution smoke test ===")
    result = run(Nx=61, Ny=61, Lx=220e3, Ly=220e3, total_time=600.0, snapshot_dt=150.0)
