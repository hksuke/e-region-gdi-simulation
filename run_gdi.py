"""
Driver for the E-region gradient-drift instability (GDI) simulation.

Initial condition: a density-enhanced patch (smoothed edges) with a
small sinusoidal ripple imposed on BOTH the north and the south boundary of the patch.
We then watch, self-consistently, which edge amplifies (unstable, gradient-drift
growth) and which edge decays (stable) as the coupled potential/advection system
evolves.
"""

import time
import numpy as np

import gdi_simulation as gdi


def initial_density(grid, n0, dn, patch_half_x, patch_half_y, edge_width,
                     perturb_amp, perturb_wavelength, seed=0,
                     broadband_amp=0.0, broadband_lmin=2.0e3, broadband_lmax=40.0e3):
    """broadband_amp > 0 adds, on both edges, a sum of sinusoidal ripples with
    wavelengths Lx/m in [broadband_lmin, broadband_lmax] and fixed random phases
    (RMS displacement broadband_amp). It is identical on every grid, so runs at
    different resolutions start from the same smooth initial condition."""
    rng = np.random.default_rng(seed)
    phase_s = rng.uniform(0, 2 * np.pi)
    phase_n = rng.uniform(0, 2 * np.pi)

    k = 2 * np.pi / perturb_wavelength
    y_south = -patch_half_y + perturb_amp * np.sin(k * grid.x + phase_s)
    y_north = patch_half_y + perturb_amp * np.sin(k * grid.x + phase_n)

    if broadband_amp > 0.0:
        Lx = grid.Lx
        ms = [m for m in range(1, 10000) if broadband_lmin <= Lx / m <= broadband_lmax]
        a = broadband_amp * np.sqrt(2.0 / len(ms))
        for m in ms:
            km = 2 * np.pi * m / Lx
            y_south = y_south + a * np.sin(km * grid.x + rng.uniform(0, 2 * np.pi))
            y_north = y_north + a * np.sin(km * grid.x + rng.uniform(0, 2 * np.pi))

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
    increasing y; south: decreasing y) from the patch interior, linearly
    interpolated between grid points (sub-cell accuracy: the ripple amplitude
    is comparable to the grid spacing). Columns outside the trimmed range -> nan.
    """
    prof = (n - n0) / dn
    y = grid.y
    result = np.full(grid.Nx, np.nan)
    x_mask = np.abs(grid.x) < (patch_half_x - x_margin)
    for i in np.where(x_mask)[0]:
        p = prof[i]
        if side == "north":
            idx = np.where((y > 0) & (p < threshold))[0]
            if len(idx) == 0 or idx[0] == 0:
                continue
            j1, j2 = idx[0] - 1, idx[0]
        else:
            idx = np.where((y < 0) & (p < threshold))[0]
            if len(idx) == 0 or idx[-1] == len(y) - 1:
                continue
            j1, j2 = idx[-1], idx[-1] + 1
        p1, p2 = p[j1], p[j2]
        result[i] = y[j1] + (threshold - p1) * (y[j2] - y[j1]) / (p2 - p1)
    return result


def edge_diagnostics(grid, n, n0, dn, patch_half_x, side, k):
    """Diagnostics of one (north/south) edge:
      amp_k : amplitude of the Fourier component at the seeded ripple
              wavenumber k of the edge displacement (the quantity linear theory
              predicts; insensitive to a bulk shift of the whole edge)
      mean  : mean edge position (bulk motion of the edge, y)
      rms   : RMS of the edge displacement about its mean (all scales; a
              measure of total roughness in the nonlinear stage)
    A bulk shift of the whole edge must NOT be counted as growth: the previous
    RMS-about-nominal metric was dominated by it."""
    loc = edge_location(grid, n, n0, dn, side, patch_half_x)
    ok = np.isfinite(loc)
    if not np.any(ok):
        return np.nan, np.nan, np.nan
    xs, e = grid.x[ok], loc[ok]
    mean = float(e.mean())
    d = e - mean
    amp_k = float(2 * np.abs(np.mean(d * np.exp(-1j * k * xs))))
    rms = float(np.sqrt(np.mean(d**2)))
    return amp_k, mean, rms


def ion_velocity(grid, n, frame_velocity=(0.0, 0.0), sigma_ext=0.0):
    """Self-consistent ion velocity for density n, minus a constant frame velocity."""
    phi, _, _ = gdi.build_and_solve_potential(grid, n, gdi.A_coeff, gdi.Bc_coeff, gdi.E0_vec,
                                              sigma_ext=sigma_ext)
    Ex, Ey = gdi.efield_from_potential(grid, phi, gdi.E0_vec)
    M = gdi.M_i
    vx = M[0, 0] * Ex + M[0, 1] * Ey - frame_velocity[0]
    vy = M[1, 0] * Ex + M[1, 1] * Ey - frame_velocity[1]
    return vx, vy, phi


def run(Nx=121, Ny=121, Lx=220e3, Ly=220e3, total_time=4000.0,
        snapshot_dt=400.0, cfl=0.4, dt_max=2.0, D_diff=5.0, verbose=True,
        patch_half_x=50.0e3, patch_half_y=50.0e3, frame="lab", integrator="rk2",
        periodic_x=False, ext_ratio=0.0, lambda_cut=None, D4=None,
        broadband_amp=0.0, edge_width=None, alpha_rec=0.0, source_velocity=None,
        perturb_amp=1.0e3, source_ripple_amp=0.0, source_ripple_lmin=2.0e3,
        source_ripple_lmax=40.0e3):
    """Density is advected with the ion velocity (equivalent to the electron
    continuity equation given div J = 0, and numerically much better behaved).

    frame      : 'lab' (neutral rest frame; default) or 'ion' (co-moving with the
                 uniform background ion drift v_i0 = M_i E0, a Galilean shift).
                 Note: in the Hall-dominated E-region the patch polarizes and is
                 nearly stationary in the lab frame (NOTE.md 10.4), so the 'ion'
                 frame makes the patch drift ~v_i0 north through the grid.
    integrator : 'rk2' (SSP-RK2/Heun, phi re-solved at each stage; default) or
                 'euler' (forward Euler -- numerically unstable for the
                 propagating GDI modes, NOTE.md 10.3; kept for comparison only).
    dt_max     : time-step cap [s]; must resolve the growth/oscillation time
                 (~1/0.1 s at the grid scale).
    ext_ratio  : external (F-region/magnetospheric) Pedersen conductivity in
                 units of the background E-layer Pedersen conductivity
                 e*n0*A (0 = isolated E layer). Shorts out polarization and
                 weakens GDI; it does NOT make the patch ExB-drift -- with
                 strong shorting the patch moves with the ions (NOTE.md 11.1).
    lambda_cut : explicit short-wavelength cutoff [m]. The hyperdiffusion D4 is
                 chosen (from linear theory of the north edge of this patch) so
                 that GDI at lambda_cut is marginal. Resolve it with >= ~8 cells.
    D4         : hyperdiffusion coefficient [m^4/s]; overrides lambda_cut.
    alpha_rec  : recombination coefficient [m^3/s] (0 = no chemistry: the patch
                 is a free-floating plasma cloud). With alpha_rec > 0 the patch
                 is maintained by a precipitation source
                     q(x, y, t) = alpha_rec * n_src(x - Vx t, y - Vy t)^2
                 where n_src is the smooth patch shape (no ripple) and
                 background, so that n = n_src is the local chemical
                 equilibrium. The source pattern moves with source_velocity V
                 (default: the ExB drift of E0, i.e. the magnetospheric wave
                 source convecting with ExB): dn/dt + div(n v_i) = q - alpha n^2.
                 The PLASMA still moves with the ions; only the pattern moves
                 with V (NOTE.md 12).
    source_ripple_amp : RMS [m] of a broadband ripple (wavelengths
                 [source_ripple_lmin, source_ripple_lmax], fixed random phases)
                 on the north/south edges of the SOURCE, moving with it
                 (structured precipitation boundary). Since recombination
                 erases any initial ripple in ~1/(alpha n), this is the
                 persistent seed that GDI can amplify.
    frame      : additionally 'source' = co-moving with the source pattern V
                 (the patch then stays in the domain).
    """
    grid = gdi.Grid(Lx, Ly, Nx, Ny, periodic_x=periodic_x)

    n0 = 2.0e10     # background electron density, m^-3
    dn = 8.0e10     # density enhancement inside the patch
    if edge_width is None:
        edge_width = max(5.0e3, 2.5 * grid.dx)  # smoothing width, resolved by >=2.5 cells
    perturb_wavelength = 10.0e3  # 10 km ripple wavelength on the north/south edges
    k_target = 2 * np.pi / perturb_wavelength

    n, y_south0, y_north0 = initial_density(
        grid, n0, dn, patch_half_x, patch_half_y, edge_width,
        perturb_amp, perturb_wavelength, seed=1, broadband_amp=broadband_amp,
    )

    sigma_ext = ext_ratio * gdi.e_charge * n0 * gdi.A_coeff

    if source_velocity is None:
        B = np.array([0.0, 0.0, gdi.Bz])
        vExB = np.cross([gdi.E0_vec[0], gdi.E0_vec[1], 0.0], B) / np.dot(B, B)
        source_velocity = vExB[:2]
    source_velocity = np.asarray(source_velocity, dtype=float)

    rng_src = np.random.default_rng(12345)
    src_modes = []
    if source_ripple_amp > 0:
        ms = [m for m in range(1, 100000)
              if source_ripple_lmin <= grid.Lx / m <= source_ripple_lmax]
        a = source_ripple_amp * np.sqrt(2.0 / len(ms))
        src_modes = [(2 * np.pi * m / grid.Lx, a, rng_src.uniform(0, 2 * np.pi),
                      rng_src.uniform(0, 2 * np.pi)) for m in ms]

    def source_shape(sx, sy):
        """source patch shape centred at (sx, sy); n_src^2 alpha = q"""
        xs = grid.x - sx
        dN = np.zeros_like(xs)
        dS = np.zeros_like(xs)
        for km, a, pn, ps in src_modes:
            dN += a * np.sin(km * xs + pn)
            dS += a * np.sin(km * xs + ps)
        fx = 0.5 * (np.tanh((xs + patch_half_x) / edge_width)
                    - np.tanh((xs - patch_half_x) / edge_width))
        Y = grid.y[None, :] - sy
        fy = 0.5 * (np.tanh((Y + patch_half_y - dS[:, None]) / edge_width)
                    - np.tanh((Y - patch_half_y - dN[:, None]) / edge_width))
        return n0 + dn * fx[:, None] * fy

    if alpha_rec > 0:
        # start from the chemical equilibrium of the source (incl. its ripple);
        # an initial ripple not present in the source would decay in ~1/(alpha n)
        n = source_shape(0.0, 0.0)

    if D4 is None:
        D4 = 0.0
        if lambda_cut is not None:
            import linear_theory as lt
            yw, nw, dnw, Eyw = lt.edge_window(n0, dn, edge_width, patch_half_y, Ly,
                                              dy=min(100.0, lambda_cut / 40),
                                              s_ext=sigma_ext / gdi.e_charge)
            D4 = lt.hyperdiffusion_for_cutoff(yw, nw, dnw, lambda_cut, D=D_diff,
                                              s_ext=sigma_ext / gdi.e_charge, Ey=Eyw,
                                              alpha=alpha_rec)
    if verbose:
        print(f"hyperdiffusion D4 = {D4:.3e} m^4/s"
              + (f" (cutoff lambda = {lambda_cut/1e3:.2f} km, "
                 f"{lambda_cut/grid.dx:.1f} cells)" if lambda_cut else ""))

    if frame == "lab":
        frame_velocity = np.zeros(2)
    elif frame == "ion":
        frame_velocity = np.array(gdi.v_i0)
    elif frame == "source":
        frame_velocity = source_velocity.copy()
    else:
        raise ValueError("frame must be 'lab', 'ion' or 'source'")
    # velocity of the source pattern relative to the grid
    v_src_grid = source_velocity - frame_velocity
    if verbose and alpha_rec > 0:
        print(f"source: alpha = {alpha_rec:.2e} m^3/s, V = ({source_velocity[0]:.1f}, "
              f"{source_velocity[1]:.1f}) m/s, frame = {frame}, "
              f"lifetime 1/(alpha n) = {1/(alpha_rec*(n0+dn)):.0f}-{1/(alpha_rec*n0):.0f} s")

    def production(t):
        if alpha_rec <= 0:
            return 0.0
        return alpha_rec * source_shape(v_src_grid[0] * t, v_src_grid[1] * t) ** 2
    if integrator not in ("rk2", "euler"):
        raise ValueError("integrator must be 'rk2' or 'euler'")

    def advance(n, vx, vy, dt, t):
        # Strang splitting: half chemistry, transport (RK2), half chemistry
        if alpha_rec > 0:
            # (velocity of the first RK stage is kept from before this half
            #  step: O(dt) splitting error, saves one potential solve)
            n = gdi.chemistry_step(n, production(t), alpha_rec, 0.5 * dt)
        n1 = np.clip(gdi.advect_step(grid, n, vx, vy, dt, D=D_diff), 1e8, None)
        if integrator == "rk2":
            vx1, vy1, _ = ion_velocity(grid, n1, frame_velocity, sigma_ext)
            n2 = np.clip(gdi.advect_step(grid, n1, vx1, vy1, dt, D=D_diff), 1e8, None)
            n1 = 0.5 * (n + n2)
        if alpha_rec > 0:
            n1 = gdi.chemistry_step(n1, production(t + dt), alpha_rec, 0.5 * dt)
        # hyperdiffusion as a separate implicit (Lie-split) step
        return gdi.hyperdiffuse(grid, n1, dt, D4)

    diag = {key: [] for key in ("t", "ampN", "ampS", "meanN", "meanS", "rmsN", "rmsS")}
    snapshots = []

    def record(t, n, phi):
        aN, mN, rN = edge_diagnostics(grid, n, n0, dn, patch_half_x, "north", k_target)
        aS, mS, rS = edge_diagnostics(grid, n, n0, dn, patch_half_x, "south", k_target)
        for key, val in zip(diag, (t, aN, aS, mN, mS, rN, rS)):
            diag[key].append(val)
        snapshots.append((t, n.copy(), phi.copy()))
        return aN, aS, mN, mS

    t = 0.0
    next_snap = 0.0
    step = 0
    t_wall0 = time.time()
    while t < total_time - 1e-9:
        vx, vy, phi = ion_velocity(grid, n, frame_velocity, sigma_ext)

        vmax = max(np.max(np.abs(vx)), np.max(np.abs(vy)), 1e-6)
        dt_cfl = cfl * min(grid.dx, grid.dy) / vmax
        # dt = dt_max / 2^m keeps dt on a few discrete values (cached LU for D4)
        dt = dt_max / 2.0 ** max(0, int(np.ceil(np.log2(dt_max / dt_cfl))))
        dt = min(dt, total_time - t)

        if t >= next_snap - 1e-9:
            aN, aS, mN, mS = record(t, n, phi)
            if verbose:
                print(f"t={t:8.1f}s  dt={dt:5.2f}s  |A_k| N={aN/1e3:.3f}km S={aS/1e3:.3f}km  "
                      f"mean y N={mN/1e3:+.2f}km S={mS/1e3:+.2f}km  vmax={vmax:.1f} m/s  "
                      f"wall={time.time()-t_wall0:.0f}s", flush=True)
            next_snap += snapshot_dt

        n = advance(n, vx, vy, dt, t)
        t += dt
        step += 1

    _, _, phi = ion_velocity(grid, n, frame_velocity, sigma_ext)
    record(t, n, phi)
    if verbose:
        print(f"Done: {step} steps, wall time {time.time()-t_wall0:.1f}s")

    return dict(
        grid=grid, n0=n0, dn=dn,
        patch_half_x=patch_half_x, patch_half_y=patch_half_y, edge_width=edge_width,
        perturb_amp=perturb_amp, perturb_wavelength=perturb_wavelength,
        k_target=k_target, y_south0=y_south0, y_north0=y_north0,
        frame=frame, frame_velocity=frame_velocity, integrator=integrator,
        ext_ratio=ext_ratio, D4=D4, alpha_rec=alpha_rec, source_velocity=source_velocity,
        source_ripple_amp=source_ripple_amp, source_q=production(0.0), lambda_cut=lambda_cut,
        D_diff=D_diff, snapshots=snapshots,
        diag={key: np.array(val) for key, val in diag.items()},
    )


if __name__ == "__main__":
    gdi.print_parameter_summary()
    print()
    print("=== quick low-resolution smoke test ===")
    result = run(Nx=61, Ny=61, Lx=220e3, Ly=220e3, total_time=600.0, snapshot_dt=150.0,
                 dt_max=5.0)
