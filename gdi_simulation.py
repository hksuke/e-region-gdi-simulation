"""
Gradient-Drift Instability (GDI) simulation for the ionospheric E-region (~100 km altitude).

Physical picture
-----------------
Local Cartesian frame: x = east, y = north, z = up.
Magnetic field is taken vertical and downward (appropriate for the high-latitude /
auroral E-region where the field is nearly vertical):   B = (0, 0, -B0),  B0 > 0.
Background electric field points south:                 E0 = (0, -E0y, 0), E0y > 0.

At E-region altitudes electrons are strongly magnetized (Omega_e >> nu_en) and drift
essentially at the ExB velocity, while ions are only weakly magnetized
(Omega_i ~ nu_in or smaller) and drift close to the collision-dominated mobility
limit, mostly along E. With E pointing south and B pointing down, the electron ExB
drift is eastward, so the Hall current (carried by the negatively charged electrons)
is westward -- consistent with the problem statement.

Model equations
----------------
Quasi-neutral, single thin layer (height-integrated "shell" at 100 km), electrostatic.
For each species s (electrons e, ions i) the steady, linearised perpendicular momentum
equation gives a mobility tensor M_s (2x2, constant in space because collision
frequencies and B are taken uniform):

    v_s = M_s . E_perp,          M_s = a_s I + b_s R,      R = [[0, 1], [-1, 0]]

    a_s = alpha_s / (1 + kappa_s^2)
    b_s = alpha_s * kappa_s / (1 + kappa_s^2)
    alpha_s = q_s / (m_s nu_s)
    kappa_s = Omega_s / nu_s,     Omega_s = q_s * B_z / m_s   (signed)

Current density  J = e n (v_i - v_e) = Sigma_P E_perp + Sigma_H (R E_perp)
    Sigma_P(x,y) = e n(x,y) * (a_i - a_e)      (Pedersen conductivity)
    Sigma_H(x,y) = e n(x,y) * (b_i - b_e)      (Hall conductivity)

Current continuity div(J) = 0 with E_perp = E0 - grad(phi) is solved for the
polarization potential phi with a face-centered, flux-conservative finite-volume
discretization (9-point stencil; see build_and_solve_potential). An analytically
reduced 5-point form was unstable when Sigma_H >> Sigma_P (NOTE.md section 3).

The plasma density is advected with the ION velocity (equivalent to the electron
continuity equation given div J = 0, and numerically much better behaved):

    dn/dt + div(n v_i) = 0,   v_i = M_i (E0 - grad(phi))

The frame of reference and time integration are chosen in run_gdi.run (default:
lab frame, SSP-RK2). x may be periodic (Grid(..., periodic_x=True)).
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import scipy.fft as sfft


# ----------------------------------------------------------------------------
# Physical parameters (representative E-region values near 100-110 km altitude)
# ----------------------------------------------------------------------------
e_charge = 1.602176634e-19       # C
m_e = 9.1093837015e-31           # kg
amu = 1.66053906660e-27          # kg
m_i = 30.0 * amu                 # kg, representative NO+/O2+ ion mass

B0 = 5.0e-5                      # T, |B| (vertical)
E0y_mag = 10.0e-3                # V/m, magnitude of southward background field

nu_en = 1.0e5                    # s^-1, electron-neutral collision frequency at ~100 km
nu_in = 3.0e3                    # s^-1, ion-neutral collision frequency at ~100 km

Bz = -B0                          # field points down


def mobility_tensor_coeffs(q, m, nu, Bz):
    """Return (a_s, b_s): Pedersen-like and Hall-like mobility coefficients
    such that v_s = a_s * E + b_s * R @ E,  R = [[0,1],[-1,0]]."""
    Omega = q * Bz / m            # signed cyclotron frequency
    kappa = Omega / nu
    alpha = q / (m * nu)
    denom = 1.0 + kappa**2
    a = alpha / denom
    b = alpha * kappa / denom
    return a, b, kappa, Omega


a_e, b_e, kappa_e, Omega_e = mobility_tensor_coeffs(-e_charge, m_e, nu_en, Bz)
a_i, b_i, kappa_i, Omega_i = mobility_tensor_coeffs(+e_charge, m_i, nu_in, Bz)

A_coeff = a_i - a_e   # Pedersen mobility difference  -> Sigma_P = e n A_coeff
Bc_coeff = b_i - b_e  # Hall mobility difference      -> Sigma_H = e n Bc_coeff

R = np.array([[0.0, 1.0], [-1.0, 0.0]])
M_e = a_e * np.eye(2) + b_e * R
M_i = a_i * np.eye(2) + b_i * R

E0_vec = np.array([0.0, -E0y_mag])   # southward
v_e0 = M_e @ E0_vec                   # background electron drift (~ExB, eastward)
v_i0 = M_i @ E0_vec                   # background ion drift (mobility-limited)


def print_parameter_summary():
    print("=== E-region plasma parameters (representative, ~100-110 km) ===")
    print(f"B0 = {B0*1e9:.0f} nT (vertical, downward)")
    print(f"E0 = {E0y_mag*1e3:.0f} mV/m (southward)")
    print(f"Omega_e = {Omega_e:.3e} rad/s, nu_en = {nu_en:.3e} 1/s, kappa_e = {kappa_e:.3e}")
    print(f"Omega_i = {Omega_i:.3e} rad/s, nu_in = {nu_in:.3e} 1/s, kappa_i = {kappa_i:.3e}")
    print(f"background electron drift v_e0 = {v_e0} m/s  (|v_e0| = {np.linalg.norm(v_e0):.1f} m/s)")
    print(f"background ion drift      v_i0 = {v_i0} m/s  (|v_i0| = {np.linalg.norm(v_i0):.1f} m/s)")
    print(f"Pedersen mobility diff  A = {A_coeff:.4e} m^2/(V s)")
    print(f"Hall mobility diff     Bc = {Bc_coeff:.4e} m^2/(V s)")


# ----------------------------------------------------------------------------
# Grid
# ----------------------------------------------------------------------------
class Grid:
    """periodic_x=False: x nodes include both walls (phi=0 Dirichlet there).
    periodic_x=True : x is periodic with period Lx (no x walls)."""
    def __init__(self, Lx, Ly, Nx, Ny, periodic_x=False):
        self.Lx, self.Ly = Lx, Ly
        self.Nx, self.Ny = Nx, Ny
        self.periodic_x = periodic_x
        if periodic_x:
            self.dx = Lx / Nx
            self.x = -Lx / 2 + self.dx * np.arange(Nx)
        else:
            self.dx = Lx / (Nx - 1)
            self.x = np.linspace(-Lx / 2, Lx / 2, Nx)
        self.dy = Ly / (Ny - 1)
        self.y = np.linspace(-Ly / 2, Ly / 2, Ny)
        self.X, self.Y = np.meshgrid(self.x, self.y, indexing="ij")  # shape (Nx, Ny)

    def idx(self, i, j):
        return i * self.Ny + j


# ----------------------------------------------------------------------------
# Elliptic solver for the polarization potential phi
# ----------------------------------------------------------------------------
def build_and_solve_potential(grid, n, A_coeff, Bc_coeff, E0_full, sigma_ext=0.0):
    """Solve div(J) = 0 for the polarization potential phi, with
    J = Sigma_P E_perp + Sigma_H (R E_perp),  E_perp = E0 - grad(phi),
    Sigma_P = e n A_coeff, Sigma_H = e n Bc_coeff, R = [[0,1],[-1,0]],
    and phi = 0 on the domain boundary.

    sigma_ext: spatially uniform external Pedersen conductivity [S/m] added in
    parallel to the E-layer Pedersen conductivity. It represents the F region /
    magnetosphere coupled along equipotential field lines: it closes current
    (shorting out polarization) but carries no E-region density.

    Discretization: a face-centered, flux-conservative finite-volume scheme.
    At each cell face the flux J is built directly from Sigma_P, Sigma_H
    (face-averaged) and E_perp (the component normal to the face is exact;
    the tangential component is the average of the two neighboring
    cell-centered central differences). This is the standard, robust way to
    discretize an anisotropic (Pedersen+Hall) conductivity tensor and does not
    rely on analytically cancelling mixed derivatives, so it stays accurate
    and stable even when Sigma_H >> Sigma_P (Hall-dominated E-region).
    """
    Nx, Ny = grid.Nx, grid.Ny
    dx, dy = grid.dx, grid.dy
    E0x, E0y = E0_full

    Sigma_P = e_charge * n * A_coeff + sigma_ext
    Sigma_H = e_charge * n * Bc_coeff

    ID = np.arange(Nx * Ny).reshape(Nx, Ny)
    periodic = getattr(grid, "periodic_x", False)

    def at(arr, di, dj):
        """Values of `arr` at offset (di,dj) from every active (unknown) point.
        Active points: all interior points; with periodic x, every column."""
        if periodic:
            return np.roll(arr, -di, axis=0)[:, 1 + dj:Ny - 1 + dj]
        return arr[1 + di:Nx - 1 + di, 1 + dj:Ny - 1 + dj]

    def nb(di, dj):
        return at(ID, di, dj)

    id00 = nb(0, 0)
    id_p0, id_m0 = nb(1, 0), nb(-1, 0)
    id_0p, id_0m = nb(0, 1), nb(0, -1)
    id_pp, id_pm = nb(1, 1), nb(1, -1)
    id_mp, id_mm = nb(-1, 1), nb(-1, -1)

    coef = {}   # (di,dj) -> coefficient array (shape of interior points)

    def add(offset, arr):
        coef[offset] = coef.get(offset, 0.0) + arr

    Sc = at(Sigma_P, 0, 0)
    Hc = at(Sigma_H, 0, 0)
    const = np.zeros_like(Sc)  # accumulates the E0-driven constant part (-> moves to RHS)

    # ---------------- x-faces: i+1/2 and i-1/2 (contribute /dx) ----------------
    for sign, sgn_name in [(+1, "p"), (-1, "m")]:
        SPf = 0.5 * (Sc + at(Sigma_P, sign, 0))
        SHf = 0.5 * (Hc + at(Sigma_H, sign, 0))
        # Ex at this x-face: exact one-sided difference
        #   sign=+1 (i+1/2): Ex = E0x - (phi[i+1,j]-phi[i,j])/dx
        #   sign=-1 (i-1/2): Ex = E0x - (phi[i,j]-phi[i-1,j])/dx
        # Ey at this x-face: average of central dphidy at the two flanking cells
        s = sign
        w = s / dx  # overall sign for how this face enters the divergence at (i,j): (F_ip - F_im)/dx
        # Jx_face = SPf*Ex_face + SHf*Ey_face
        # --- Ex_face part ---
        add((0, 0), -w * SPf * (-s / dx))
        add((s, 0), -w * SPf * (s / dx))
        const += w * SPf * E0x
        # --- Ey_face part: 0.5*[central dphidy at (0,0) + central dphidy at (s,0)] ---
        add((0, 1), -w * SHf * 0.5 * (1.0 / (2 * dy)))
        add((0, -1), -w * SHf * 0.5 * (-1.0 / (2 * dy)))
        add((s, 1), -w * SHf * 0.5 * (1.0 / (2 * dy)))
        add((s, -1), -w * SHf * 0.5 * (-1.0 / (2 * dy)))
        const += w * SHf * E0y

    # ---------------- y-faces: j+1/2 and j-1/2 (contribute /dy) ----------------
    for sign, sgn_name in [(+1, "p"), (-1, "m")]:
        SPf = 0.5 * (Sc + at(Sigma_P, 0, sign))
        SHf = 0.5 * (Hc + at(Sigma_H, 0, sign))
        s = sign
        w = s / dy
        # Jy_face = SPf*Ey_face - SHf*Ex_face
        # --- Ey_face part: exact ---
        add((0, 0), -w * SPf * (-s / dy))
        add((0, s), -w * SPf * (s / dy))
        const += w * SPf * E0y
        # --- Ex_face part: average of central dphidx at (0,0) and (0,s) ---
        #     (central dphidx has no (0,0) term: (phi[i+1,j]-phi[i-1,j])/(2dx))
        add((1, 0), +w * SHf * 0.5 * (1.0 / (2 * dx)))
        add((-1, 0), +w * SHf * 0.5 * (-1.0 / (2 * dx)))
        add((1, s), +w * SHf * 0.5 * (1.0 / (2 * dx)))
        add((-1, s), +w * SHf * 0.5 * (-1.0 / (2 * dx)))
        const -= w * SHf * E0x

    ID_c = nb(0, 0)
    rows_list, cols_list, vals_list = [], [], []
    for (di, dj), arr in coef.items():
        rows_list.append(ID_c.ravel())
        cols_list.append(nb(di, dj).ravel())
        vals_list.append(arr.ravel())
    rows = np.concatenate(rows_list)
    cols = np.concatenate(cols_list)
    vals = np.concatenate(vals_list)

    b = np.zeros(Nx * Ny)
    b[ID_c.ravel()] = -const.ravel()

    # ---- boundary rows: Dirichlet phi = 0 (scale matched to interior for conditioning) ----
    diag_scale = np.mean(Sigma_P) * (1.0 / dx**2 + 1.0 / dy**2)
    boundary_mask = np.ones((Nx, Ny), dtype=bool)
    if periodic:
        boundary_mask[:, 1:-1] = False
    else:
        boundary_mask[1:-1, 1:-1] = False
    bnd_ids = ID[boundary_mask]
    rows = np.concatenate([rows, bnd_ids])
    cols = np.concatenate([cols, bnd_ids])
    vals = np.concatenate([vals, np.full(bnd_ids.shape, diag_scale, dtype=float)])

    L = sp.csr_matrix((vals, (rows, cols)), shape=(Nx * Ny, Nx * Ny))
    phi_flat = _solve_reusing_lu(L, b, key=(Nx, Ny, periodic))
    phi = phi_flat.reshape(Nx, Ny)
    return phi, Sigma_P, Sigma_H


# ----------------------------------------------------------------------------
# Linear solver: BiCGSTAB preconditioned with the LU factors of an earlier matrix
# ----------------------------------------------------------------------------
# The density (hence the matrix) changes little from one solve to the next, so
# the exact LU of a recent matrix is an almost perfect preconditioner: BiCGSTAB
# converges in a few iterations, each costing two pairs of triangular solves
# (~1/30 of a factorization each). The factorization is refreshed whenever it
# needs more than SOLVER_MAX_ITS iterations (or fails).
SOLVER_RTOL = 1e-8
SOLVER_MAX_ITS = 8
_lu_cache = {}
solver_stats = {"factorizations": 0, "solves": 0, "iterations": 0}


def _solve_reusing_lu(L, b, key):
    solver_stats["solves"] += 1
    c = _lu_cache.get(key)
    if c is not None:
        lu, x0 = c
        its = [0]

        def count(_):
            its[0] += 1
        x, info = spla.bicgstab(L, b, x0=x0, M=spla.LinearOperator(L.shape, lu.solve, dtype=float),
                                rtol=SOLVER_RTOL, atol=0.0, maxiter=4 * SOLVER_MAX_ITS,
                                callback=count)
        solver_stats["iterations"] += its[0]
        if info == 0:
            if its[0] > SOLVER_MAX_ITS:
                _lu_cache.pop(key)          # refactor next time
            else:
                _lu_cache[key] = (lu, x)
            return x
    lu = spla.splu(L.tocsc())
    solver_stats["factorizations"] += 1
    x = lu.solve(b)
    _lu_cache.clear()
    _lu_cache[key] = (lu, x)
    return x


def efield_from_potential(grid, phi, E0_vec):
    dx, dy = grid.dx, grid.dy
    if getattr(grid, "periodic_x", False):
        dphidx = (np.roll(phi, -1, axis=0) - np.roll(phi, 1, axis=0)) / (2 * dx)
    else:
        dphidx = np.gradient(phi, dx, axis=0)
    dphidy = np.gradient(phi, dy, axis=1)
    Ex = E0_vec[0] - dphidx
    Ey = E0_vec[1] - dphidy
    return Ex, Ey


# ----------------------------------------------------------------------------
# Advection (finite-volume, 2nd-order MUSCL with a minmod limiter) for
# dn/dt + div(n * dv) = 0
# ----------------------------------------------------------------------------
def _minmod(a, b):
    out = np.zeros_like(a)
    same_sign = (a * b) > 0
    out[same_sign] = np.sign(a[same_sign]) * np.minimum(np.abs(a[same_sign]), np.abs(b[same_sign]))
    return out


def advect_step(grid, n, vx, vy, dt, D=0.0):
    """First-order upwind is far too diffusive for tracking a slowly-growing
    instability: its numerical diffusion coefficient (~|v| dx / 2) can easily
    exceed the physical growth rate and damp the mode we are trying to see grow.
    A MUSCL (minmod-limited) linear reconstruction gives 2nd-order accuracy in
    smooth regions (numerical diffusion suppressed by an extra factor ~dx)
    while remaining monotonic (TVD) and unconditionally upwind-stable."""
    dx, dy = grid.dx, grid.dy
    periodic = getattr(grid, "periodic_x", False)

    # ---- x direction ----
    if periodic:
        nE = np.roll(n, -1, axis=0)
        slope_x = _minmod((n - np.roll(n, 1, axis=0)) / dx, (nE - n) / dx)
        nL_x = n + 0.5 * dx * slope_x                       # face i+1/2, all i
        nR_x = nE - 0.5 * dx * np.roll(slope_x, -1, axis=0)
        vx_face = 0.5 * (vx + np.roll(vx, -1, axis=0))
        Fx = np.where(vx_face >= 0, vx_face * nL_x, vx_face * nR_x)
        dndt = -(Fx - np.roll(Fx, 1, axis=0)) / dx
    else:
        dxm = (n[1:-1, :] - n[:-2, :]) / dx
        dxp = (n[2:, :] - n[1:-1, :]) / dx
        slope_x = np.zeros_like(n)
        slope_x[1:-1, :] = _minmod(dxm, dxp)
        # x-faces at i+1/2: left state from cell i, right state from cell i+1
        nL_x = n[:-1, :] + 0.5 * dx * slope_x[:-1, :]
        nR_x = n[1:, :] - 0.5 * dx * slope_x[1:, :]
        vx_face = 0.5 * (vx[:-1, :] + vx[1:, :])
        Fx = np.where(vx_face >= 0, vx_face * nL_x, vx_face * nR_x)
        dndt = np.zeros_like(n)
        dndt[1:-1, :] += -(Fx[1:, :] - Fx[:-1, :]) / dx

    # ---- y direction ----
    dym = (n[:, 1:-1] - n[:, :-2]) / dy
    dyp = (n[:, 2:] - n[:, 1:-1]) / dy
    slope_y = np.zeros_like(n)
    slope_y[:, 1:-1] = _minmod(dym, dyp)
    nL_y = n[:, :-1] + 0.5 * dy * slope_y[:, :-1]
    nR_y = n[:, 1:] - 0.5 * dy * slope_y[:, 1:]
    vy_face = 0.5 * (vy[:, :-1] + vy[:, 1:])
    Fy = np.where(vy_face >= 0, vy_face * nL_y, vy_face * nR_y)
    dndt[:, 1:-1] += -(Fy[:, 1:] - Fy[:, :-1]) / dy

    if D > 0.0:
        lap = (
            (np.roll(n, -1, axis=0) - 2 * n + np.roll(n, 1, axis=0)) / dx**2
            + (np.roll(n, -1, axis=1) - 2 * n + np.roll(n, 1, axis=1)) / dy**2
        )
        dndt += D * lap

    n_new = n + dt * dndt
    # fixed background density at the (non-periodic) domain boundary
    if not periodic:
        n_new[0, :] = n[0, :]
        n_new[-1, :] = n[-1, :]
    n_new[:, 0] = n[:, 0]
    n_new[:, -1] = n[:, -1]
    return n_new


# ----------------------------------------------------------------------------
# Production and recombination:  dn/dt = q - alpha n^2   (exact local solution)
# ----------------------------------------------------------------------------
def chemistry_step(n, q, alpha, dt):
    """Advance dn/dt = q - alpha n^2 exactly over dt (q >= 0 fixed during dt).
    With n_eq = sqrt(q/alpha) and r = sqrt(q alpha):
        n(dt) = n_eq (n + n_eq tanh(r dt)) / (n_eq + n tanh(r dt))
    (-> n / (1 + alpha n dt) for q -> 0)."""
    if alpha <= 0.0:
        return n + q * dt
    q = np.broadcast_to(q, n.shape)
    neq = np.sqrt(q / alpha)
    th = np.tanh(np.sqrt(q * alpha) * dt)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = neq * (n + neq * th) / (neq + n * th)
    no_q = q <= 0.0
    out[no_q] = n[no_q] / (1.0 + alpha * n[no_q] * dt)
    return out


# ----------------------------------------------------------------------------
# Hyperdiffusion (explicit short-wavelength cutoff), implicit:  dn/dt = -D4 lap^2 n
# ----------------------------------------------------------------------------
_hyper_cache = {}


def hyperdiffuse(grid, n, dt, D4):
    """One backward-Euler step of dn/dt = -D4 lap^2 n (zero-flux in y and in
    non-periodic x). Unconditionally stable.

    The 5-point Laplacian with zero-flux (Neumann, cell-mirror) boundaries is
    diagonalized by the DCT-II, and with periodic x by the FFT, so
    (I + dt D4 lap^2)^-1 is applied exactly in spectral space: O(N log N).

    This is a subgrid model, not E-region physics: it sets a cutoff wavelength
    below which GDI cannot grow (see linear_theory.hyperdiffusion_for_cutoff),
    so that the cutoff scale -- rather than the grid -- controls the smallest
    structures and the nonlinear stage can converge with resolution."""
    if D4 <= 0.0:
        return n
    Nx, Ny = grid.Nx, grid.Ny
    periodic = getattr(grid, "periodic_x", False)
    key = (Nx, Ny, grid.dx, grid.dy, periodic, float(dt), float(D4))
    fac = _hyper_cache.get(key)
    if fac is None:
        my = np.arange(Ny)
        ly = -(4.0 / grid.dy**2) * np.sin(np.pi * my / (2 * Ny)) ** 2
        mx = np.arange(Nx)
        if periodic:
            lx = -(4.0 / grid.dx**2) * np.sin(np.pi * mx / Nx) ** 2
        else:
            lx = -(4.0 / grid.dx**2) * np.sin(np.pi * mx / (2 * Nx)) ** 2
        lam = lx[:, None] + ly[None, :]
        fac = 1.0 / (1.0 + dt * D4 * lam**2)
        _hyper_cache.clear()
        _hyper_cache[key] = fac
    if periodic:
        nh = sfft.dct(np.fft.fft(n, axis=0), type=2, axis=1, norm="ortho")
        return np.real(np.fft.ifft(sfft.idct(nh * fac, type=2, axis=1, norm="ortho"), axis=0))
    nh = sfft.dctn(n, type=2, norm="ortho")
    return sfft.idctn(nh * fac, type=2, norm="ortho")


if __name__ == "__main__":
    print_parameter_summary()
