"""
Linear (nonlocal) eigenvalue theory for the model solved by gdi_simulation.py.

Independent check of the 2-D code: for an x-uniform equilibrium density n(y)
we linearise exactly the same model equations

    div[ n (A E + Bc R E) ] = 0                       (current continuity)
    dn/dt + div(n v_i) = 0,   v_i = a_i E + b_i R E  (ion continuity)
    E = E_eq(y) - grad(dphi)

with perturbations ~ exp(i k x + s t), and solve the resulting 1-D eigenvalue
problem in y by finite differences (Dirichlet dphi = dn = 0 at y = +-Ly/2,
matching the 2-D solver). Frame: the lab (neutral) frame.

Equilibrium: Jy = const  ->  Ey(y) = C / (A n(y)), Ex = 0,
with C fixed by  int (Ey - E0y) dy = 0  (phi = 0 on both y boundaries).

Eliminating dphi, the ion-advection derivative terms cancel identically and

    s dn = -i k beta [ Ey dn - n' L^{-1} K dn ] + D (dn'' - k^2 dn)
    L dphi = A [ n k^2 dphi - (n dphi')' ] + i k Bc n' dphi
    K dn   = i k Bc Ey dn + A (Ey dn)'
    beta   = (a_i b_e - b_i a_e) / A          (~ -1/(B (1+psi)))

Local (WKB, kL >> 1) limit with g = n'/(n k):
    s = -i k beta Ey * A / (A + i Bc g)
    gamma = -k beta Ey A Bc g / (A^2 + Bc^2 g^2)
-> growth requires Ey * n' < 0 ... with Ey < 0 (southward): n' < 0, i.e. the
NORTH edge of an enhancement (density decreasing northward) is unstable and the
south edge is damped by the same amount.

Rigid motion of a large patch: for a circular step patch (density ratio r) the
internal field is E_in = 2 E0 / (1 + r) and the patch translates rigidly with
U = beta R E_in   (east at ~ v_ExB(E_in)/(1+psi)), NOT with the electron ExB
velocity of the background field.
"""

import numpy as np
import scipy.linalg as sla

import gdi_simulation as gdi

A = gdi.A_coeff
Bc = gdi.Bc_coeff
beta = (gdi.a_i * gdi.b_e - gdi.b_i * gdi.a_e) / A


def equilibrium_Ey(y, n, E0y, s_ext=0.0):
    """Ey(y) = C/(A n + s_ext) with int(Ey - E0y) dy = 0 over [y0, y1]."""
    inv = 1.0 / (A * n + s_ext)
    C = E0y * (y[-1] - y[0]) / np.trapezoid(inv, y)
    return C * inv


def growth_spectrum(y, n, dndy, k, E0y=gdi.E0_vec[1], D=0.0, D4=0.0, s_ext=0.0, Ey=None,
                    alpha=0.0):
    """Return eigenvalues s (lab frame, exp(ikx+st)) and eigenvectors (dn on the
    interior grid) for wavenumber k. y must be uniform.

    D     : 2nd-order diffusion coefficient [m^2/s]
    D4    : hyperdiffusion coefficient [m^4/s] (term -D4 lap^2 n)
    Ey    : equilibrium Ey on y (optional). Pass it to solve on a sub-window
            of a larger domain (e.g. around one edge), with Ey computed by
            equilibrium_Ey on the full domain.
    s_ext : external Pedersen conductivity divided by e (sigma_ext/e), i.e.
            Sigma_P = e (A n + s_ext). With s_ext != 0 the ion/current derivative
            terms no longer cancel completely:
              s dn = -i k beta Ey dn + i k beta n' L^-1 K dn
                     - (a_i/A) s_ext (k^2 - d^2/dy^2) L^-1 K dn + diffusion
    alpha : recombination coefficient [m^3/s]. The equilibrium n(y) is then
            maintained by a production q(y) = alpha n^2 that is fixed in the
            frame of the (x-uniform) source; the perturbation is damped at the
            local rate 2 alpha n(y):  s dn = ... - 2 alpha n dn.
    """
    dy = y[1] - y[0]
    if Ey is None:
        Ey = equilibrium_Ey(y, n, E0y, s_ext)
    m = len(y) - 2                      # interior unknowns
    ni, npi, Eyi = n[1:-1], dndy[1:-1], Ey[1:-1]
    sig = A * n + s_ext
    sh = 0.5 * (sig[1:] + sig[:-1])    # at half points j+1/2, length N-1

    # L = [sig k^2 - d/dy sig d/dy] + i k Bc n'
    main = sig[1:-1] * k**2 + (sh[1:] + sh[:-1]) / dy**2 + 1j * k * Bc * npi
    off_up = -sh[1:-1] / dy**2
    L = np.diag(main.astype(complex)) + np.diag(off_up, 1) + np.diag(off_up, -1)

    # K = i k Bc Ey + A d/dy (Ey .)   (central difference)
    K = np.diag((1j * k * Bc * Eyi).astype(complex))
    K += np.diag(A * Eyi[1:] / (2 * dy), 1) - np.diag(A * Eyi[:-1] / (2 * dy), -1)

    lap = (np.diag(np.full(m, -2.0)) + np.diag(np.ones(m - 1), 1)
           + np.diag(np.ones(m - 1), -1)) / dy**2 - k**2 * np.eye(m)   # d^2/dy^2 - k^2

    LinvK = np.linalg.solve(L, K)
    M = -1j * k * beta * (np.diag(Eyi) - npi[:, None] * LinvK)
    if s_ext != 0.0:
        M = M + (gdi.a_i / A) * s_ext * (lap @ LinvK)
    if D > 0:
        M = M + D * lap
    if D4 > 0:
        M = M - D4 * (lap @ lap)
    if alpha > 0:
        M = M - np.diag(2.0 * alpha * ni)
    s, vec = sla.eig(M)
    return s, vec, Ey


def most_unstable(y, n, dndy, k, **kw):
    s, vec, Ey = growth_spectrum(y, n, dndy, k, **kw)
    i = np.argmax(s.real)
    return s[i], vec[:, i], Ey


def hyperdiffusion_for_cutoff(y, n, dndy, lambda_cut, D=0.0, s_ext=0.0, Ey=None, tol=1e-3,
                              alpha=0.0):
    """Hyperdiffusion coefficient D4 [m^4/s] that makes the most unstable linear
    mode at wavelength lambda_cut exactly marginal (gamma = 0) for the given
    equilibrium. Shorter wavelengths are then damped (~k^4) and wavelengths
    well above lambda_cut are barely affected (~(lambda_cut/lambda)^4)."""
    k = 2 * np.pi / lambda_cut
    kw = dict(D=D, s_ext=s_ext, Ey=Ey, alpha=alpha)
    g0 = most_unstable(y, n, dndy, k, **kw)[0].real
    if g0 <= 0:
        return 0.0
    lo, hi = 0.0, 4 * g0 / k**4          # gamma(hi) < 0 since y-structure adds damping
    while most_unstable(y, n, dndy, k, D4=hi, **kw)[0].real > 0:
        hi *= 2
    while hi - lo > tol * hi:
        mid = 0.5 * (lo + hi)
        if most_unstable(y, n, dndy, k, D4=mid, **kw)[0].real > 0:
            lo = mid
        else:
            hi = mid
    return hi


def edge_window(n0, dn, w, half, Ly, lo=None, hi=None, dy=50.0, s_ext=0.0):
    """Slab profile restricted to a window around the NORTH edge, with the
    equilibrium Ey taken from the full domain [-Ly/2, Ly/2].
    Default window: [half - min(30 km, half), half + 30 km] (i.e. never
    reaching into the south half of a narrow slab)."""
    if lo is None:
        lo = half - min(30e3, half)
    if hi is None:
        hi = half + 30e3
    yf = np.linspace(-Ly / 2, Ly / 2, 20001)
    nf, _ = slab_profile(yf, n0, dn, w, half)
    Eyf = equilibrium_Ey(yf, nf, gdi.E0_vec[1], s_ext)
    y = np.arange(lo, hi + dy / 2, dy)
    n, dndy = slab_profile(y, n0, dn, w, half)
    return y, n, dndy, np.interp(y, yf, Eyf)


def local_growth(n, dndy, k, Ey):
    g = dndy / (n * k)
    return -1j * k * beta * Ey * A / (A + 1j * Bc * g)


# ---------------------------------------------------------------------------
# Equilibrium profiles (same tanh shapes as run_gdi.initial_density)
# ---------------------------------------------------------------------------
def step_profile(y, n0, dn, w, y_edge=0.0, side="north"):
    """'north': dense to the south, n decreasing northward across y_edge
    (the north edge of a patch). 'south': the mirror image."""
    sgn = -1.0 if side == "north" else 1.0
    t = np.tanh((y - y_edge) / w)
    n = n0 + dn * 0.5 * (1 + sgn * t)
    dndy = dn * 0.5 * sgn / (w * np.cosh((y - y_edge) / w) ** 2)
    return n, dndy


def slab_profile(y, n0, dn, w, half):
    f = 0.5 * (np.tanh((y + half) / w) - np.tanh((y - half) / w))
    df = 0.5 * (1 / np.cosh((y + half) / w) ** 2 - 1 / np.cosh((y - half) / w) ** 2) / w
    return n0 + dn * f, dn * df


if __name__ == "__main__":
    n0, dn, w = 2.0e10, 8.0e10, 5.0e3
    print(f"beta = {beta:.4e}  -> rigid drift speed for E=E0: {beta*gdi.E0_vec[1]:.1f} m/s east")
    for Ny in (801, 1601):
        y = np.linspace(-180e3, 180e3, Ny)
        for side in ("north", "south"):
            n, dndy = step_profile(y, n0, dn, w, side=side)
            for lam in (5e3, 10e3, 20e3):
                k = 2 * np.pi / lam
                s, _, Ey = most_unstable(y, n, dndy, k)
                print(f"Ny={Ny} {side:5s} step  lambda={lam/1e3:4.0f} km: "
                      f"gamma={s.real:+.3e} 1/s  omega={s.imag:+.3e}  v_ph={-s.imag/k:+.1f} m/s")
