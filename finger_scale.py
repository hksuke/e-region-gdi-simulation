"""
What sets the finger scale? x-periodic strip through the source-driven slab
(source moving east at V; x-uniform source with a broadband edge ripple),
lab frame. Saves the x-power spectrum of the density in a band north of the
north edge vs time, the mean profile, and the linear-theory growth spectrum.

usage:
  python finger_scale.py run out.npz [key=value ...]
      keys: dx_km lc_km (0=none) w_km alpha Lx_km Ly_km T lmin_km lmax_km amp V
  python finger_scale.py summary f1.npz f2.npz ...
"""
import sys
import numpy as np

import run_gdi
import linear_theory as lt

DEF = dict(dx_km=0.375, lc_km=3.0, w_km=5.0, alpha=1e-13, Lx_km=60.0, Ly_km=240.0,
           T=1200.0, lmin_km=3.0, lmax_km=40.0, amp=200.0, V=200.0, half_km=50.0)
BAND = (2e3, 20e3)          # band north of the nominal north edge [m]


def band_spectrum(g, n, n0, dn, half):
    band = (g.y > half + BAND[0]) & (g.y < half + BAND[1])
    d = (n[:, band] - n[:, band].mean(axis=0)) / dn
    P = np.mean(np.abs(np.fft.rfft(d, axis=0) / g.Nx) ** 2, axis=1)
    return P


def linear_spectrum(p, D4, lams):
    y, n, dndy, Ey = lt.edge_window(2e10, 8e10, p["w_km"] * 1e3, p["half_km"] * 1e3,
                                    p["Ly_km"] * 1e3, dy=100.0)
    return np.array([lt.most_unstable(y, n, dndy, 2 * np.pi / l, D=6.0, D4=D4, Ey=Ey,
                                      alpha=p["alpha"])[0].real for l in lams])


def run(out, **kw):
    p = dict(DEF); p.update({k: float(v) for k, v in kw.items()})
    dx = p["dx_km"] * 1e3
    Lx, Ly = p["Lx_km"] * 1e3, p["Ly_km"] * 1e3
    r = run_gdi.run(Nx=int(round(Lx / dx)), Ny=int(round(Ly / dx)) + 1, Lx=Lx, Ly=Ly,
                    total_time=p["T"], snapshot_dt=25.0, D_diff=6.0, dt_max=2.0,
                    patch_half_x=1e12, patch_half_y=p["half_km"] * 1e3, periodic_x=True,
                    edge_width=p["w_km"] * 1e3, frame="lab", alpha_rec=p["alpha"],
                    source_velocity=(p["V"], 0.0), source_ripple_amp=p["amp"],
                    source_ripple_lmin=p["lmin_km"] * 1e3, source_ripple_lmax=p["lmax_km"] * 1e3,
                    lambda_cut=p["lc_km"] * 1e3 if p["lc_km"] > 0 else None, verbose=False)
    g = r["grid"]
    ts = np.array([s[0] for s in r["snapshots"]])
    spec = np.array([band_spectrum(g, s[1], r["n0"], r["dn"], r["patch_half_y"])
                     for s in r["snapshots"]])
    prof = np.array([(s[1].mean(axis=0) - r["n0"]) / r["dn"] for s in r["snapshots"]])
    lams = np.array([2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 30]) * 1e3
    glin = linear_spectrum(p, r["D4"], lams)
    np.savez(out, ts=ts, spec=spec, prof=prof, y=g.y, Lx=Lx, D4=r["D4"], lams=lams,
             glin=glin, nlast=r["snapshots"][-1][1], x=g.x, **{"p_" + k: v for k, v in p.items()})


def summarize(f):
    d = np.load(f)
    Lx = float(d["Lx"]); ts = d["ts"]; spec = d["spec"]
    m = np.arange(spec.shape[1]); lam = np.where(m > 0, Lx / np.maximum(m, 1), np.inf)
    def stats(P):
        P = P.copy(); P[0] = 0
        lpk = lam[np.argmax(P)]
        lc = 1.0 / (np.sum(P / lam) / np.sum(P))     # power-weighted mean wavenumber -> lambda
        return lpk, lc, np.sqrt(P.sum())
    early = spec[(ts >= 50) & (ts <= 150)].mean(0)
    late = spec[ts >= 0.5 * ts[-1]].mean(0)
    e, l = stats(early), stats(late)
    glin, lams = d["glin"], d["lams"]
    lin_pk = lams[np.argmax(glin)] / 1e3
    tag = " ".join(f"{k[2:]}={float(d[k]):g}" for k in d.files if k.startswith("p_")
                   and k[2:] in ("dx_km", "lc_km", "w_km", "alpha", "lmin_km", "amp", "V"))
    print(f"{tag:70s} | lin peak {lin_pk:4.1f} km (g={glin.max():.3f}) | "
          f"t=50-150: peak {e[0]/1e3:5.1f} mean {e[1]/1e3:5.1f} rms {e[2]:.3f} | "
          f"late: peak {l[0]/1e3:5.1f} mean {l[1]/1e3:5.1f} rms {l[2]:.3f}")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], **dict(a.split("=") for a in sys.argv[3:]))
    else:
        for f in sys.argv[2:]:
            summarize(f)
