# E-region GDI simulation

A 2-D electrostatic fluid simulation of the **gradient-drift instability (GDI)** in
the ionospheric E-region (~100 km altitude), demonstrating how a small ripple on
the north/south boundary of a density-enhanced patch amplifies (or decays)
depending on which edge it sits on.

<p align="center">
  <img src="results/gdi_evolution.gif" width="560" alt="GDI evolution animation">
</p>

## Physics setup

Local Cartesian frame: `x` = east, `y` = north, `z` = up.

- **B** is taken vertical and downward, `B = (0, 0, -B0)` — appropriate for the
  high-latitude/auroral E-region where the field is nearly vertical (a "thin
  shell" single-layer approximation; no field-aligned structure).
- The background electric field points south, `E0 = (0, -E0y, 0)`.
- At E-region altitudes **electrons are strongly magnetized**
  (`Ω_e / ν_en ≈ 90`) and drift essentially at the `E×B` velocity (eastward,
  ~200 m/s for `E0 = 10 mV/m`, `B0 = 50000 nT`), while **ions are only weakly
  magnetized** (`Ω_i / ν_in ≈ 0.05`) and drift close to the collision-dominated
  mobility limit, mostly along `E` (southward, ~20 m/s). The resulting Hall
  current (carried by the electrons) is westward, consistent with this
  geometry.

### Governing equations

For each species `s` (ion/electron) the steady, linearized perpendicular
momentum equation gives a constant 2×2 mobility tensor
`M_s = a_s I + b_s R` (`R = [[0,1],[-1,0]]`), so that `v_s = M_s · E_perp`.
The current density is

```
J = e n (v_i - v_e) = Σ_P E_perp + Σ_H (R E_perp)
Σ_P(x,y) = e n(x,y) (a_i - a_e)     Pedersen conductivity
Σ_H(x,y) = e n(x,y) (b_i - b_e)     Hall conductivity
```

Current continuity `∇·J = 0` (with `E_perp = E0 - ∇φ`) is solved for the
polarization potential `φ(x,y)` on a face-centered, flux-conservative finite
volume discretization (needed because `Σ_H` typically **dominates** `Σ_P` in
the E-region, making the equation strongly convection-like — a naive
central-difference/analytically-reduced scheme is numerically unstable here).

Density evolves under continuity, advected by the **ion** velocity response to
the self-consistent field:

```
∂n/∂t + ∇·(n v_i) = 0,      v_i = M_i (E0 - ∇φ)
```

advanced with a 2nd-order MUSCL (minmod-limited) finite-volume scheme and
SSP-RK2 (Heun) time stepping, re-solving `φ` at each stage. (Forward Euler is
unstable for these propagating modes — see `NOTE.md` §10.3.) The simulation runs
in the **lab (neutral rest) frame**.

### Bulk motion of the patch

In this thin-layer model the patch does **not** drift with the background
electron `E×B` velocity (~200 m/s). Because `Σ_H/Σ_P ≈ 15`, the dense patch
polarizes and shields almost all of `E0` from its interior (`|E_in| ≈ 3 %` of
`E0`; analytic for a circular patch, confirmed numerically), and a density
structure moves at `U = β R E ≈ v_E×B(E_local)/(1+ψ)`. The patch therefore
moves only a few m/s (mostly northward). Whether a real E-region patch
`E×B`-drifts depends on field-line coupling to the F region / magnetosphere
shorting out this polarization, which is outside a 2-D single-layer model.
(Earlier versions added a rigid `v_E×B t` shift in the figures; that was
inconsistent with the model and has been removed.)

An optional uniform **external Pedersen conductance** (`run(ext_ratio=...)`,
in units of the background E-layer Pedersen conductivity) represents the F
region / magnetosphere coupled along field lines. It shorts out the
polarization and weakens GDI (growth almost vanishes for `ext_ratio ≳ 20`), but
it does **not** make the patch `E×B`-drift: with strong shorting the density,
which follows ion continuity, moves with the background ion drift (~11 m/s
south).

### Patch maintained by a moving precipitation source

A patch made by auroral precipitation is not a free-floating plasma cloud. Its
ionization source (precipitating electrons scattered by magnetospheric waves)
convects with the magnetospheric `E×B` drift, while the E-region plasma itself
stays collision-bound to the ions. `run(alpha_rec=..., source_velocity=...)`
adds production and recombination:

```
∂n/∂t + ∇·(n v_i) = q(x - V t, y) - α n²,     q = α n_src²
```

`n_src` is the patch shape (plus background), so that the patch is in local
chemical equilibrium; `V` defaults to `v_E×B` of `E0` (200 m/s east). The
density **pattern** then moves with `V`, although the plasma moves with the
ions: it is created at the leading (east) edge, flows west through the patch in
the source frame and recombines behind it (`frame="source"` keeps the patch in
the domain). Two consequences for GDI:

- recombination damps perturbations at `2αn`: for `α ≈ 2-3×10⁻¹³ m³/s`
  (100-110 km) growth at λ ≳ 10 km is suppressed and only a few-km scales grow;
- each plasma element spends only `L_x/V` (~1000 s for a 200 km patch) inside the
  source, which limits how much it can grow (convective amplification).

Any initial ripple is erased in `~1/(αn)`, so structure must be seeded in the
source (`source_ripple_amp`, a broadband ripple on the source edges). See
`run_source.py`, `analyze_source.py` and `NOTE.md` §12.

### Short-wavelength cutoff (subgrid model)

`run(lambda_cut=...)` adds an implicit hyperdiffusion `-D4 ∇⁴n`. `D4` is set
from linear theory so that GDI is exactly marginal at `λ_c`: shorter scales
are damped, and growth at `λ ≫ λ_c` is barely changed (−3 % at 10 km for
`λ_c = 2 km`). With it, the nonlinear stage converges with resolution
(`convergence_test.py`); without it, grid-scale structure keeps growing as the
grid is refined. Resolve `λ_c` with at least about 8 cells.

## Setup

A 20 km (north-south) × 40 km (east-west) density-enhanced patch (smoothed
tanh edges, 5 km wide) is initialized with a small sinusoidal ripple (1 km
amplitude, 10 km wavelength) on **both** the north and south boundary, with
the same amplitude. The simulation is then run self-consistently to see which
edge amplifies and which decays.

## Results

Production run (`make_final_results.py`): 200 × 160 km domain, dx = 0.375 km,
explicit cutoff `λ_c` = 3 km, lab frame, SSP-RK2, dt = 2 s, 2200 s.

- **North edge**: GDI fingers grow out of the low-density skirt north of the
  patch from t ≈ 100 s on. They are swept east and north, and by t ≈ 1000 s
  the north side of the patch has broken up. The patch body erodes and drifts
  north at a few m/s.
- **South edge**: the ripple decays (1 km → 0.2 km by 600 s) and the edge stays
  smooth. It is linearly stable.
- **Growth-rate caveat**: the seeded-mode amplitude `|A_k|` barely grows in
  the first ~300 s (panel a). This is explained by three effects together
  (`finite_patch.py`, `NOTE.md` §14):
  - Hall polarization at the patch ends weakens the driving field at the north
    edge. A 40 km patch grows at about half the x-infinite-slab rate, even in
    the linear regime.
  - The hyperdiffusion of `λ_c = 3 km` subtracts ~5.5×10⁻³ s⁻¹ at λ = 10 km.
  - The 1 km seed (edge width 5 km) is already nonlinear.

  The dotted slab-theory line in panel (a) is therefore only an upper bound.

| ![Finite patch](results/finite/fig_finite.png) |
|:--:|
| Linear growth (10 m seed, no cutoff) vs. patch length: finite patches grow slower than the slab because of Hall polarization at their ends; slab theory using the patch's own `Ey(y)` reproduces the trend. |

| ![Density snapshots](results/fig1_snapshots.png) |
|:--:|
| Density evolution in the lab frame (black: low, white: high density): fingers grow from the north edge; the south edge stays smooth. Animation: `results/gdi_evolution.mp4` / `.gif`. |

| ![Growth curves](results/fig2_growth.png) |
|:--:|
| (a) seeded-mode amplitude of the 0.5 contour, (b) total edge roughness, (c) bulk edge motion (shaded: 0.5 contour broken up). |

### Source-driven patch (moving precipitation source + recombination)

`run_source.py` (defaults: the same 40 × 20 km patch, dx = 0.375 km,
`λ_c` = 3 km, 160 × 120 km domain, source frame, source moving east at
200 m/s, t = 1200 s):

- The plasma patch is longer than the source: plasma created under the
  source survives for `~1/(αn)` (100–500 s for `α = 10⁻¹³`) while the source moves
  on, leaving a wake that extends tens of km to the west.
- GDI fingers grow on the north side of the patch and its wake for both
  `α = 1×10⁻¹³` and `2.5×10⁻¹³ m³/s`; the south side stays smooth.
- Animations: `results/source40/anim_a*.mp4` / `.gif`.

| ![North edge, source-driven](results/source40/fig_source_zoom.png) |
|:--:|
| North edge of the source-driven patch at t = 1200 s (source frame). |

### What sets the finger scale

`finger_scale.py` runs an x-periodic strip through the north edge. The
finger wavelength is set mainly by the **cutoff**: it is about 2–3 `λ_c`
(`λ_c` = 1, 1.5, 2, 3, 5 km → 1.9, 4.5, 6.0, 8.9, 12.1 km). Recombination
shortens it somewhat (`α` = 0 → 5×10⁻¹³: 10.3 → 5.5 km at `λ_c` = 3 km). It is
nearly independent of resolution at fixed `λ_c`, of the edge width, of the
seed spectrum and amplitude, and of the source speed. Linear growth keeps
increasing toward short wavelengths down to sub-km scales, so this model has
no physical scale selection between the ambipolar-diffusion scale (~100 m)
and `λ_c`. The finger scale in these runs is therefore a property of the
subgrid cutoff, not a physical prediction (`NOTE.md` §13).

## Files

| File | Purpose |
|---|---|
| `gdi_simulation.py` | Core physics: plasma parameters, mobility tensors, the potential solver, and the MUSCL advection scheme. |
| `run_gdi.py` | Simulation driver: initial condition, time-stepping loop, edge-growth diagnostics. |
| `make_final_results.py` | Runs a production simulation and pickles the result to `results/`. |
| `make_figures.py` | Loads the pickle and produces the snapshot panel, growth-rate plot, and animation in `results/`. |
| `linear_theory.py` | Nonlocal linear eigenvalue / initial-value solver for exactly the same model equations (x-uniform equilibrium). |
| `verify_linear.py` | Linear-regime test of the 2-D code (x-periodic slab) against `linear_theory.py`. |
| `convergence_test.py` | Nonlinear-stage resolution convergence test with/without the short-wavelength cutoff. |
| `run_source.py` | Patch maintained by an `E×B`-convecting precipitation source with recombination (source frame). |
| `analyze_source.py` | Snapshots, edge-displacement-vs-x diagnostics and animations for `run_source.py` output. |
| `finite_patch.py` / `plot_finite.py` | Linear growth of finite-length patches vs. the x-infinite slab (Hall polarization at the patch ends). |
| `finger_scale.py` | Parameter scan (x-periodic strip) of the finger scale vs cutoff, recombination, edge width, seed and resolution. |

## Running it

```bash
pip install -r requirements.txt
python make_final_results.py   # ~1 h; writes results/gdi_final_result.pkl
python make_figures.py         # writes results/fig1_snapshots.png, fig2_growth.png, gdi_evolution.mp4/.gif
```

All physical parameters (E0, B0, collision frequencies, patch size, ripple
wavelength/amplitude, grid resolution, diffusion coefficient) are adjustable
at the top of `gdi_simulation.py` / as arguments to `run_gdi.run(...)`.

## Caveats

This is a first-look, single-layer (thin shell) 2-D model: no field-aligned
structure, chemistry only as a single effective recombination coefficient
(optional), and representative (not event-specific)
E-region collision frequencies. In this model the GDI growth rate levels off at
~0.1 s⁻¹ for λ ≲ 3 km and has no physical short-wavelength cutoff at resolvable
scales: the physical (ambipolar) cutoff is ~100 m. Use `lambda_cut` (a subgrid
model) for nonlinear runs. The production run uses `λ_c` = 3 km, and the
finger scale it produces is set by that cutoff. See `NOTE.md` §10–11.
