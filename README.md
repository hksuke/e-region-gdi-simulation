# E-region GDI simulation

A 2-D electrostatic fluid simulation of the **gradient-drift instability (GDI)** in
the ionospheric E-region (~100 km altitude), demonstrating how a small ripple on
the north/south boundary of a density-enhanced patch amplifies (or decays)
depending on which edge it sits on.

<p align="center">
  <img src="results/gdi_evolution.gif" width="640" alt="GDI evolution animation">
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

advanced with a 2nd-order MUSCL (minmod-limited) finite-volume scheme. The
simulation runs in the frame co-moving with the *uniform* background ion
drift `v_i0 = M_i E0` (a pure Galilean shift), so only the polarization-driven
perturbation velocity actually moves material in the simulation grid — this
keeps the density patch centered without changing the physics.

The patch's actual bulk motion in the lab frame is the **electron `E×B`
drift** (~200 m/s eastward) — for the figures/animation this is added back on
top as a rigid translation (`make_figures.py`), following the standard
decomposition of *bulk `E×B` convection* + *relative-drift gradient-drift
growth*. (Directly advecting the density with the electron velocity is
mathematically equivalent in the continuum — both species' continuity
equations agree exactly given `∇·J = 0` — but was found to need
impractically fine grid resolution: `E×B` speeds are ~10-30× the ion
Pedersen speed, so the numerical truncation error scales up with it and
swamps the much smaller north/south growth-rate asymmetry we're trying to
resolve.)

## Setup

A 100 km (north-south) × 200 km (east-west) density-enhanced patch (smoothed
tanh edges) is initialized with a small sinusoidal ripple (1 km amplitude,
10 km wavelength) on **both** the north and south boundary, with the same
amplitude. The simulation is then run self-consistently to see which edge
amplifies and which decays.

## Results

- **North edge**: amplifies exponentially (`γ_N ≈ 7.9×10⁻³ s⁻¹`,
  e-folding time ≈ 126 s) and develops turbulent plume/finger structure —
  classic gradient-drift instability behavior.
- **South edge**: grows markedly slower in the linear phase
  (`γ_S ≈ 4.3×10⁻³ s⁻¹`, e-folding time ≈ 232 s — about half the north rate)
  and stays smooth; a control experiment with a single isolated density step
  (no opposite edge, no patch corners) confirms only the north-type
  configuration is linearly unstable. In the later, strongly nonlinear stage
  the south edge does show its own RMS growth (see `fig2_growth.png`), but
  this reflects wave/mixing activity radiated from the north-edge instability
  rather than an independent linear instability at the south edge.

| ![Density snapshots](results/fig1_snapshots.png) |
|:--:|
| Density evolution: north-edge plumes vs. the smoother south edge, patch drifting east with `E×B`. |

| ![Growth curves](results/fig2_growth.png) |
|:--:|
| RMS edge displacement vs. time — early exponential phase (left) and full nonlinear evolution (right). |

## Files

| File | Purpose |
|---|---|
| `gdi_simulation.py` | Core physics: plasma parameters, mobility tensors, the potential solver, and the MUSCL advection scheme. |
| `run_gdi.py` | Simulation driver: initial condition, time-stepping loop, edge-growth diagnostics. |
| `make_final_results.py` | Runs a production simulation and pickles the result to `results/`. |
| `make_figures.py` | Loads the pickle and produces the snapshot panel, growth-rate plot, and animation in `results/`. |

## Running it

```bash
pip install -r requirements.txt
python make_final_results.py   # ~5-10 min; writes results/gdi_final_result.pkl
python make_figures.py         # writes results/fig1_snapshots.png, fig2_growth.png, gdi_evolution.gif
```

All physical parameters (E0, B0, collision frequencies, patch size, ripple
wavelength/amplitude, grid resolution, diffusion coefficient) are adjustable
at the top of `gdi_simulation.py` / as arguments to `run_gdi.run(...)`.

## Caveats

This is a first-look, single-layer (thin shell) 2-D model: no field-aligned
structure, no chemistry/recombination, representative (not
event-specific) E-region collision frequencies, and the late-time nonlinear
stage has not been validated against a resolution study — treat the
turbulent/mixing morphology at large amplitude qualitatively rather than
quantitatively.
