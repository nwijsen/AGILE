# shock_wave_pilot: a fast wave into the shock, at three angles

A pilot of the shock–wave interaction study, not part of any test suite. A
fast wave (ε = `wave_amp` = 0.01) runs into the θ_Bn = 45°, M_A = 3 shock
(solar wind at 1 AU) of [`shock_wall`](../shock_wall/README.md), and of
[`shock_frame`](../shock_frame/README.md) with `shock_speed = -u2`. Each run
is compared with the linear theory of `../shock_wall/shock_waves.py`.

| | |
|---|---|
| angles of incidence | 53.13° (k/2π = (6, 8), the wave of the `wave_fast` tests), 75°, and θ_c = 79.36°, above which the transmitted fast wave is evanescent |
| setups | `wall_*`: shock_wall; `frame_*`: shock_frame with `shock_speed = -u2`, the downstream at rest along x |
| scheme | `hlld_blend`; `wall_a75_hlld` and `wall_ac_hlld` use plain `hlld` |
| amplitude | ε = 0.01; `wall_ac_hlld_blend_e00025` uses 0.0025 |
| grid | 64 cells per incident wavelength (λ = 0.1), one wavelength of k_y across y, 4 cells in z |
| length | t = 0.4, or 1 at θ_c; snapshots every 0.025 |

## Run

With `AGILE_DIR` set and the venv active:

```bash
./run_pilot.sh                       # build both cases, write the par files, run all nine
./run_pilot.sh wall_a75_hlld_blend   # or only some
./make_results.sh                    # analyse them: results.txt and the figures
```

Everything goes to `../output/shock_wave_pilot/` (`OUTDIR`), one directory
per run. A run takes 10 to 55 minutes on 4 cores, all nine about 4.5 hours.

- `make_pars.py` writes the par files; θ_c comes from the theory.
- `analyse.py <run>` compares a run with the switch-on and the steady
  theory, snapshot by snapshot. It measures the ripple with three shock
  locators, fits the transmitted waves family by family and records ∇·B.
  It writes `summary.txt` and `analysis.npz`.
- `compare.py <run A> <run B>` compares two runs: the wall against
  shock_frame, or `hlld_blend` against `hlld`.
- `fig.py` draws `ripple.png`, `transmitted.png`, `field.png` and
  `divb.png`.
- `harmonics.py` follows the second harmonic through the θ_c runs and
  the controls (below).

The amplitude scan at θ_c (`SCAN` in `make_pars.py`: ε = 0.02 to 0.001,
each run as long as its trapped wave needs to break, in a box long enough
for that) and the ε = 0.01 run at 128 cells per wavelength:

```bash
STREAMS=2 NP=3 ./run_pilot.sh --scan          # two at a time: about 6 h on 6 cores
NP=6 ./run_pilot.sh wall_ac_hlld_blend_n128   # about 4 h
python harmonics.py $(python make_pars.py --scan --list) wall_ac_hlld_blend_n128
```

## What it showed

- The wave fills the upstream at t = 0, so the flat shock is hit
  everywhere at once. The runs follow the response to that
  (`shock_waves.SwitchOn`) in both setups, which agree with each other to
  1–3%. At 53° and 75° the ripple matches it to 3%, and the fast and
  entropy waves to 5%. The steady theory is reached only after t ≈ 6 at
  75°, and never at θ_c.
- `hlld_blend` and `hlld` agree: the ripple to about 1%, the transmitted
  field to 1% at 75° and 3% at θ_c.
- At θ_c the transmitted fast wave stays at the shock and keeps growing.
  At ε = 0.01 it breaks from t ≈ 0.4 on and caps the ripple, at 0.65 of
  the linear theory by t = 1 (below). At ε = 0.0025 the run follows the
  theory to t = 1.
- The backward slow wave has 15–20 cells per wavelength and arrives at
  0.74–0.86 of the theory, which is the resolution.
- |∇·B|Δx/|B| at the shock stays below 1.4e-3 at 53° and 75°, and below
  8.7e-3 at θ_c, at 0.1–0.27 of the field gradients there. The wall adds
  up to 1e-3 of its own; shock_frame's sponge layer adds none.

## What caps the ripple at θ_c

`harmonics.py` reads the snapshots of the θ_c runs and the controls and
writes `harmonics.txt` and `harmonics.png` to `OUTDIR`, and for the
amplitude scan `harmonics_scan.png` and `harmonics_breaking.png`:

```bash
python harmonics.py            # analyse the eight runs (about 6 minutes), then report
python harmonics.py --replot   # the report from the caches, <run>/harmonics.npz
```

Per snapshot it measures the incident harmonics k₁, 2k₁, 3k₁ arriving at
the shock, the ripple at k_y and 2k_y, and the downstream field at k_t and
2k_t. It sets them against the linear theory driven by the measured
arrival: switch-on responses superposed over A₁(t), and over A₂(t) as an
incident wave 2k₁, which meets the shock at its own critical angle. That
response is damped as the scheme damps 32 cells per wavelength
(`SwitchOn(nu=...)`, ν = 0 to 0.55). The candidates: (A) the trapped
transmitted wave breaks, (B) the incident wave steepens on its way in, (C)
an O(ε²) frequency shift detunes the cusp.

- The pilot's locator takes the upstream density from the linear wave and
  the downstream one from the linear theory. That puts a 2k_y ripple of
  0.005–0.01 cells into every run and flatters the ε = 0.01 θ_c ripple.
  `harmonics.py` rebuilds the upstream from the run's own harmonics and
  fits the theory's downstream to the run. Over t ≥ 0.5 the θ_c ripple is
  then 0.71 of the switch-on theory at ε = 0.01 (analyse.py: 0.80) and
  0.96 at 0.0025.
- (B): the incident wave arrives as the scheme's own simple wave at its
  age, to 0.004 in |A₁| and 4% in |A₂| (wave_damping's run). Its
  fundamental dips to 0.934 at t = 0.5 and recovers, as later arrivals are
  younger, which lowers the driven theory by 3%. The ratio of the
  ε = 0.01 run's ratio to the 0.0025 run's (the scheme cancels) goes from
  0.75 to 0.77 (0.79 to 0.81 and 0.82 to 0.84 with other locators): (B)
  is 7–14% of the shortfall, and 15–24% of the ripple is still missing.
- (A): the trapped wave at the front grows to 1.7ε by t = 0.5 and stops at
  1.8ε, while the driven theory reaches 2.6ε by t = 1. Its own steepening,
  σ_tr = ∫|A_tr| dt / (0.01 · 0.452), reaches 1 at t = 0.42, and the
  ripple and the downstream field leave the theory from t ≈ 0.33 in all
  three ε = 0.01 runs, hlld and hlld_blend alike. Until it breaks, the
  harmonic it makes at the shock follows a free plane wave's B₂/B₁(σ_tr)
  at 0.5–0.8 of it and scales as ε² (×14–17 from 0.0025 to 0.01); then it
  saturates. Up to t ≈ 0.6 it makes the 2k_y ripple 2–3 times what the
  incident harmonic drives.
- (C): the ripple lags the driven theory by a phase that grows to 11° at
  t = 1 (ε = 0.01 against 0.0025), and the mean shock position does not
  move. A response damped at ν ≈ 0.8–1.2 per unit time, as breaking damps
  it, gives the same amplitude with a lag of 3–8°. A detuned cusp needs
  |δω| ≥ 1.6, 1% of ω_N where A_tr² is 3·10⁻⁴, and shifts the phase by
  +30° or −70°.
- Controls: at 53° the transmitted wave leaves the shock, the 2k_t field
  is the driven one (1.03) and the 2k_y residual sits at the noise floor,
  5·10⁻⁴ cells. At 75° the transmitted wave lingers and steepens (2k_t
  field 1.8 times the driven one), but has not broken by t = 0.4
  (σ_tr = 0.58) and the fundamental keeps to the theory.

So (A) caps the ripple: the trapped wave breaks at σ_tr ≈ 1 (t ≈ 0.4) and
over t ≥ 0.5 takes 15–24% of the ripple. (B) adds 2–3%, and (C) plays no
part.
σ_tr grows as ε t^{3/2}, so a θ_c run keeps to the linear theory for
t ≲ 0.33 (0.01/ε)^{2/3}; at ε = 0.0025 the trapped wave reaches σ_tr = 1
at t ≈ 1. Not explained: the size of the cap, which a damped response fits
but nothing predicts; whether 64 cells per wavelength get the broken
trapped wave's loss right, as they do a free wave's (wave_damping); and
the locator's systematic error, the spread of 15–24%.
