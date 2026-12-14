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
  At ε = 0.01 it detunes the resonance from t ≈ 0.4 on, and by t = 1 the
  ripple is 0.75 of the linear theory. At ε = 0.0025 the run follows the
  theory to t = 1.
- The backward slow wave has 15–20 cells per wavelength and arrives at
  0.74–0.86 of the theory, which is the resolution.
- |∇·B|Δx/|B| at the shock stays below 1.4e-3 at 53° and 75°, and below
  8.7e-3 at θ_c, at 0.1–0.27 of the field gradients there. The wall adds
  up to 1e-3 of its own; shock_frame's sponge layer adds none.
