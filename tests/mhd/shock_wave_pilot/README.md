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

The runs 1° and 2° either side of θ_c (`OFF`: ε = 0.01, t = 1, a snapshot
every 0.0125), which also give the shape of the cusp:

```bash
python off_critical.py --predict              # the predictions and the reading rule, before the runs
STREAMS=2 NP=3 ./run_pilot.sh --off           # about 1.7 h on 6 cores, 7 GB
python off_critical.py                        # the runs against them: off_critical.txt and .png
NP=6 ./run_pilot.sh wall_acp1_hlld_blend_n128 # +1° at 128 cells: about 2.8 h on 6 cores, 7 GB
python off_critical.py --fine                 # against 64 cells: off_critical_n128.txt
python ringing.py                             # a model of -1° with and without the ringing: ringing.txt
```

The six runs at 128 cells per wavelength are wICE jobs (`wice/`, one A100
each, 13 to 76 minutes); copy them to `OUTDIR` to analyse them:

```bash
python predict_n128.py                        # before the runs: n128_predictions.txt, read-only
python harmonics.py $(ls -d ../output/shock_wave_pilot/wice_ac_* | xargs -n1 basename)
python off_critical.py --fine                 # every run at 128 cells against 64: off_critical_n128.txt
python shocklets.py                           # the shocklets, with the scan at 128 cells
python check_n128.py                          # the runs against the predictions: n128_check.txt
python ringing.py --fine                      # the model at 128 cells, -1° and -2°: ringing_n128.txt
```

What the model and the runs say after that, and the second batch (`wice2/`):

```bash
python ringing.py --delay                     # θ_c: breaking with and without the scheme's damping: ringing_delay.txt
python ringing.py --bound                     # above θ_c, the bound wave's second harmonic: ringing_bound.txt
python harmonics.py --phase                   # the ripple's lag behind the theory: harmonics_phase.txt
python make_wice.py                           # par files and job scripts of the second batch: wice2/
python predict_wice2.py                       # its predictions, before the runs: wice2_predictions.txt, read-only
python predict_wice2.py --addendum            # and the times of σ_tr = 1: wice2_predictions_addendum.txt
```

After its runs, in `OUTDIR`:

```bash
python harmonics.py wice_acp05_n128 wice_acp1_e002_n128 wice_acp2_e002_n128 wice_ac_e00025_t3_n128 \
    wice_ac_e00025_t22_n256 --workers 5       # snapshots shared over 5 processes
python check_wice2.py                         # the runs against the predictions: wice2_check.txt
python ringing.py --above                     # the runs above θ_c against the model: ringing_above.txt
python off_critical.py --fine                 # every run against one at half the resolution, shocklet_widths.png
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
- (C): the ripple at ε = 0.01 gets ahead of the one at 0.0025, each over its
  driven theory, by a phase that grows to 11° at t = 1, and the mean shock
  position does not move. A response damped at ν ≈ 0.8–1.2 per unit time, as breaking
  damps it, gives the same amplitude with a lead of 3–8°. A detuned cusp
  needs |δω| ≥ 1.6, 1% of ω_N where A_tr² is 3·10⁻⁴, and makes the ripple
  30° late or 70° early.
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
but nothing predicts, and the locator's systematic error, the spread of
15–24%. 64 cells get the broken trapped wave's loss right: at 128 cells
the cap is the same at ε = 0.01 and within 2.5% at 0.0025 (below).

## Where the trapped wave breaks, off θ_c

`off_critical.py` tests σ_tr = 1 as the breaking criterion at θ_c ± 1° and
± 2°. Its predictions and the rule for calling a steep front a shock at 64
cells (width ≤ 6 cells and level, gradient near the 64-cell ceiling, entropy
as the jumps require) were fixed before the runs. Three clocks: σ_tr at fixed
distance x_N behind the shock; the wave's age, x_N/v_gx; and the age along
rays of the local wave number, which leave the shock already steepened by the
incident wave's second harmonic ("seeded rays").

| | −2° | −1° | θ_c | +1° | +2° |
|---|---|---|---|---|---|
| σ_tr = 1 at the front, predicted / run | 0.47 / 0.48 | 0.43 / 0.44 | 0.41 / 0.42 | 0.44 / 0.44 | 0.52 / 0.52 |
| largest \|A_tr\|/ε, predicted cap / run / linear | 1.46 / 1.47 / 1.51 | 1.89 / 1.68 / 1.88 | 1.81 / 1.82 / 2.58 | 1.61 / 1.53 / 1.65 | 0.96 / 1.13 / 1.11 |
| \|A_tr\| over the driven theory, t ≥ 0.5 | 0.84 | 0.80 | 0.79 | 0.93 | 1.00 |
| ripple leaves the theory (0.15 of its maximum) | no | 0.61 | 0.50 | 0.66 | no |
| front | shock at x_N ≥ 0.15, from t = 0.56 | shock at x_N = 0.04–0.3, from 0.45 | shock at x_N ≤ 0.15, from 0.48 | undecided, also at 128 cells | no shock |
| entropy | 2.6 times the jumps' | agrees (1.7) | agrees (1.5) | not decisive | – |

- −2°: the wave breaks as it leaves. The seeded rays put the nearest break at
  x_N = 0.14 and the times at 0.15–0.3 to within 0.14. v_gx · 0.01 t_b/|A_tr|
  = 0.29 is twice too far, and σ_tr wrongly breaks the wave at the front,
  where it never narrows below 8 cells.
- −1°: between the two. The shock comes as near as x_N = 0.04, closer than
  either age clock allows, and 0.02–0.12 earlier than σ_tr predicts, then
  moves out: by t = 0.9 the front at x_N = 0.025 is 9 cells wide again.
  `ringing.py` traces this to the incident wave's harmonics and the beat of
  the steady wave with the switch-on's ringing at ω_c, k_c, which stays at the
  shock. Its model (the linear switch-on field plus quadratic steepening,
  nothing fitted) breaks at x_N = 0.04–0.1 at t = 0.53–0.55 and then moves
  out, as the run does. Harmonic n is damped n^3.1 times as fast as the
  fundamental there, which makes the model's fronts as wide as the runs';
  smooth harmonics are damped as n^4.1 (`wave_damping`), and with that its
  fronts are twice as wide and none passes the 6-cell rule. Without the
  ringing the nearest shock is at x_N = 0.1, from 0.42 (at 0.07 it stops at
  6.2 cells, just short of one); the ringing alone never breaks. So the beat
  brings the shock in to 0.04 and holds it back from 0.1 outward, by
  0.12–0.24. With the shock reflecting the correction the model misses the one
  at 0.04, by 0.1 cells.
- +2°: σ_tr passes 1 at x_N ≤ 0.04 and nothing breaks; wave and ripple stay
  on the linear theory. σ_tr = 1 is not sufficient for a bound wave off
  resonance.
- +1°: undecided. The front stalls at 8 cells at 64 cells per wavelength and
  at 9–11 (x_N ≤ 0.07) at 128: in length it is nearly halved, and its
  gradient grows 1.7–2.1 times, to 4–5 times a sine's. So it is not resolved,
  but it is no shock either: those are 4–6 cells wide at θ_c at both
  resolutions, with twice that gradient. By two resolutions
  (`off_critical.forms`) it is a shocklet only at x_N = 0.0125, 0.07 and
  0.2. None comes where and when σ_tr predicts it (x_N = 0.0125–0.04,
  t = 0.38–0.65). |A_tr| and σ_tr are the
  same at both resolutions.
- The entropy budget has a floor of 0.5–1.0·10⁻⁵ at 64 cells: the +2° run,
  with no shock, makes that much, as do all the runs before they break. The
  −2° entropy is 1.4 to 1.9 times the jumps' once it is taken out, so that
  shock rests on its width and gradient. At 128 cells it is 1.2–1.3 times,
  as the jumps make it (below).

So σ_tr is the clock of θ_c itself, and the age along the rays takes over by
−2°. At −1° neither works, and at +1° σ_tr = 1 does not bring the shock it
predicts, though a weaker or later one is not excluded.

## At 128 cells per wavelength

The six runs in `wice/`: θ_c − 1° and − 2° at ε = 0.01 to t = 1, and θ_c
at ε = 0.0025, 0.001 (to t = 2, 2.5), 0.0006 and 0.0003 (to t = 3).
`predict_n128.py` froze predictions before the runs, from `ringing.py`'s
model with the scheme's damping at 128 cells (0.0072–0.013 n^3.1 per unit
time, the young and the old wave), and a reading rule whose tolerances it
set on runs that exist. |A_tr| is the 64-cell run times the model's ratio
of 128 to 64 cells, which was right to 2% on the runs at 128 cells already
made; the model alone runs up to 12% high late. `check_n128.py` applies the
rule: the model holds for all six.

| | −1° | −2° | ε = 0.0025 | 0.001 | 0.0006 | 0.0003 |
|---|---|---|---|---|---|---|
| shocks at x_N, predicted | 0.07–0.3 (0.04 open) | 0.15–0.4 | none (0.07–0.2 open) | none | none | none |
| run | 0.04–0.2, from t = 0.53 | 0.15–0.3, from 0.63 | none | none | none | none |
| σ_tr = 1 at, predicted / run | 0.436 / 0.438 | 0.476 / 0.476 | 1.000 / 1.005 | 1.90 / 1.90 | 2.79 / 2.75 | not by t = 3 / 0.56 at t = 3 |
| largest \|A_tr\|/ε, predicted / run | 1.70 / 1.70 | 1.48 / 1.48 | 2.83 / 2.86 | 3.33 / 3.42 | 3.55 / 3.66 | 3.60 / 3.73 |

- −1°: shocks at x_N = 0.04–0.2 from t = 0.53 (0.45 at 64 cells), as the
  model with the young wave's damping (0.54 at 0.04). Its steady part alone
  again makes none at 0.04, so the beat with the ringing holds at 128
  cells. The predicted shock at x_N = 0.3 stops at 6.2 cells.
- −2°: no shock at x_N ≤ 0.1, shocks at 0.15–0.3 from t = 0.63–0.75; at
  0.4 the front stops at 6.0 cells. The entropy is 1.2–1.3 times that of
  exact shocks of the measured jumps (2.6 times at 64 cells), within the
  rule, and the jumps' is the model's over 1.3–2.3, as predicted: the
  excess at 64 cells was the resolution.
- ε = 0.0025: |A_tr| reaches 2.86 at t = 2 (2.79 at 64 cells), 2% above
  the cap rule, 1.05 times the driven theory at σ_tr = 1 (2.80), still
  growing slowly (as t^0.08 over the last quarter); in a longer box to
  t = 3 it stops at 2.78 at t = 2.1 (below). The front narrows to 7.0–7.6
  cells at x_N = 0.07–0.1 by t = 1.9: a shocklet by two resolutions
  (below), not by the 6-cell rule. The entropy budget is too noisy at this
  amplitude to decide.
- ε = 0.001: no shocklet by two resolutions by t = 2.5, though 64 cells
  stop resolving the front from t = 2.2. |A_tr| reaches
  3.42 at t = 2.5 (3.19 at 64 cells), 3% below the cap rule (8% at 64
  cells) and still growing (t^0.19): the shortfall at 64 cells was mostly
  the resolution, and no run at ε ≤ 0.001 is long enough to show a cap.
- The long linear runs: the fundamental ripple per ε follows the switch-on
  response driven by the measured arrival to 2% from t = 0.5 to 3 (5% high
  at t = 0.25), with a constant phase lag of 4°. The two agree to 0.7% up
  to t = 2 and to 1.9% at t = 3, where ε = 0.0006 has passed σ_tr = 0.8
  (at 2.33); their trapped waves part by 1.9% too, against the model's
  1.5%. σ_tr stays below 0.8 only at
  ε = 0.0003 (0.56 at t = 3). At t = 3 the ripple is 0.66 of the steady
  one.
- The switch-on response approaches the steady ripple slowly: |ξ − c|
  falls as t^−0.33 over 1 ≤ t ≤ 3 and as t^−1/2 only from t ≈ 10. The runs
  follow the first (t^−0.34 and t^−0.36), so no run to t = 3 can show the
  t^−1/2 approach.
- The ripple falls below the driven theory the same way at every
  resolution at ε = 0.0025: 0.94–0.96 of it at t = 1 and 0.83–0.86 at
  t = 2, at 64, 128 and 256 cells (the time after which it stays below
  0.95 is noisy, 1.0 to 1.2). At ε = 0.001, 64 cells lose 4–5% more than
  128 by t = 2.

## When the trapped wave breaks at small ε

`ringing.py --delay` runs the model at θ_c with the scheme's damping at 128
cells, at 256 (rates times 2^−3.1), and without it (a filter on the last
harmonics takes what shocks dissipate), each with and without the incident
wave's harmonics, the seed. The first shocklet is the first front as steep
as a shock at 128 cells (RULE_FINE, widths in cells of 128):

| first shocklet, with / without the seed | ε = 0.0025 (σ_tr = 1 at 1.00) | ε = 0.01 (σ_tr = 1 at 0.41) |
|---|---|---|
| no damping | 1.25 / 1.38 | 0.49 / 0.55 |
| damping at 256 cells | 1.36–1.38 / 1.48–1.49 | 0.51–0.53 / 0.58–0.59 |
| damping at 128 cells (young to old wave) | 1.61–2.20 / 1.79–2.65 | 0.56–0.58 / 0.63–0.64 |

- The runs form their shocklets close to when the model without damping
  says, 0.2–0.35 t_1 after σ_tr = 1 (at t_1) at both amplitudes: by two
  resolutions (`off_critical.forms`: as many cells wide in both, 1.7 times
  as steep in the finer) from t = 1.28–1.35 at ε = 0.0025, whether 128
  cells are held against 64 or 256 against 128, and from 0.50 at ε = 0.01.
- The damping does not delay the shocklet, it widens it, the more the
  weaker it is: 4.5–5 cells at ε = 0.01, 6.5–7.7 at 0.0025, at 128 and 256
  cells alike (`shocklet_widths.png`). So a cut in cells sees it late or
  never: at 128 cells the model reaches 6 cells at 1.61–2.20, the run stops
  at 6.5. In the model the damping at 128 cells adds 0.2 t_1 to that at
  ε = 0.01 and 0.36–0.95 t_1 at 0.0025, at 256 cells 0.06–0.13 t_1 at both;
  the 256-cell run gets as steep as a 128-cell shock at 1.35, the model with
  that damping at 1.36.
- The seed brings breaking forward by 0.11–0.45 t_1 at ε = 0.0025 and
  0.15 t_1 at 0.01, about the same: a weak seed is not what delays it.
- The first shocklet comes at x_N = 0.045–0.07 with the seed and
  0.09–0.12 without it. The largest |A_tr|, 3.02–3.03 ε by t = 3 (3.13
  without the seed), is the same at every damping.

## Above θ_c: bounded growth

The transmitted fast wave above θ_c is bound to the shock, |a_1| ∝
exp(−x/L) with L = 1/Im k_x = 1/(k⊥ Im κ). The second harmonic it makes of
itself grows without bound at θ_c (v_g = 0), but above it the steady one is
|a_2| = |A|² x exp(−2x/L)/(2 unit |v_g|), v_g the group velocity at the
complex root. Its steepening σ = 2|a_2/a_1| = (x/ℓ_b) exp(−x/L) is largest
at x = L, σ_max = L/(e ℓ_b), with ℓ_b = |v_g| t_b(ε|A|) the breaking length.
`ringing.py --bound`, with T = 2π/|ω_c − ω_N| the beat with the cut-off
wave:

| | L | Im κ | \|v_g\| | \|A\|/ε | T | ℓ_b, σ_max at ε = 0.01 | at ε = 0.02 |
|---|---|---|---|---|---|---|---|
| +0.5° | 0.076 | 0.21 | 0.28 | 2.95 | 3.5 | 0.043, 0.66 | 0.021, 1.31 |
| +1° | 0.054 | 0.30 | 0.40 | 2.15 | 1.7 | 0.084, 0.24 | 0.042, 0.47 |
| +2° | 0.039 | 0.42 | 0.57 | 1.47 | 0.9 | 0.178, 0.08 | 0.089, 0.16 |

- In the model (a pure incident wave, the damping at 128 cells, to t = 3)
  the second harmonic levels off above θ_c and keeps growing at θ_c. At
  ε = 0.0005, where nothing breaks: from t = 1.5 to 3 its largest value
  grows 2.75 times at θ_c (about as t^1.5), falls to 0.41 of itself at
  +0.5° and 0.77 at +1°, and stays at 0.003 ε at +2°.
- It levels off at about twice the steady profile at +1° and +2° (0.8–1.8
  times at +0.5°), nearer the shock (x_N ≈ 0.01–0.03 against L/2), and its
  steepening at up to 4.7 times σ_max: at t = 3 the beat with the cut-off
  wave is still in it, and the steady state takes several T.
- σ_max says the ε = 0.01 runs at +1° and +2° do not break, and they did
  not. But until the growth levels off the bound wave steepens as at θ_c,
  and that can break it first: the model breaks it near the shock (x_N ≤
  0.01) from t ≈ 0.45–0.8 at +0.5° (ε = 0.01 and 0.02), +1° and +2°
  (ε = 0.02), where σ_max is 0.16–1.31. It also breaks +1° at ε = 0.01
  (from 0.78), where the 128-cell run did not: there the young wave's
  damping is too weak.
- The runs (`ringing.py --above`) break in the switch-on at σ_max = 0.66
  (+0.5°, ε = 0.01, from t = 0.68) and 0.47 (+1°, ε = 0.02, from 0.35),
  near the shock, and not at 0.16 (+2°, ε = 0.02: 6.5 cells at best), 0.24
  or 0.08 (+1° and +2° at ε = 0.01). The model in time with the old wave's
  damping gets all five right; σ_max < 1 does not. At +2° the harmonic
  rises to 0.34 ε by t = 0.3, falls to 0.11 ε and beats, as the levelling
  says; the runs build it faster than the model at first (1.3–2.0 times at
  t = 0.3).

## The ripple's phase lag at θ_c

At small ε the fundamental ripple lags the switch-on theory driven by the
measured arrival (4a), flat in time, by an angle that falls with the cell
size: over 0.5 ≤ t ≤ 1 at ε = 0.0025, 4.85 ± 0.17° at 64 cells, 2.80 ±
0.10° at 128 and 1.25 ± 0.12° at 256 (at ε ≤ 0.001, 5.2° at 64 and 3.3° at
128). `harmonics.py --phase`, with positive angles late:

- Not the locator: the three mass-deficit locators and the steepest rise,
  which needs no theory, agree to about 1°, and the downstream fields,
  fitted with no locator at all, lag too (the entropy family by 4–5°, the
  fast one by 1.6–2.5°).
- Not the arriving wave: it comes 0.3–0.7° early at 128 cells and 1.1–2.1°
  at 64, and 4a includes that.
- Not the scheme's phase speed error: the transmitted wave runs 1.4·10⁻⁴
  too fast at 128 cells, which detunes the cusp by 0.023 and brings the
  ripple forward by 0.2° at t = 0.5, growing to 1.0° at t = 3 (0.7° to 2.9°
  at 64 cells).
- It is a delay in the captured shock's response: the time the upstream
  flow takes to cross 1.4–1.9 cells, at every resolution. So it is
  numerical and vanishes as the cells shrink.

(The frozen `wice2_predictions.txt`, and `predict_wice2.py`, which wrote it, call
it a lead.)

## The second batch

`make_wice.py` writes `wice2/` from existing `run.par` files: θ_c + 0.5° at
ε = 0.01, + 1° and + 2° at ε = 0.02 (the switch-on against the bounded
growth), and θ_c at ε = 0.0025, 128 cells to t = 3 (L = 4.625) and 256
cells to t = 2.2. The predictions were frozen before the runs, in
`wice2_predictions.txt` and an addendum with the times of σ_tr = 1; their
checksums are in `wice2/README.txt`. `check_wice2.py` judges the runs by the
rule frozen with them:

| | +0.5°, ε = 0.01 | +1°, ε = 0.02 | +2°, ε = 0.02 | θ_c, 128 cells | θ_c, 256 cells |
|---|---|---|---|---|---|
| shocks by the 6-cell rule, predicted | x_N ≤ 0.1 from 0.55–0.85 | ≤ 0.2 from 0.30–0.86 | open at 0.04–0.1, else none | 0.07–0.1 from 1.36–3.14 | 0.07–0.2 from 1.21–2.42 |
| run | 0.0125, 0.07 from 0.68; 0.04 from 0.93 | all but 0.025, from 0.35–0.83 | none | none | none |
| σ_tr = 1 at, predicted / run | 0.422 / 0.424 | 0.287 / 0.288 | 0.305 / 0.311 | 1.005 / 1.005 | 1.004 / 1.007 |
| \|A_tr\| off by | ≤ 3.9% | 15% at t = 1 | ≤ 11% | ≤ 0.3% to t = 2, 4.7% at 3 | ≤ 0.9% |
| the model | fails (3 of 7 x_N) | fails (\|A_tr\|) | holds | fails (2 of 4 x_N, \|A_tr\|) | fails (4 of 6 x_N) |

- At ε = 0.0025 the misses are the rule's 6 cells, set at ε = 0.01: by two
  resolutions, a test set after the runs, both have shocklets, from
  t = 1.28–1.35 at x_N = 0.07 outward to 1.8–1.85 at 0.3 (above).
- At +0.5° and +1° the predicted shocks came; the x_N that missed stopped
  just short of the rule (5.8–6.6 cells) or broke 0.15 late.
- Once the wave has broken it loses more than the model says: |A_tr| is 15%
  below the prediction at +1°, and in the 128-cell run at θ_c it stops at
  2.78 at t = 2.1, 1% below the cap rule (2.80), where the prediction goes
  on to 2.87 at t = 3.

## Spontaneous emission

The M_A = 4 shock (θ_Bn = 45°, M_f = 2.83) emits spontaneously. Its
dispersion function D has a real zero Ω_e just above the critical speed Ω_c
of ripples that run along the shock toward −y (azimuth φ = 180° of k_⊥; 0°
is along B_1t, +y). A ripple at that speed keeps its amplitude and feeds a
fast wave that leaves the shock slowly. The M_A = 2.6 shock emits nowhere and
is the control. In units of v_A1:

| | Ω_c | Ω_e |
|---|---|---|
| M_A = 4, φ = 180° | 1.62657 | 1.63234, 0.35% above Ω_c |
| M_A = 4, φ = 0° | 2.37625 | none |
| M_A = 2.6, φ = 180° | 0.89751 | none |
| M_A = 2.6, φ = 0° | 1.75408 | none |

`linear_solver.py` finds these, and no growing ripple on either shock at any
azimuth from 0 to 180° in steps of 5°. It is an independent solver of the
same linear problem; `shock_waves.py` agrees with it to six digits.

```bash
python emission.py --theory               # the theory against linear_solver.py: emission_theory.txt
python second_order.py                    # what a ripple makes of itself, and the check of it
python ringing.py --emission --workers 4  # when that breaks a driven ripple: ringing_emission.txt
STREAMS=2 NP=3 ./run_pilot.sh --emit      # the runs (EMIT, EMIT_TREND): about 9 h on 6 cores
python emission.py                        # the runs against the theory: emission.txt, emission.png
python harmonics.py --emit                # the driven runs' snapshots: harmonics_emission.txt
```

The runs are free ripples (`ripple_amp`, no wave) on both shocks and fast
waves that drive the M_A = 4 one at Ω_e, at 64 cells per wavelength, some also
at 32 or 128. Their fronts are recorded every 0.0025 (`front_dt`). `emission.py`
takes the ripple from the mass deficit at k_y, less the mass of the waves
behind the front, and splits a free ripple into the parts that run each way.

- **A free ripple** (`shock_waves.FreeRipple`) sheds three quarters of its
  amplitude by t = 0.1. On the M_A = 4 shock the part at 180° goes on
  ringing at Ω_e with 0.062 ζ_0. The other parts decay, two of them slower
  than t^−3/2 for as long as a run can last: as t^−0.6 at 0°, and as t^−0.7
  at 180° on the M_A = 2.6 shock (t^−3/2 only after t ≈ 100). At 0° on that
  shock t^−3/2 holds from t ≈ 3. The wall must be far, as its echo of what
  the ripple sheds rings the front again.
- **A driven ripple** grows as t where the wave runs along the front at Ω_e,
  at 87.0897° and φ = 180°: |ζ|k_y/ε = 6.9, 12.9 and 19.1 at t = 2, 4 and 6
  (`SwitchOn`). An angle 0.03° away takes only 3–5% off that at t = 6; at
  86.9° and 87.3° the ripple beats, and is at 0.7 and 3.1 then.
- **The front steepens itself** (`second_order.py`). Ideal MHD has no length
  scale, so every harmonic of a ripple at Ω_e is at a zero of D as well and
  grows from the products of the others: about ζ_t = −γ (ω/k) ζ_y² with
  γ = 0.98, which kinks a ripple of slope s after 1/(2γωs). The wave that
  drives the ripple also shifts its speed along the front, which matters
  while s is less than about 10 ε. `ringing.py` has the driven ripple kink at
  t = 1.4–1.9 for ε = 0.001 and no earlier than 5.7 for 0.0001, before the
  wave behind the front breaks, and not by t = 8 for 0.00005, where it is 2%
  below the linear one at t = 6 and 5–6% at 8. The growth that the scheme adds
  at 128 cells (below) makes that 4% and 15%.

The runs, at 64 cells unless said otherwise:

- **The M_A = 4 shock emits, the M_A = 2.6 shock does not.** From t = 0.5 to
  2.85 the 180° part of the ripple on the M_A = 4 shock rings on at
  0.071–0.077 ζ_0 with ω = 114.87 (ω_e = 114.81): a constant amplitude fits it
  to 3%, t^−3/2 to no better than 64%. The other parts decay, at 0° on the
  M_A = 2.6 shock as t^−3/2 to 8% (a constant amplitude: 61%).
- **The fast wave behind the front** is the ripple's: at x_N it has the
  amplitude the ripple had x_N/v_gx earlier (v_gx = 0.18), to 1–3%.
- **Driven at Ω_e** the ripple grows as t. At ε = 0.0001 it is 13–16% above
  the linear theory, and from t = 0.8 within 1% of it with the scheme's error
  (below; one factor of 1.06 fitted). At ε = 0.002 the front steepens itself:
  over t = 0.7–1.25 the ripple grows at 2.6 per unit time instead of 3.7
  (`second_order.py`: 2.5), and at t = 1 the second harmonic of its slope is
  0.32 of the first (0.34).
- **The scheme makes the emission grow.** A captured front answers as if
  1/ζ̂, ζ̂ the free ripple's transform, were off by a constant (`scheme_shift`,
  a fit to 1%). That moves the zero of D off the real axis: the 180° part of
  the M_A = 4 ripple grows at 0.09 per unit time, and still at 0.08 at 128
  cells, where the ripple itself is within 2% of the theory at t ≤ 0.35 (64
  cells: 10%). The error is of first order in the cell size once the damping
  of the waves behind the front, which works against the growth, is taken
  out; so 256 cells should halve it, and 32 have a decay instead. At 64
  cells pure HLLD does about the same (0.07), koren and cada3 worse
  (0.15–0.16), as they damp the waves less. At M_A = 2.6 the same error
  speeds up the decay, at 180° to 0.6 of the theory by t = 2.75.

## The third batch

`make_wice3.py` writes `wice3/`, the emitting shock for longer and finer (25
GPU hours). To stay linear to t = 6 the free ripples have k_yζ_0 = 0.004 and
the weak waves ε = 5·10⁻⁵.

| | cells | t |
|---|---|---|
| free ripple, M_A = 4 and the control, M_A = 2.6 | 128 | 6 |
| driven at Ω_e (87.0897°), and at 87.0° and 87.2° | 128 | 6 |
| free ripple, M_A = 4: the growth against the resolution | 64, 128, 256 | 2.2 |
| driven at 87.0897° with ε = 0.003 and 0.01: the front's own steepening | 64, 128 | 2, 1 |

```bash
STREAMS=1 NP=5 ./run_pilot.sh wall_em_hlld_blend_m4_e000005_t05_n128 wall_free_hlld_blend_m26_e0004_t05_n128
python make_wice3.py                      # par files and jobs
python make_wice3.py --refs               # the front records of those two runs, thinned, for the GPU test
python predict_wice3.py --workers 4       # before the runs: wice3_predictions.txt and .json, read-only
wice3/submit_all.sh                       # on wICE: the GPU test, and the rest if it passes
```

- **The GPU test** (`wice3/check_gpu.py`) runs the first two on a GPU, and
  the other jobs start only if the front's records agree with the CPU's to
  10⁻⁶ of the ripple's own signal.
- **Every prediction is there twice**: by the theory alone, and with the
  scheme's error. That is measured on runs that exist (`fronts_error`): the
  front's own part of δ, the factor by which it answers a wave more strongly
  (1.03 at 128 cells, 1.05 at 64, 1.4 at 32), and the damping of the waves.
  Measured over t < 0.5 alone, as it has to be at 128 cells, it predicts the
  64-cell free ripples to t = 2.8 within 4% at M_A = 4 and 7% at 2.6, and the
  driven one to t = 1.85 within 6%.
- **The growth at zero cell size** (`emission.growth`, `to_zero`): the
  growth over the theory, t = 0.5 to 2, plus the waves' damping is the
  front's own and of first order in the cell size, so a line through 128 and
  256 cells and a parabola through all three resolutions give its limit. The
  linear theory says zero.
- **Predicted: a strongly driven front stops growing** at |ζ|k_y/ε = 3.2 for
  ε = 0.003 (from t = 1.1) and 1.6 for 0.01 (t = 0.5), where the linear theory
  goes on to 6.9 at t = 2 and 3.8 at t = 1. The wave behind it takes over its
  steepness, so shocklets start at the front.

### What the driven fronts of the third batch showed

The four strongly driven runs.

```bash
python check_wice3.py --workers 5         # wice3_driven.txt in OUTDIR
```

**An emitting front, driven at its emission speed, follows nearly the same curve
as the five other shocks** of `ceiling_age.py` (figure and table under "The
fourth batch"). Its slope over the ceiling rule is 0.96 when the wave behind it
breaks, 1.17 at σ_tr = 2.5 for both amplitudes, and 1.18 (ε = 0.01) and 1.21
(0.003) at the end. The others are at 0.92–0.95 and 0.96–1.10. The linear theory
goes on to 1.78 and 1.84. This comparison was made after the runs; the rule was
not among their predictions.

By the reading rule frozen with the predictions, at 128 cells:

| | ε = 0.003 | ε = 0.01 |
|---|---|---|
| slope at the end over the linear theory; below 0.6 predicted | 0.66 | 0.68 |
| largest slope over the prediction; within 12% | 1.30 | 1.38 |
| time of the kink over the prediction; within 25% | 1.00 | 1.04 |
| shocklet bins met; at least 11 of all 14 needed | 5 of 7 | 3 of 7 |

- **Predictions 5 and 6 failed**: 5 on both slopes, 6 with 8 of 14 bins. The kink
  and the 2:1 ratio of the harmonics came as predicted.
- **It is not the resolution**: 64 and 128 cells agree within 2% from t = 0.5
  (ε = 0.003) and 0.4 (0.01) on.

**Why the frozen model levels off too low** (after the runs). The slope over the
ceiling rule, at the times at which the run reaches σ_tr:

| σ_tr | ε = 0.01: 1 | 1.5 | 2 | 2.5 | ε = 0.003: 1 | 1.5 | 2 | 2.5 |
|---|---|---|---|---|---|---|---|---|
| run | 0.96 | 1.05 | 1.11 | 1.17 | 0.96 | 1.08 | 1.14 | 1.17 |
| `ceiling.py`, both effects | 0.90 | 0.99 | 1.04 | 1.08 | 0.89 | 0.99 | 1.04 | 1.08 |
| `ceiling.py`, the front's own terms alone | 0.96 | 1.14 | 1.29 | 1.41 | 0.96 | 1.17 | 1.34 | 1.47 |
| the frozen model, theory | 0.81 | 0.83 | 0.82 | 0.83 | 0.85 | 0.90 | 0.91 | 0.92 |
| without the wave's steepening in the terms that act back | 0.95 | 1.05 | 1.08 | 1.10 | 0.93 | 1.01 | 1.04 | 1.05 |

- `second_order.steepen` has the front's quadratic terms as steady
  coefficients, which contain the steepening of the emitted wave: the field that
  this wave makes with itself. In the terms that act back on a lower harmonic,
  most of all c₋ (the incident wave on the second harmonic), that takes too much
  off the ripple. Without it there, c₋ falls from 4.7 to −0.1 and the model is within
  0.06 of `ceiling.py`, which follows the same steepening in time.
- The sums of harmonics need it: without it there as well, the 2:1 ratio at
  σ_tr = 1 is 0.30 for ε = 0.003, against 0.44 in the run.
- So the frozen model is to be compared with `ceiling.py`'s both effects, not
  with the front's own terms alone, which leave the wave's steepening out.

### What the emitting shock showed to t = 6

`wice_free_m4_n128` and `wice_em_n128`, by `emission.py`. The control at
M_A = 2.6, the waves beside Ω_e and the free ripple at 256 cells have not been
read.

- **The free ripple rings on, and grows** over the theory at 180° by 0.0745 per
  unit time, the same over t = 0.5–2 (0.0745), 2–4 (0.0741) and 4–5.85 (0.0752).
  At t = 5.75 it is 1.57 times the theory's. The prediction with the scheme's
  error had 0.063. At 64 cells it is 0.083 (k_yζ_0 = 0.004) and 0.079 (0.01),
  over t = 0.5–2.
- **That growth is what the driven front has over the theory.** At t = 5.8 it is
  at |ζ|k_y/ε = 23.3, where the linear theory has 18.5 and the prediction with
  the scheme's error 22.9. With δ from the free ripple at 128 cells, one factor
  of 1.01 fitted and the front's own steepening it is followed to 1% from
  t = 0.6 on.
- **Open:** whether the growth goes to zero with the cell size. From 64 to 128
  cells it falls by a tenth. The front's part of δ falls as the cell size to the
  power 0.7, but the damping of the waves, which works against it, falls faster.

## The fourth batch

`make_wice4.py` writes `wice4/`: does the ceiling rule hold at other shocks?
By the rule the ripple that a fast wave raises at θ_c grows to the slope
k_y|ζ| that the linear theory has when the trapped wave behind the front
breaks (σ_tr = 1). Four shocks, ε = 0.01, azimuth 0, box `far`, each at 128
cells and at 64 (3 GPU hours). Slopes over ε, the largest of each run:

| θ_Bn | M_A | θ_c | t | rule | linear theory | model | without the front's own steepening |
|---|---|---|---|---|---|---|---|
| 45° | 4.1 | 75.714° | 1.2 | 2.07 | 3.8 | 2.07 | 2.34 |
| 45° | 4.75 | 74.372° | 1.2 | 1.96 | 3.8 | 2.00 | 2.29 |
| 45° | 8 | 70.535° | 1.1 | 1.37 | 2.9 | 1.42 | 1.72 |
| 80° | 3 | 82.058° | 1.5 | 1.06 | 1.6 | 1.10 | 1.10 |

```bash
STREAMS=2 NP=3 ./run_pilot.sh --flat        # the four shocks without a wave, and the batch's set-up at M_A = 3
python harmonics.py wall_ac_hlld_blend_t12 --workers 5
python make_wice4.py                        # par files and jobs
python ceiling.py --control --workers 5     # the model against runs that exist: ceiling_control.txt
python predict_wice4.py --workers 5         # before the runs: wice4_predictions.txt and .json, read-only
wice4/submit_all.sh                         # on wICE, once the third batch's GPU test has passed
python ceiling.py wice_ac_m41_n128 ...      # the runs against the predictions, by their reading rule
python ceiling_age.py --workers 5           # after the runs, against the steepening age: ceiling_age.txt, .png
```

- **Before the batch**, at 64 cells: without a wave the four shocks stay flat
  to round-off and pass shock_wall's check, M_A = 8 with plateaus within
  10⁻³. In the batch's set-up the M_A = 3 shock reaches 1.02 of its ceiling.
- **The model** (`ceiling.py`) is `ringing.py`'s, with the trapped wave
  rippling the front back, plus the front's quadratic terms
  (`second_order.py`). At M_A = 3 it gives the largest slope within 6%, at
  M_A = 4 and azimuth 180° four fifths of what a steepening front loses.
- **M_A = 8 has the least margin** and tells most: without the front's own
  steepening the slope would reach 1.26 of the rule there, 1.17 at M_A = 4.75
  and less at the other two; the rule counts as confirmed within 15%.
- **Reading a front behind which the wave breaks** needs waves whose
  amplitudes change with the distance from it (`ceiling.displacement`):
  constant ones, as in `emission.decompose`, give up to 10% less at 64 cells.
  The last two periods of a record are left out.

### What the fourth batch showed

By the frozen reading rule the ceiling rule is **confirmed at three shocks and
undecided at M_A = 4.75**, 1.18 of the rule against a limit of 1.15. It fails
nowhere. Largest slopes over ε at 128 cells, in brackets over the rule:

| θ_Bn | M_A | rule | run | 64 cells | model | without the front's own steepening | verdict |
|---|---|---|---|---|---|---|---|
| 45° | 4.1 | 2.07 | 2.30 (1.11) | (1.15) | 2.07 | 2.34 | confirmed |
| 45° | 4.75 | 1.96 | 2.31 (1.18) | (1.22) | 2.00 | 2.29 | undecided |
| 45° | 8 | 1.37 | 1.54 (1.13) | (1.20) | 1.42 | 1.72 | confirmed |
| 80° | 3 | 1.06 | 1.19 (1.12) | (1.17) | 1.10 | 1.10 | confirmed |

- **Which model fits where.** At M_A = 4.1 and 4.75 the one without the
  front's own steepening, within 2%; at M_A = 8 the run is about halfway
  between the two; at 80° both are 8% too low, which is not explained.
- **The executable.** All eight runs used the one that passed the third
  batch's GPU test: their copies have its MD5,
  `a1e90eb85f9b10f3d0e7d536acc018e2`.

**Against the steepening age: an analysis made after the runs**
(`ceiling_age.py`), which leaves the verdicts as they are. The age σ_tr is the
time integral of the trapped wave's measured amplitude, 1 when it breaks. Shocks
are to be compared at the same age, as the runs end at different ones. The
slope over the rule, ε = 0.01 unless said, with the two driven runs of the third
batch, whose front emits:

| σ_tr | 1 | 1.5 | 2 | 2.5 | end of the run | linear theory there |
|---|---|---|---|---|---|---|
| 45°, M_A 3 (64 cells) | 0.92 | 0.95 | 0.95 | 0.96 | 1.02 at 3.9 | 1.52 |
| 45°, M_A 4.1 | 0.92 | 0.98 | 1.02 | 1.04 | 1.10 at 4.1 | 1.87 |
| 45°, M_A 4.75 | 0.94 | 1.02 | 1.06 | 1.10 | 1.18 at 4.4 | 1.99 |
| 45°, M_A 8 | 0.93 | 0.98 | 1.01 | 1.02 | 1.11 at 4.4 | 2.09 |
| 80°, M_A 3 | 0.95 | 1.01 | 1.05 | 1.10 | 1.11 at 2.8 | 1.52 |
| emitting: 45°, M_A 4 | 0.96 | 1.05 | 1.11 | 1.17 | 1.18 at 2.7 | 1.78 |
| the same, ε = 0.003 | 0.96 | 1.08 | 1.14 | 1.17 | 1.21 at 3.0 | 1.84 |

- **The rule marks the end of the fast growth, not a maximum.** When the wave
  breaks all seven are at 0.92 to 0.96 of it. After that they creep on, by 0.10
  to 0.25 of the rule to the end of the run, and part of the 11 to 18% above
  the rule in the fourth batch is this creep.
- **The amplitude**, on the M_A = 3 shock: at σ_tr = 1 the slope is 0.95, 0.93,
  0.92 and 0.89 of the rule at ε = 0.0025, 0.005, 0.01 and 0.02. At 0.02 it
  then falls, to 0.81 at σ_tr = 2.3. All but 0.01 are read from snapshots,
  which give ages 4 to 8% and slopes up to 4% lower than the record of the
  front.

## Two waves at once

In turbulence many waves reach the shock together. Ideal MHD has no length
scale, so critical waves that run the same way along the front move at the
same speed, whatever their wavelength: they should steepen as one wave, and a
strong one should stop the ripple of a weak one too. A wave that runs another
way along the front should not notice. The runs (`PAIRS` in `make_pars.py`)
have a strong wave of ε = 0.01 and a weak one of 0.001 at θ_Bn = 45°,
M_A = 3, each at the critical angle of its direction:

| wave | k/2π | θ_c | azimuth |
|---|---|---|---|
| long | (1.846, 9.828, 0) | 79.36° | 0 |
| short | 1.5 times that | 79.36° | 0 |
| reversed | (−1.425, −14.742, 0) | 95.52° | 180° |
| sideways | (0.825, 0, 9.828) | 85.20° | 90° |

| run | strong | weak | |
|---|---|---|---|
| A | long | short | |
| B | short | long | |
| C | – | long and short, both 0.001 | the control |
| D | long | reversed | |
| E | long | sideways | 3D, one wavelength in y and in z; on wICE (`wice5/`) |

A to D have the x-box and the cells of `wall_ac_hlld_blend_t12` and two long
wavelengths in y (128 cells).

```bash
python make_wice5.py                      # par files and jobs: E at 64 cells, A and D at 128
python predict_pairs.py --workers 4       # before the runs: pairs_predictions.txt and .json, read-only
STREAMS=2 NP=3 ./run_pilot.sh --pair      # A to D: 5 to 6 h on 6 cores, 12 GB
NP=6 ./run_pilot.sh wall_reversed_alone   # the reversed wave of D alone, to hold D against: up to 1 h
python make_wice5.py --refs               # the front records of A and of E at 32 cells, thinned, for the GPU test
wice5/submit_all.sh                       # on wICE: the GPU test, and the rest if it passes
python pairs.py                           # the runs against the predictions: pairs.txt, pairs.png
python pairs.py --flat wice_pair_e_n64    # does the strong wave's front stay two-dimensional?
```

- **The model.** A, B and C: `ceiling.py`'s, with the waves as harmonics 2
  and 3 of a base wave of half the long one's k, so that they steepen
  together on the way in and behind the front. D and E: the linear theory for
  what arrives of the weak wave, with the scheme's damping behind the front;
  the strong one has the ceiling that it has alone.
- **The reading** (`pairs.Fronts`): the front's displacement at the
  (k_y, k_z) of each wave, from its record, and what of the wave arrives. A
  strong wave takes part of a weak one that runs with it on their way in, and
  at 64 cells the scheme damps the reversed wave to 0.82 of the linear theory
  on its own. So the rule uses the share: the slope k|ζ|/ε, as a mean over
  t = 0.6 to 1.1, over that of the linear theory for what arrives, damping
  included.
- **The rule**, fixed before the runs: the weak wave is limited in A if its
  share is below 0.55 of its share in C, in B below 0.85, and it is not
  limited in D and E if its share is above 0.85. The strong wave keeps its
  ceiling if its mean slope is within 10% of the model's. The predictions,
  as shares: A 0.42 against C's 1.00 (0.33 with the front's own terms), B
  0.72 against 0.99, D and E 1; the strong wave's slope 2.2 (long) and 2.1
  (short).
- The frozen predictions are `pairs_predictions.txt`, SHA-1
  `53123cf5a12f21cca4740d1d4874163630de7e09`, and `.json`,
  `bccd2e178cb9acfbac3926de654f281e57c553cf`, made with the code of commit
  `bcabab30`.

### What A to D showed

By the rule a strong wave limits a weak one that runs with it, and leaves one
that runs the other way alone. Means over t = 0.6 to 1.1, the model with the
front's own steepening in brackets:

| run | wave | arrives | k\|ζ\|/ε | linear theory | model | share |
|---|---|---|---|---|---|---|
| A | long, strong | 0.96 | 2.22 | 2.95 | 2.21 (2.11) | 0.75 |
| | short, weak | 0.84 | 1.02 | 2.72 | 1.14 (0.90) | 0.37 |
| B | short, strong | 0.88 | 2.02 | 2.90 | 2.09 (2.01) | 0.70 |
| | long, weak | 0.93 | 2.04 | 2.84 | 2.07 (2.06) | 0.72 |
| C | long, weak | 0.98 | 2.98 | 3.03 | 3.00 (3.00) | 0.98 |
| | short, weak | 0.94 | 3.08 | 3.13 | 3.17 (3.15) | 0.98 |
| D | long, strong | 0.96 | 2.22 | 2.96 | 2.22 (2.12) | 0.75 |
| | reversed, weak | 0.99 | 3.80 | 3.56 | 3.35 | 1.07 |
| – | reversed, alone | 0.92 | 3.47 | 3.28 | – | 1.06 |

- **The weak wave** has 0.38 of its share in C in A (rule: below 0.55) and
  0.73 in B (below 0.85). These hold whatever damping behind the front the
  shares assume: 0.35 to 0.41 and 0.72 to 0.74.
- **The strong wave** keeps the ceiling that it has alone (2.23,
  `wall_ac_hlld_blend_t12`).
- **In A** the weak ripple follows the model without the front's own
  steepening to t = 0.6; from 0.8 on it is two thirds of the way to the one
  with it, and the front's sum wave, at k_y of both together, all the way. The
  model has no cubic terms, which act on the weak wave at the same order.
- **In D** the weak ripple is 13% above the prediction. Half of that is what
  arrives, 0.98 at t = 0.5 against 0.87 when the wave runs alone
  (`wall_reversed_alone`): van Leer's limiter clips the crests of a wave alone,
  but on a strong wave the crests are the strong one's. The other half is not
  the strong wave's, since the wave alone has the same share. Probably the
  captured front, with 43 cells per wavelength, answers too strongly, as at
  M_A = 4, where 128 cells cut that from 10% to 2%.

### What A, D and E showed on wICE

| run | wave | arrives | k\|ζ\|/ε | linear theory | model | share |
|---|---|---|---|---|---|---|
| A, 128 cells | long, strong | 0.97 | 2.22 | 3.03 | 2.20 (2.10) | 0.73 |
| | short, weak | 0.87 | 1.05 | 3.06 | 1.09 (0.86) | 0.34 |
| D, 128 cells | long, strong | 0.97 | 2.22 | 3.04 | 2.20 (2.11) | 0.73 |
| | reversed, weak | 1.00 | 4.11 | 4.04 | 4.01 | 1.02 |
| E, 64 cells | long, strong | 0.96 | 2.23 | 2.95 | 2.22 (2.12) | 0.76 |
| | sideways, weak | 0.99 | 2.99 | 3.12 | 3.10 | 0.96 |

- **The strong wave holds down only what runs its way**: the weak one keeps 0.34
  of its linear ripple in A, 1.02 in D and 0.96 in E.
- **128 cells** change the weak share in A from 0.37 to 0.34 (model 0.35), and in
  D from 1.07 to 1.02, so most of D's excess at 64 cells is the grid's.
- **In E the front of the strong wave stays two-dimensional**: its slope is that
  of the 2D run to 0.3% at all times, its second harmonic to 1%, and its
  sidebands along z are 0.010 of it (`pairs.py --flat`).

## All angles at once

A strong critical wave holds down a weak one that runs its way, not one that runs
the other way or sideways. How close must they be? The strong wave is uniform
along z, so to first order weak waves of different k_z do not meet, and one run
(`wice6/`) holds the long wave at ε = 0.01 and six weak ones at 3·10⁻⁴ with 1.5
times its k_y, at azimuths 0 to 33.7°. In the control all amplitudes are divided
by 30: where its shares differ from 1, that is the grid.

```bash
python angles.py --check --workers 6      # the model against runs A, D and E
python make_wice6.py                      # par files and jobs
python predict_angles.py --workers 7      # before the runs: wice6/predictions.txt and .json, read-only
python make_wice6.py --test               # the par file of the GPU test, for a CPU; then --refs thins its record
wice6/submit_all.sh                       # on wICE: the GPU test, and the runs if it passes
python check_angles.py                    # the runs: angles.txt and angles.png in the output folder
```

`angles.py` is `ceiling.py`'s model with k_z. The weak wave is a linear
perturbation of the strong trapped one, which couples it only to the waves whose
k_y differs by whole multiples of its own. Each has its own dispersion relation
and its own answer of the front, so their mismatch sets the width. It gives
`ceiling.py`'s slopes for A to 2%, and shares of 1.00 to 1.01 for D and E.

The prediction, made with the code of commit `e0fa3246`, with the front's own
terms in brackets. δ is the mismatch ω_c(k_1) + ω_c(k_2) − ω_c(k_1 + k_2), and
t_1 is when the strong wave breaks:

| azimuth | 0° | 7.6° | 14.9° | 21.8° | 28.1° | 33.7° |
|---|---|---|---|---|---|---|
| δ t_1 | 0 | 0.30 | 1.15 | 2.4 | 4.0 | 5.8 |
| share | 0.42 (0.33) | 0.49 (0.42) | 0.70 (0.67) | 0.86 (0.84) | 0.91 (0.89) | 0.94 (0.94) |

- The share is halfway to 1 at 15.5° (14.7°); δ t_1 = 1 is at 13.7°.
- All waves have phase 0 at the origin at t = 0, which was chosen. It counts only
  at azimuth 0, where other phases give 0.34 to 0.47 (0.32 to 0.41). At any other
  azimuth a phase is a shift along z.
- The cells are twice as long in z. By the size of the scheme's damping that takes
  12% off the ripple at 33.7°, 5% at 28.1° and 2% at 21.8°, in both runs.

### What the runs showed

Both ran on Hortense (9552 steps in 96 minutes, 3.3·10⁵ cell updates per process
and second). Means over t = 0.6 to 1.1:

| azimuth | 0° | 7.6° | 14.9° | 21.8° | 28.1° | 33.7° |
|---|---|---|---|---|---|---|
| share | 0.370 | 0.444 | 0.656 | 0.829 | 0.907 | 0.920 |
| model | 0.42 (0.33) | 0.49 (0.42) | 0.70 (0.67) | 0.86 (0.84) | 0.91 (0.89) | 0.94 (0.94) |
| control | 1.025 | 1.024 | 1.031 | 1.037 | 1.027 | 1.021 |

- **The share is halfway to 1 at 16.1°**, or at 16.8° over the control's shares.
  Every share lies between the model's two or up to 0.02 below them.
- **In time** the wave along the strong one goes from 0.97 of its linear ripple at
  t = 0.15 to 0.3 through 0.58 at 0.45 to 0.6 to 0.34 at 0.75 to 0.9; the one at
  14.9° stays at 0.63 to 0.73 from t = 0.45, and those from 28° on at 0.88 or more.
- **The strong wave has the ceiling that it has alone**: a slope of 2.226, that of
  the 2D run (`wall_ac_hlld_blend_t12`) to 0.2% at all times.
- **The long cells along z cost nothing**: the control has 1.021 at 33.7° and 1.025
  at 0°, not the 12% less that the size of the damping gave.
- **The reading** is good to 0.03 to 0.06 in the share. With the method of
  `shock_turbulence/box.py`, which also has the strong wave's density behind the
  front, the weak waves have 0.43, 0.50, 0.69, 0.86, 0.95 and 0.98, and are halfway
  at 15.9°.
