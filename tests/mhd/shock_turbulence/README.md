# shock_turbulence: many fast waves in front of the shock

A study, not part of any test suite. The θ_Bn = 45°, M_A = 3 shock of
[`shock_wall`](../shock_wall/README.md) runs into many fast waves at once.
[`shock_wave_pilot`](../shock_wave_pilot/README.md) found that one critical
wave ripples the front up to a ceiling, where the trapped wave behind the
front breaks, and that two critical waves that run the same way along the front
share one. Here: does each k_y of a rippled front level off at its own ceiling,
or do the waves share one, when there are seven of them, and in isotropic
turbulence?

| run | inflow | rms amplitude |
|---|---|---|
| `seven` | seven fast waves at the critical angle θ_c = 79.36°, all along the same k, k_y = 2πm/L with m = 2 to 8, amplitudes ∝ k^(−1/3) (on these evenly spaced lines a k^(−2/3) spectrum). **Their phases were chosen** (below) | 0.01 |
| `strong` | turbulence: 500 fast waves, `turb_seed = 1`, isotropic in the x–y plane, \|k\|/2π from 1.5/L to 8.5/L, k^(−5/3) | 0.01 |
| `weak` | the same waves | 10⁻⁴ |
| `alone` | the shortest of the seven by itself, same amplitude, phase and set-up: the control | 0.0031 |

All are 2D, with a periodic y extent L = 0.85 and 64 cells per 0.1, the
wavelength of m = 8.5 along y. The box is 2.5 × 0.85 (1600 × 544 × 4 cells); the
front starts at x = 1.9 and is 0.19 from the inflow at the end, t = 1.2. The
amplitude is |δv| over the phase speed, and the rms amplitude the root of
Σ a²/2, as `turb_amp` in shock_wall. "Line m" is k_y = 2πm/L.

σ is the share of its time to breaking that a wave has behind it: the rate at
which it steepens, summed up over its way. On the way to the front its gradient
has grown by a factor 1/(1 − σ), and at σ = 1 it breaks. For the trapped waves,
the fast waves that stay behind the front and run along it, σ sums up the rate at
the front. The front feeds them all the time, so there σ is only a clock: when it
reaches 1, at t = 0.34 in `seven`, the largest gradient has grown by a factor of
1.3 to 1.5, and a single critical wave breaks when it is about 2. (The pilot's
σ_tr, taken a quarter of a wavelength behind the front, is 1.3 to 1.6 then.
`expectations.txt` says that a trapped wave breaks at 1; none of its numbers rest
on that.)

## The phases of the seven waves were chosen

The seven waves run the same way at the same speed, so their sum is one wave,
which steepens as a whole. With random phases it breaks before it reaches the
shock in 28% of the draws, and its σ there has a median of 0.92. The runs are
about the waves behind the front, so the phases are the first of 4000 random
sets (numpy `default_rng(11)`) for which σ at the front is at most 0.72, that of
the pilot's single wave of amplitude 0.01 and wavelength 0.1: set 10, σ = 0.675.
4.3% of the sets pass. The ripple took no part in the choice.

What random phases would do, by the model below: 0.77 of the linear ripple on
lines 5 to 8 together (0.70 to 0.84 for the first twelve sets) against 0.71 for
the chosen ones, and 0.91 (0.78 to 1.02) against 0.97 on lines 2 to 4. A single
one of the lines 5 to 8 varies by a factor of 2 to 3 from set to set.

## What to expect

[`expectations.txt`](expectations.txt) has the numbers that `expect.py` made
before the runs, [`expectations_addendum.txt`](expectations_addendum.txt) what
was added before `strong` ran and
[`expectations_addendum2.txt`](expectations_addendum2.txt) before `alone`. The
ripple is k_y|ζ|, rms over t = 0.6 to 1.1; "share" is its ratio to the linear
theory for the field that arrives.

- **`seven`: one ceiling for all.** Each of the waves sends a fast wave behind
  the front that stays there and runs along it. These run the same way at the
  same speed, so they steepen together, and the sum breaks when their gradients
  together have had the time. It becomes a sawtooth with the period of the
  long waves, in which the short ones lose most. Shares: 0.94, 1.03, 0.94, 0.95
  on lines 2 to 5 and 0.61, 0.59, 0.46 on lines 6 to 8 (0.49 on line 8 as
  `fronts.py` measures it).
- **`alone`:** line 8 has the share 0.92 by itself (0.93), twice that among the
  seven. Had each wave a ceiling of its own, lines 2 to 8 would all have 0.99 to
  0.92.
- **`strong`: no ceiling, but steep waves.** Few waves in isotropic turbulence
  are within the few degrees around the critical angle that feed the trapped
  wave, and those have random phases: its σ reaches 0.24 (along +y) and 0.31
  (−y) by t = 1.2. Every line should follow the linear theory for what arrives,
  to 2% in the rms. What arrives is not 100 times `weak`, though: all waves
  together steepen on their way in, to σ = 0.61 at the steepest place of the
  front (t = 0.74), where the gradient is 2.5 times the initial one. Elsewhere
  it is far less: the largest compression along the front grows by 1.1 to 1.3.
  The field that arrives departs from the waves as they start by 8 to 10% (rms)
  on lines 1 to 3, 18 to 24% on lines 4 to 7 and 35% on line 8. That changes the
  ripple by 2 to 7% on lines 1 to 3 and by 14 to 35% on the others, but the rms
  of no line by more than 6%. A stronger run would not reach a ceiling first: at
  `turb_amp` = 0.0165 the first waves break on their way in, when the trapped
  ones are only at σ of about 0.5.
- **`weak`:** linear.

The model is that of the pilot (`ceiling.py`), with all waves as harmonics of a
base wave of wavelength L. It leaves out the front's own quadratic terms, which
changed the ripple by 5 to 20% there, and the error of a captured front. By the
addenda that error raises the shares by 0 to 4% in the turbulence and from 0.93
to 0.96 in `alone`. For `seven` the first addendum, written when only the first
0.15 of the run had been looked at, says 1 to 6% on lines 2 to 8; the second,
written after the run, says at most 1.5%.

## What the runs showed

**`seven` and `alone`: the waves share one ceiling, as expected.** The shortest
of the seven has 0.94 of its linear ripple by itself and 0.52 among the others.
Over t = 0.6 to 1.1:

| line m | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|
| k_y\|ζ\|/0.01 | 1.06 | 1.30 | 1.30 | 1.21 | 0.70 | 0.68 | 0.41 |
| share | 0.93 | 1.05 | 0.93 | 0.94 | 0.56 | 0.54 | 0.52 |
| expected | 0.94 | 1.03 | 0.94 | 0.96 | 0.61 | 0.59 | 0.49 |
| share by itself (`alone`) | | | | | | | 0.94 |
| expected by itself | 0.99 | 0.99 | 0.98 | 0.96 | 0.95 | 0.94 | 0.93 |

(Both expected rows are the model of `expectations.txt`, without the error of a
captured front, over the linear theory as `fronts.py` takes it, which moves line
8 from 0.46 to 0.49. The first was written down in this form while `seven` ran,
when only its first 0.15 had been looked at. Of the second only line 8 was, before
`alone` ran.)

`seven`:

- Lines 5 to 8 together have the share 0.96, 0.87, 0.76 and 0.66 in the windows
  from t = 0.2, 0.4, 0.6 and 0.8 on (expected: 0.95, 0.87, 0.77, 0.68), lines 2
  to 4 have 1.00, 1.00, 0.98 and 0.97.
- The ripple itself, crests included, is that of the model to 2 to 6% (rms of the
  difference) on lines 2 to 5, to 13% on lines 6 and 7 and to 40% on line 8,
  which is 20° late (`check_seven.py`). Read from the snapshots instead, as the
  line where the density is half-way, k_y|ζ|/0.01 is the same to 0.09 (mean
  over the lines and t = 0.2 to 1.2).
- Lines 9 to 16, which get no waves at the inflow, carry 1.1 together, as much as
  line 2; the linear theory for what arrives has 0.7. That is the sawtooth: the
  model has 1.1 too. (`fronts.py` reads these lines about 10% too high.)
- **How steep:** just ahead of the front the largest compression is 1.31, 1.84,
  2.87, 1.85, 1.41 and 1.13 times that of the waves as they start, at t = 0.2 to
  1.2 in steps of 0.2 (1/(1 − σ) = 3.1 is the most that was expected). Line 8
  arrives with 0.41 of its energy: the others take it on their way in.
- **The phases were chosen.** With random ones the model has 0.77 (0.70 to 0.84)
  for lines 5 to 8 and 0.91 (0.78 to 1.02) for lines 2 to 4, and 28% of the sets
  break before the front.

`alone` (for a single wave the phase only sets when its crests arrive):

- k_y|ζ|/0.01 is 1.22, against 0.41 in `seven` (expected: 1.21, and 1.24 with the
  error of a captured front). The share is 1.01, 0.99, 0.96 and 0.93 in the same
  windows (expected with that error: 1.02, 1.00, 0.97, 0.93), where in `seven` it
  is 0.91, 0.74, 0.63 and 0.46.
- What it loses is its own: its trapped wave gets to σ = 1 at t = 0.59 and to 2
  at t = 0.97. The ripple is 4 to 5° late (expected: 4 to 6°).
- **How steep:** just ahead of the front the largest compression is 1.13, 1.31,
  1.52, 1.33, 1.18 and 1.06 times that of the wave as it starts, at the same
  times. 1/(1 − σ) is 1.11, 1.26, 1.41, 1.27, 1.15 and 1.06. The rest is the
  grid: the van Leer limiter clips the crests, which makes the flanks steeper
  (the third harmonic is 0.06 of the wave at t = 0.6, that of steepening alone
  0.03).

**`strong` and `weak`: no ceiling, as expected.** At both amplitudes every line
follows the linear theory for what arrives. Over t = 0.6 to 1.1:

| line m | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| `strong`: k_y\|ζ\|/0.01 | 0.32 | 0.37 | 0.56 | 0.36 | 0.28 | 0.29 | 0.19 | 0.16 |
| share | 1.001 | 1.021 | 1.023 | 1.022 | 1.029 | 1.032 | 1.054 | 1.040 |
| expected | 0.998 | 1.020 | 1.012 | 1.042 | 1.023 | 1.041 | 1.023 | 1.045 |
| `weak`: k_y\|ζ\|/10⁻⁴ | 0.32 | 0.37 | 0.54 | 0.38 | 0.28 | 0.29 | 0.18 | 0.16 |
| share | 1.005 | 1.012 | 1.018 | 1.025 | 1.032 | 1.039 | 1.040 | 1.050 |
| expected | 1.005 | 1.005 | 1.015 | 1.022 | 1.023 | 1.035 | 1.024 | 1.042 |
| share of `strong` over that of `weak` | 0.996 | 1.008 | 1.005 | 0.997 | 0.997 | 0.993 | 1.014 | 0.991 |
| expected | 0.993 | 1.015 | 0.997 | 1.020 | 1.000 | 1.006 | 0.999 | 1.003 |

(Expected of `weak` is the part of the grid by the first addendum, and of
`strong` that times the share of `expectations.txt`.)

- **What the shares have above 1 is the grid's part:** at half the resolution
  (`half`) it is 1.5 to 2.0 times as large.
- **No line of `strong` levels off:** the share of all lines together is 1.02 in
  each of the windows from t = 0.2, 0.4, 0.6 and 0.8 on, as in `weak`.
- The ripple itself is that of the linear theory to 3 to 9% (rms of the
  difference over the ripple) in `weak` and to 3 to 12% in `strong`. Much of that
  is a flutter of the captured front, once in the time in which it crosses two
  cells: 3 to 7% of the ripple in `weak`, 2 to 8% in `strong`. It averages out.
- **What arrives in `strong`** is as forecast. It departs from the waves as they
  start by 8, 9 and 10% on lines 1 to 3, 18, 18, 21 and 24% on lines 4 to 7 and
  35% on line 8, and the energy per line by at most 6%. That is why its ripple is
  not 100 times that of `weak`: it departs from it by 2, 6, 8, 14, 20, 14, 32 and
  34% on lines 1 to 8 (expected: 2, 4, 7, 14, 19, 15, 30 and 35%), and its rms by
  at most 8%.
- **How steep:** just ahead of the front the largest compression in `strong` is
  1.25, 1.25, 1.24 and 1.11 times that of the waves as they start, in the same
  windows (expected: 1.25, 1.26, 1.24, 1.11), and at t = 0.2 to 1.2 in steps of
  0.2 it is 1.06, 1.17, 1.09, 1.00, 1.06 and 1.08 times. In `weak` it is 1.00
  times in all windows, and 0.99 to 1.01 at those times.
- Lines 9 to 16, which get no waves at the inflow, carry 0.08 together in
  `strong`, 0.07 of which is the linear ripple of what steepening puts there.

## In space

`strong3d` is the turbulence of `strong` with waves in all directions: 2000 fast
waves (`turb_dims = 3`) of rms amplitude 0.01 in a box of 2.5 × 0.85 × 0.85 with
32 cells per 0.1 (800 × 272 × 272 cells). It has not run yet.
[`cluster/`](cluster/README.txt) has the jobs, for one A100 of wICE or one node of
Hortense, with a test before them, and [`expectations_3d.txt`](expectations_3d.txt)
with its [addendum](expectations_3d_addendum.txt) what it should show.

The same waves have run here at half that resolution, `strong3d_n16`, and at rms
10⁻⁴, `weak3d_n16` (1.1 to 1.2 h on 6 cores). `box.py` reads such a run per line
(k_y, k_z), as `fronts.py` does in 2D:

- **No line levels off.** All lines together have 1.06 to 1.07 times the ripple of
  the linear theory for what arrives, and 1.01 to 1.02 times that of a front
  captured on cells this wide, in every window from t = 0.2 to 1.1. By the length
  |k_t|L/2π, 1 to 8, the latter is 1.01 1.00 1.01 1.01 1.02 1.05 1.10 1.13, steady in
  time to 0.03, and by the angle between k_t and y 1.01 to 1.02. In `weak3d_n16` each
  of these is the same to 0.01, so the excess on the shortest lines, of 17 to 20
  cells, is the scheme and not the amplitude.
- **The error of the captured front is that of the plane:** C = −0.33 − 0.16i −
  (0.08 + 0.06i) cos φ + (0.00 + 0.01i) cos 2φ for waves that run along the
  front at the angle φ from y (`box.py --fit`, lines with 30 or more cells per
  wavelength; `weak3d_n16` has the same to 0.01). In the plane, where φ is 0 or 180°,
  the same fit gives −0.30 − 0.14i − (0.08 + 0.02i) cos φ at this resolution and
  −0.32 − 0.16i − (0.05 + 0.04i) cos φ at twice that (`half`). So it is of first order
  in the cell size, and for waves along z it is the mean of those along +y and −y.
- **No wave breaks.** The trapped waves get to σ = 0.51 at 0.02 behind the front by
  t = 1.15 (theory: 0.50, and 0.62 at the front by t = 1.2), and just ahead of the
  front the largest compression is 1.00 to 1.18 times that of the waves as they
  start, at t = 0.2 to 1.2 in steps of 0.2 (`weak3d_n16`: 0.86 to 1.03).
- **16 cells cost the short waves much:** the energy that arrives is 0.99 0.97 0.96
  0.92 0.89 0.83 0.76 0.71 of that of the waves as they start, in both runs to 0.01.
  In the plane the same resolution leaves 0.97 0.96 0.94 0.91 0.84 0.76 0.69 0.58.

`steep3d` is the box of `strong3d` at rms 0.02. No wave should break on its way in
there (σ up to 0.92), while the trapped ones get to σ = 1.24 by t = 1.2, and a
critical wave holds the front at a ceiling from about 1 on. `steep3d_n16` has the
same waves at 16 cells per 0.1, to be held line by line against `weak3d_n16`: per
unit of amplitude the two differ only by what the amplitude does, as the scheme
does the same to a linear wave in both (`box.Against`).
[`expectations_steep3d.txt`](expectations_steep3d.txt) has what each should show,
per ring, per line and in time, written before either ran.

`steep3d_n16` has run (1.8 h on 4 cores). Against `weak3d_n16`:

- **No line levels off.** The ripple over that of a captured front for what
  arrives is, by |k_t|L/2π from 1 to 8, 0.998 0.994 1.005 1.000 0.998 0.985
  0.996 1.003 times that at 10⁻⁴, and 0.99 to 1.02 in each window from t = 0.2 to
  1.05. That is within 0.014 of the expected (rms 0.005). The 12 lines of 5 to 8
  at 52 to 68° from y, where the trapped waves have the largest σ, have 0.99 1.02
  1.02 1.02 in time. At t = 1.05 to 1.15 the lines 5 to 8 together are down to
  0.966, but `strong3d_n16`, with half the σ, has 0.974 there.
- **The trapped waves do not steepen,** though they get to σ = 1.06 at 0.02 behind
  the front by t = 1.15 (theory: 1.00): their largest gradient is 0.93 of that of
  the linear theory, as at 10⁻⁴ (`outlook.py --run`).
- **A ceiling would show at this resolution.** In `seven_n16` the seven critical
  waves (phases chosen) have the same σ in the same time, at rms 0.003. Over the
  same at 10⁻⁴ their lines 5 to 8 have 0.99 0.95 1.01 0.69 at t = 0.8 to 1.05, and
  their largest gradient is 0.74 of the theory's against 0.67. So σ is a clock
  for critical waves that run the same way, not for waves in all directions.
- **The amplitude moves single lines,** up as often as down: 107 of the 110 have
  0.84 to 1.30 times their ripple at 10⁻⁴, which was expected line by line to
  0.028 (rms). The other three, with next to no wave of their own, have 3.0 to
  3.7 (expected: 2.2 to 3.0). The change is 0.17 of the ripple, twice that in
  `strong3d_n16`.
- **No wave breaks on its way in:** the largest compression just ahead of the
  front is 1.05 to 1.35 times that of the waves as they start.

At 16 cells per 0.1 much of a ceiling is gone ([below](#many-critical-waves)), so
only `steep3d` itself, which has not run yet, can tell whether turbulence has one.
It and `weak3d`, the same waves on the same cells at rms 10⁻⁴, are set up for
Hortense ([`cluster/`](cluster/README.txt)), and `steep.py` puts the one over the
other next to the forecast. Before they run:

- **The forecast stands as it is.** With 0.55 of the damping behind the front, as
  the linear twins of the critical waves have it at 16 cells, the size and the share
  of a ring change by 0.001 at most, and those of the lines by 0.002 (rms).
- **A ceiling per direction would take 0.01 at most** of the ripple of the lines 5 to
  8 away. By the linear theory σ at the front is 0.32 at t = 0.9 (rms over the
  front, in the direction where it is largest), against 0.92 in `round` and 2.1 in
  `fan`. In the forecast `round` loses 0.06 there, and 0.015 at half its amplitude.

## Many critical waves

Critical waves that run the same way along the front share one ceiling (`seven`),
and two that run 16° apart are halfway free of each other (`wice6` in
[`shock_wave_pilot`](../shock_wave_pilot/README.md)). So the strength of the
critical waves per direction along the front should count, not that of all of them
together. Three runs with many critical waves, and their linear twins, in the box
and on the grid of `strong3d`:

| run | waves | rms amplitude |
|---|---|---|
| `fan` | the 21 critical waves within 16° of +y | 0.01 |
| `crowd` | the waves of `fan`, as strong as there and with the same phases, and as strong ones in all other directions: 216 | 0.0330 |
| `round` | the waves of `crowd`, together as strong as `fan` | 0.01 |
| `fan_weak`, `round_weak` | those of `fan` and of `round`, the twin of `crowd` too | 10⁻⁴ |

If the strength per direction counts, the waves of `fan` keep the same share of
their linear ripple in `crowd`, and more in `round`. If that of all waves together
counts, `round` is as `fan`, and `crowd` is lower. What the 21 waves of `fan` keep at
t = 0.6 to 1.1, by |k_t|L/2π, and what was expected of them before any of the runs
([`expectations_crowd.txt`](expectations_crowd.txt)):

| | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 2 to 4 | 5 to 8 |
|---|---|---|---|---|---|---|---|---|---|
| `fan` | 1.00 | 0.93 | 0.79 | 0.83 | 0.83 | 0.70 | 0.66 | 0.891 | 0.767 |
| expected | 1.00 | 0.94 | 0.80 | 0.84 | 0.84 | 0.72 | 0.71 | 0.894 | 0.787 |
| `crowd` | 0.99 | 0.84 | 0.75 | 0.78 | 0.76 | 0.56 | 0.66 | 0.845 | 0.697 |
| expected | 0.99 | 0.83 | 0.75 | 0.77 | 0.76 | 0.58 | 0.70 | 0.844 | 0.709 |
| `round` | 1.03 | 1.01 | 0.94 | 0.92 | 0.95 | 0.87 | 0.86 | 0.980 | 0.898 |
| expected | 1.03 | 1.00 | 0.95 | 0.93 | 0.97 | 0.89 | 0.90 | 0.983 | 0.921 |

**It is the strength per direction:**

- **Spread over all directions, waves hold the front down much less.** Those of
  `round` are together as strong as those of `fan`, but the 21 keep 0.089 and 0.131
  more of their ripple (expected: 0.089 and 0.133), 20 of them more than in `fan`.
- **Ten times the energy in other directions takes only 0.045 and 0.070 away**
  (expected: 0.050 and 0.079). If it all counted it would be 0.21 and 0.15.
- **Between the two answers** `round` is 0.90 and 0.74 of the way from the strength of
  all together to that per direction, and `crowd` 0.78 and 0.53 (expected: 0.9 and
  0.8, and 0.8 and 0.5). So for the short waves those outside the fan still count, in
  `crowd` for half, and mostly those next to it: in the forecast the waves between 16
  and 32° from +y make 0.6 of what `crowd` loses against `fan`. The two answers are
  what a fan of 0.303 and of 3.3 times the amplitude would keep, 0.990 and 0.944, and
  0.682 and 0.617: from the program of the forecast, with the damping of its addendum
  (below), run after AGILE's.
- **All directions are held down alike.** All 216 waves of `crowd` keep 0.834 and
  0.720, those of `round` 0.964 and 0.914. By 30° of azimuth, all rings together, it
  is 0.707 to 0.811 and 0.915 to 0.948.
- **The shares fall from the start on:** on the rings 5 to 8 they are 0.94 0.86 0.80
  0.75 in `fan`, 0.87 0.77 0.75 0.69 in `crowd` and 0.97 0.94 0.93 0.88 in `round`, for
  t = 0.2 to 0.4, 0.4 to 0.6, 0.6 to 0.8 and 0.8 to 1.05.
- **The forecast holds** to 0.003 on the rings 2 to 4. On the rings 5 to 8 the runs
  are below it, as it said: `fan` by 0.021 and `crowd` by 0.012, where up to 0.05 was
  written down, and `round` by 0.023, where it was 0.01 to 0.02. Wave by wave, where
  the 21 have shares from 0.35 to 1.09, it is off by 0.044, 0.030 and 0.029 (rms), and
  about the shift of their ring by 0.027, 0.022 and 0.016 (written down: 0.05, 0.05
  and 0.02).
- **Read from B_y instead of the mass** the shares on the rings 5 to 8 are lower, 0.714
  in `fan`, 0.609 in `crowd` and 0.866 in `round`, 0.05 to 0.10 below the forecast, and
  the runs differ by more: `round` less `fan` 0.152, `crowd` less `fan` −0.105. The mass
  is the better one. Three cells behind the front the waves that are fitted further back
  are off by what would move it by 0.07 of its ripple in `fan`, 0.14 in `crowd` and 0.06
  in their twins for the density, but by 0.18, 0.26 and 0.07 for B_y. With 3 to 8 cells
  left out of the fit the shares by the mass change by 0.015 at most.

`crowd.py` prints the shares per ring, by azimuth, in time and wave by wave, and draws
`crowd.png`.

`critical.py` makes the waves: one towards every line (m_y, m_z) of the box with
1.5 ≤ |m| < 8.5, |m| = |k_t|L/2π, at the critical angle of its own azimuth, so
that each leaves a fast wave behind the front that stays there. The amplitude goes
as |m|^(−5/6), which summed over a ring of |m| is the spectrum of `seven`, and the
phases are the first that numpy's `default_rng(3)` gives: not chosen. By the
forecast other phases change `fan` by 0.05 and 0.04 and `round` less `fan` by 0.03
and 0.04 (rms over six seeds). Of the six this one has the smallest difference
between the two on the rings 2 to 4, and the second smallest on 5 to 8.
[`critical_fan.txt`](critical_fan.txt) and [`critical_all.txt`](critical_all.txt)
are the lists that the runs read (`turb_file` of shock_wall). The front records all
220 lines with |m| ≤ 12 (`front_lines`), also those that get no wave.

- **At 16 cells per 0.1 two thirds of the difference on the short waves is gone.**
  `fan_n16`, `round_n16` and their twins have the same waves, but for the two
  towards (6, ±6): their wavelength of 0.099 is 15.8 cells there. The 21 waves keep
  0.928 and 0.865 in `fan_n16`, 0.976 and 0.909 in `round_n16`. The forecast
  ([`expectations_crowd_n16.txt`](expectations_crowd_n16.txt)) was further off
  there: 0.075 and 0.059 too high on the rings 5 to 8, where 0.04 and 0.02 were
  written down as the most.
- **Among many waves the scheme damps less than a lone wave loses.** On the rings 5
  to 8 the 21 waves have 1.02 times the ripple in `round_weak` that they have in
  `fan_weak`, and at 16 cells 1.14 times. The forecast damps the waves that stay
  behind the front as a lone one is damped in a periodic box. The linear twins at 16
  cells ask for 0.52 and 0.54 of that (`trapped.py`), and a second forecast for 32
  cells, with 0.55 of it, was written down before the runs there were read
  ([`expectations_crowd_addendum.txt`](expectations_crowd_addendum.txt)): 0.770,
  0.692 and 0.913 for the 21 waves of `fan`, `crowd` and `round` on the rings 5 to 8.
  The runs are within 0.015 of it, and wave by wave to 0.02 to 0.03 (rms). Its other
  number is not borne out: the twins should have had 1.034 times the ripple of the
  linear theory of a captured front, and have 1.015 and 0.997. By direction it goes
  from 1.02 towards +y to 0.97 towards −y, which the damping does not do: that theory
  is off by as much as the damping changes there.

## The linear theory for other turbulence

`outlook.py` has the linear theory for turbulence as that
of `strong` (rms 0.01, the same spectrum, to t = 1.2) of one kind of wave, in the
plane x–y (500 waves) or in space (2000). Medians of twenty draws:

| waves | k_t\|ζ\|/0.01 | the same at equal energy, over that of fast waves in space | σ of fast waves at the front | σ behind the front |
|---|---|---|---|---|
| fast, in the plane | 0.95 | 0.76 | 0.65 | 0.46 |
| fast, in space | 1.31 | 1 | 0.48 | 0.71 |
| Alfvén, in the plane | 0 | 0 | | 0 |
| Alfvén, in space | 0.25 | 0.48 | | 0.15 |
| slow, in the plane | 0.48 | 0.83 | | 0.17 |
| slow, in space | 0.38 | 0.85 | | 0.16 |
| entropy, in the plane | 1.04 | 1.00 | | 0.29 |
| entropy, in space | 1.18 | 1.13 | | 0.34 |

- **In space too the first waves should break on their way in, but not by much:**
  at rms 0.021 (0.017 to 0.022), while the trapped ones get to σ = 2 at 0.028
  (0.021 to 0.035). That is the order in 19 of the 20 draws. In the plane it is
  0.015 against 0.044, in all 20. And this theory has the σ of the trapped waves
  too low where the waves arrive steepened: in `strong` it gets to 1.2 to 1.3
  times the theory's along −y, to 1.0 to 1.1 times along +y. So in space the two
  may well break at the same amplitude, and isotropic turbulence should not show
  a ceiling of its own. That needs critical waves, as in `seven`, or an inflow so
  close to the front that the waves arrive young.
- **Alfvén waves need 3D.** With k in the plane of B and the normal they do not
  move the front at all. In space they ripple it a fifth as much as fast waves of
  the same amplitude, and half as much at the same energy, which is what
  `turb_mix` divides.
- **What of this is checked:** the ripple of each kind of wave in 3D (run `space`,
  `space.py`). In a box of 0.975 × 0.3 × 0.3 (27 to 58 cells per wavelength, to
  t = 0.4) eight waves of amplitude 10⁻⁴ came in at once, each with its own
  (k_y, k_z): a fast, four Alfvén, two slow and an entropy wave. Their ripples are
  0.93 to 1.03 times those of the theory, and that of the Alfvén wave in the plane
  is 0.001 of its amplitude. In 2D the gradient of the trapped waves, which σ sums
  up, is that of the theory to 3 to 7% (rms) in `weak` and to 22 to 30% in
  `strong`, whose waves change on their way in (`outlook.py --run weak strong`),
  and in 3D, at 16 cells, to 20 to 23% in `weak3d_n16`, 24 to 26% in
  `strong3d_n16` and 31 to 32% in `steep3d_n16`. No 3D run of turbulence has gone
  on until a wave breaks.

## Checks

- **The upstream** of `weak` (`inflow.py`) against the exact sum of its waves: the
  rms difference is 0.0036, 0.0053, 0.0052, 0.0039 and 0.0026 of the rms at
  t = 0.2 to 1 in steps of 0.2. It grows with the way from the inflow: at t = 0.4
  from 0.001 in the first 0.15 to 0.008 in the last 0.15 before the front. The
  amplitude over the exact one, in six bands of |k| over the whole upstream, is
  then 0.9999, 0.9998, 0.9997, 0.9996, 0.9991 and 0.9976, and the shortest waves
  run 0.5° ahead.
- **The spectrum** of the waves of `strong` and `weak` against the isotropic
  k^(−5/3): the share of a² on lines 0 to 8 is 0.118 0.270 0.291 0.140 0.076
  0.048 0.030 0.020 0.008, asked for 0.118 0.280 0.286 0.135 0.077 0.048 0.030
  0.018 0.008. In |k|, in six equal steps of ln|k|, they have 0.75, 1.26, 1.06,
  0.97, 1.05 and 0.95 of what was asked for: moving k_y to the lines of the box
  shifts the longest waves (the mean over many seeds is 0.76, 1.27, 1.03, 0.97,
  1.04 and 0.99). The plasma of `weak` has these shares at every distance from
  the inflow; over the whole upstream it keeps the energy of a line to 0.999
  (lines 0 to 4) to 0.992 (line 8).
- **div B** of `weak` over |k||δB|: rms 0.0009, largest 0.02. In `strong`, whose
  waves steepen, up to 0.007 and 0.07.
- **Ranks:** 1, 3, 4 and 6 ranks and both layouts of the fluxes give the same bits
  in the log and the snapshots, and the record of the front to 3·10⁻¹⁴. Another
  block size changes the snapshots by as little.
- **One wave** of the turbulence against the same wave given explicitly
  (`wave_*`), for all four kinds: the same to 4·10⁻¹⁴ at t = 0.1. Without
  turbulence the tests of shock_wall give the same bits as before.
- **Cost** per step on a CPU: the box of the runs takes 4.1 s on one rank without
  waves and 4.2 s with 50, 200 or 500. The host first adds up the waves that share
  (k_y, k_z), so their sum itself takes less than 0.01 s; the rest is that a
  uniform upstream updates faster. In space, 96 × 272 × 272 cells take 1.6 s on 6
  ranks without waves and 1.7 s with 2000. A GPU adds up every wave in every ghost
  cell of the inflow, two layers, ten times per step.
- **Is the inflow steady?** Yes. In windows of 0.2 the rms just ahead of the
  front is 0.96, 1.06, 1.02, 0.90, 0.97 and 0.98 of its mean over all phases, and
  with random phases 90% of such windows lie between 0.89 and 1.11. The energy of
  a single line changes by up to a factor of 2 from window to window, as with
  random phases: that is the beating of its waves (`half`: the waves of `weak` at
  half the resolution).
- **The start of the run is in the linear theory.** At t = 0 the waves fill the
  upstream up to the front, so B_n jumps there. The jump stays in the plasma
  where the front started, as a sheet of div B that pushes along B and ripples
  the front. In the snapshots of `strong` it is at x = 1.9, at t = 0.2 with
  0.885, 0.618 and 0.342 of its first strength on lines 1 to 3; the divergence
  cleaning, a diffusion with 2 c_h Δx, gives 0.887, 0.619 and 0.340. With it
  (`fronts.Theory.solve`, no free parameter) line 1 of `strong` differs
  from the linear theory by 0.003 (rms of k_y|ζ| over the rms amplitude, t = 0.1
  to 0.2), without it by 0.07. At t = 0.6 to 1.1 it still makes 3% of the ripple
  of line 1, and nothing on lines 3 to 8. Without it `fronts.Theory` is the sum
  of the `SwitchOn` responses of all 500 waves, to 0.001 on lines 3 to 8.
- **Changed after a look at `strong`,** and before `weak` ended: that sheet came
  into the theory, and the waves behind the front are read over a shorter stretch
  where a line has many (`WINDOW` in `fronts.py`). Without the two changes lines 1
  and 2 have the shares 1.04 and 1.04 in `strong` and 1.04 and 1.03 in `weak`; the
  others change by at most 0.01.
- **How well `fronts.py` reads a ripple,** on fields with a known one: the linear
  waves of `weak` to 0.3% on every line; the seven waves of the model to 0.4% on
  lines 2 to 5, 2 to 3% too high on lines 6 to 8 and about 10% on lines 9 to 16.

## Run

With `AGILE_DIR` set and the venv active:

```bash
./run_study.sh                    # the four runs, one after another: 1.5 to 2 h each on 6 cores
python fronts.py > results.txt    # the tables, and the figure ripple.png
python check_seven.py             # the seven waves against the model
python inflow.py ../output/shock_turbulence/weak
python outlook.py > outlook.txt   # waves in space and of other kinds: 10 minutes on 6 cores
./run_study.sh half space         # the checks: weak at half the resolution, a small 3D box
python space.py > space.txt       # the ripple of each kind of wave in that box
./run_study.sh strong3d_n16 weak3d_n16    # strong3d at half its resolution: 1.1 to 1.2 h each on 6 cores, 3 GB
python box.py strong3d_n16 weak3d_n16     # their tables, and a figure in each folder; without a name: strong3d
./run_study.sh steep3d_n16                # the same waves at rms 0.02, and what the amplitude does to each line:
python box.py steep3d_n16 --against weak3d_n16 --expect expectations_steep3d.txt
python steep.py steep3d_n16               # that next to the forecast, per ring and in time; without a name: steep3d
./run_study.sh seven_n16 seven_n16_weak   # what a ceiling looks like at that resolution: 3 minutes each
python fronts.py seven_n16 seven_n16_weak
python critical.py                        # the lists of critical waves that fan, crowd and round read
./run_study.sh fan_n16 fan_weak_n16 round_n16 round_weak_n16   # 1.1 to 1.2 h each on 6 cores; without _n16: cluster/
python crowd.py                           # what the waves of the runs that have ended keep of their linear ripple; crowd.png
python trapped.py                         # the damping that their twins have, and the runs next to the forecast for it
```

- `make_runs.py` writes the par files. `fv_face_flux = 'shared'` and
  `fv_max_batch = 1` give the same bits as the defaults, and with blocks of
  64 × 32 × 4 in half the time on a CPU.
- `fronts.py` reads the record of the front. Per line it gives the ripple, and
  the linear theory for the field that arrives, recorded 8 cells ahead of the
  front and carried to it by the linearised equations. The theory for all waves
  of a line together is one integral over the frequency, so nothing has to tell
  60 waves on one line apart.
- `check_seven.py` holds `seven` and `alone` against the model of the
  expectations, ripple against ripple.
- `inflow.py` compares the upstream plasma with the exact sum of the waves.
- `space.py` holds the ripples of the eight waves of `space` against the linear
  theory.
- `outlook.py` has the linear theory for turbulence that has not run;
  `--run RUN` holds the trapped waves of a run against it.
- `box.py` is `fronts.py` for a run in space. `--fit` gives the error C of the
  captured front that the run asks for, on its lines with 30 or more cells per
  wavelength; `--against` what the amplitude does to each line.
- `steep.py` has the numbers of `--against` for `steep3d` over `weak3d` per ring and
  in time, next to the tables of `expectations_steep3d.txt`, and draws them.
- `crowd.py` reads `fan`, `crowd` and `round` wave by wave over their linear twins,
  next to the expectations. It tells the two waves of a line, m and −m, apart by
  their frequencies.
- `trapped.py` has how strongly the scheme damps the waves behind the front of the
  linear twins, and the tables of `crowd.py` next to the forecast of the addendum.
- [`cluster/`](cluster/README.txt) has the jobs of the runs in space at 32 cells
  per 0.1, `fan`, `crowd`, `round` and their twins, `steep3d`, `weak3d` and
  `strong3d`, and the test that goes before them: the turbulence on that machine
  against the same runs on a CPU here, in 3D and on a GPU in 2D too (the record of
  the front to 10⁻⁶ of the ripple's signal, the upstream digit by digit), and the
  time per step. The turbulence has not run on a GPU yet: all numbers here are from
  CPUs.
