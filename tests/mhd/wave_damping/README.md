# wave_damping: the numerical damping of a fast wave

This study measures the damping and dispersion that the scheme gives a
fast wave, with no shock present. It is the baseline for reading the
shock–wave runs ([`../shock_wave_pilot`](../shock_wave_pilot/README.md)
and after). It is not part of any test suite.

One fast wave (λ = 0.1) runs in a uniform plasma in a periodic box, to
t = 2:

| | |
|---|---|
| plasma | the upstream or the downstream state of the θ_Bn = 45°, M_A = 3 shock. Each moves across the grid as in `shock_frame` with `shock_speed = -u2`: the upstream at 1.93 along x, the downstream at 0.29 along y |
| wave | k in the x–y plane at the critical angle θ_c = 79.36° to x: the incident wave of the θ_c runs |
| amplitude | ε = `wave_amp` = 10⁻⁴ (`*_e00001`), which measures the scheme alone; 10⁻³ (`*_e0001`, N = 32); and 0.01, the shock runs' amplitude, which breaks by t = 0.45–0.81 |
| grid | 32, 64 and 128 cells per wavelength on the shock runs' grid: one wavelength of k_y in N cells across y, dx = dz within 0.5% of λ/N, the box one wavelength of k_x long, 4 cells in z |
| scheme | `hlld_blend`, van Leer, `threestep`, with the shock runs' time step at each resolution. A smooth wave never sets the shock weights, so the flux is HLLD's |
| checks | the plasma at rest on the grid, at N = 32 (`*_rest`): what the flow adds. The fast wave that the shock transmits at θ_c, in the downstream state, at N = 32 and 64 (`trans_*`) |

## Run

With `AGILE_DIR` set and the venv active:

```bash
STREAMS=2 NP=3 ./run_damping.sh   # build, write the par files, run all, analyse
./run_damping.sh up_n32 down_n32  # or only some
```

Everything goes to `../output/wave_damping/<run>/` (`OUTDIR`). On 3 cores a
run at N = 32 takes 3 minutes, at N = 64 20–35 minutes, and at N = 128
about 3 hours. On an M1 Pro, `STREAMS=2 NP=3` keeps both runs on the six
performance cores; a rank on an efficiency core holds back its whole run.

## How it is measured

Every 0.01 in time, `mod_usr.fpp` sums the Fourier components at k, 2k and
3k of every primitive variable and ψ over the box and writes them to
`<run>_fourier.txt`, so a run keeps only its first and last snapshot.
`damping.py` projects the components at k on the left eigenvectors of the
linearised equations (`shock_waves.matrix`), which gives the wave's complex
amplitude a(t) apart from the other modes. It fits |a| ∝ e^(−νt) over
0.2 ≤ t ≤ 2, over t ≤ 0.5 and over the last 0.5, and the drift of the
phase against the exact frequency. The harmonics separate the causes of a
loss: |a_2k|/|a_k| grows as ε, which is steepening, and |a_3k|/|a_k| is
the same at every ε, which is the limiter clipping the crests. A run that
breaks is compared with the inviscid simple wave (`inviscid`). It writes
`damping.txt` and `damping.png` to `OUTDIR`.

## Results

### The scheme alone (ε = 10⁻⁴)

The damping rate ν per unit time of a young wave (fit over t ≤ 0.5) and of
an old one (over the last 0.5). The transmitted wave has 0.89 N cells per
its own wavelength.

| N | ν upstream | ν downstream | ν transmitted | lost per period | \|a\| at t = 1, up / down | phase speed error, up / down |
|---|---|---|---|---|---|---|
| 32 | 0.36 → 0.39 | 0.53 → 0.55 | 0.51 → 0.54 | 2.3–2.7% | 0.69 / 0.59 | +1.0e-3 / +1.4e-3 |
| 64 | 0.042 → 0.073 | 0.063 → 0.100 | 0.062 → 0.099 | 0.27–0.49% | 0.952 / 0.927 | +3.6e-4 / +4.0e-4 |
| 128 | 0.0048 → 0.0084 | 0.0072 → 0.013 | | 0.03–0.06% | 0.994 / 0.992 | +1.3e-4 / +1.4e-4 |

- A young wave's ν falls as N^−3.1, between each pair of resolutions and
  for all three waves. So at one cell size harmonic n of a wave is damped
  n^4.1 times as fast as its fundamental. Up to t_b/2 the second harmonic
  at ε = 0.01 loses that much, to 2% at N = 64 and 0.3% at 128.
- ν grows with the wave's age because the van Leer limiter clips the
  crests. The third harmonic grows to 0.11 of the fundamental and stays
  there, and ν grows with it, from its value over the first 0.1 by 1.5
  times at N = 32 and 2.3 times at 64 (right column of `damping.png`).
  The clipping takes t ≈ 0.25 at N = 32, 1.2 at 64 and about 4 at 128, so
  at 128 it is half done by t = 2. Give ν with the wave's age: a fit over
  0.2 ≤ t ≤ 2 mixes the two and falls only as N^−2.6 from 32 to 64.
- The run's wave is faster (a positive phase speed error, ∝ N^−1.5). By
  t = 2 it is ahead by 11° / 20° at N = 32, 4° / 6° at 64 and 1.4° / 2.1°
  at 128.
- The flow adds little: with the plasma at rest on the grid (N = 32,
  ε = 0.01), ν is 4% (upstream) and 8% (downstream) smaller.
- The other modes at k stay below 1.1e-3 (N = 32), 2.3e-4 (64) and 7e-5
  (128) of a(0).

### Steepening (ε = 0.01)

- At ε = 0.01 the wave breaks (steepens into a shock) at t_b = 0.81
  upstream, 0.59 downstream and 0.45 for the transmitted wave. That is
  t_b = 1/(|k| Δλ), Δλ the amplitude of the wave's characteristic speed
  over it, so t_b ∝ 1/ε.
- Until then it is the simple wave (Fubini), with σ = t/t_b. Its second
  harmonic, |a_2k|/|a_k| = J₂(2σ)/(2J₁(σ)), is 0.0615 upstream and 0.0848
  downstream at t = 0.1; N = 128 gives 0.0617 and 0.0851, N = 64 2–4%
  less (the scheme damps the harmonic). The fundamental keeps 2J₁(σ)/σ
  times what the scheme alone leaves of it (the ε = 10⁻⁴ run): the two
  losses multiply, to 0.6% at N = 64 and 128.
- After t_b the shocks set the loss through their jumps, whatever
  dissipation forms them, so the scheme's own damping no longer adds. The
  fundamental follows the inviscid solution (Blackstock 1966, which tends
  to the sawtooth's 2/(1 + σ)) to 1% at N = 128 and 4% at N = 64. At
  t = 2 it is 0.569 and 0.563 upstream (N = 64, 128) against 0.566, 0.460
  and 0.445 downstream against 0.450, and 0.373 for the transmitted wave
  (N = 64) against 0.367. At N = 32 it ends 19–30% below.
- So the loss at ε = 0.01 is physics, and 64 cells per wavelength get it.
  It is larger than the scheme's: at N = 64, |a| at t = 1 is 0.79
  upstream, 0.70 downstream and 0.61 for the transmitted wave, against
  0.93–0.95 at ε = 10⁻⁴. And it hardly depends on N: the fitted ν falls
  as N^−0.1 to N^−0.4 from 32 to 64, and not at all from 64 to 128.
- What 64 cells miss are the harmonics, with 32 and 21 cells per their
  wavelength. By t = 2 the inviscid wave has |a_2k|/|a_k| = 0.49–0.50 and
  |a_3k|/|a_k| = 0.32–0.33, the sawtooth's 1/n; N = 128 gives 0.48 and
  0.30, N = 64 0.39–0.43 and 0.13–0.15.
- ε = 10⁻⁴ steepens too, but only to |a_2k|/|a_k| = 0.011–0.014 by t = 2
  (N = 128), which takes about 10⁻⁴ of the fundamental.

### For the shock runs at 64 cells per wavelength

- The incident wave of the θ_c runs is at most 0.47 old when it reaches
  the shock. It arrives up to 2% low from the scheme and, at ε = 0.01, up
  to 4% lower in the fundamental from steepening (0.3% at ε = 0.0025).
- The fast wave that the shock transmits at θ_c (57 cells per its
  wavelength) is damped at 0.062, rising to 0.099 as it ages: one emitted
  at t = 0 has lost 7% by t = 1.
- So by t = 1 the scheme alone can leave a θ_c run up to 9% below the
  linear theory: 2% in what reaches the shock, and up to 7% more in the
  transmitted wave. At 128 cells per wavelength it is about an eighth of
  that. The pilot's θ_c run at ε = 0.0025 is within this: over t ≥ 0.5 its
  ripple and its transmitted fast wave are 0.97 of the switch-on theory.
- At ε = 0.01 they are 0.80 and 0.77, and the rest is the wave's
  nonlinearity. At θ_c the transmitted wave keeps growing at the shock,
  and at amplitude A it breaks after t_b ≈ 0.45 · (0.01/A). Once it has
  grown past ε it breaks within a few tenths, which fits the pilot's
  departure from the theory from t ≈ 0.4. 64 cells get a plane wave's
  breaking right (above), so that departure is physics, not the scheme.
