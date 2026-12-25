# shock_frame: an MHD fast shock at rest, in its own frame

The same shock as [`../shock_wall`](../shock_wall/README.md), run in the
shock's normal incidence frame instead of against a wall. Upstream plasma
flows in at x = xprobmin1 with velocity (u1, 0, 0), crosses the shock at
`x_shock0` and flows out at x = xprobmax1 with the downstream velocity
(u2, vy2, 0). The run starts from the exact Rankine-Hugoniot jump, and the
shock stays where it starts. A sponge layer in front of the outflow
boundary relaxes the plasma to the exact downstream state, so that what the
shock emits leaves the domain.

```fortran
 &usr_list
   n_up     = 5.0d0      ! cm^-3   (defaults: solar wind at 1 AU)
   t_up     = 1.0d5      ! K
   b_up     = 5.0d0      ! nT
   l_unit   = 1.0d4      ! km, unit of length
   theta_bn = 45.0d0     ! angle between B and the shock normal x (degrees)
   mach_a   = 3.0d0      ! Alfven Mach number of the shock, upstream frame
   x_shock0 = 0.25d0     ! where the shock sits (default: 1/4 of the domain)
   sponge_width  = 0.25d0  ! the sponge layer before the outflow (default
                           ! 1/4 of the domain; 0: none)
   sponge_efolds = 2.0d0   ! e-folds a fast wave is damped by crossing it
   shock_speed   = 0.0d0   ! the shock's velocity on the grid (0: at rest)
 /
```

The outflow boundary is zero-gradient (`typeboundary_max1 = 8*'cont'`), and
the sponge layer is a user source term, so `agile.par` sets
`mhd_source_usr = T`. The waves of `shock_wall` (`wave_mode`, `wave_amp`,
`wave_k`, `wave_dir`, `wave_front`, ..., several at once too) work the same
here; see the top of `mod_usr.fpp` for the physics.

## Run

```bash
make arch=gnu                  # OPENACC=1 / OPENMP=1 for GPUs
mkdir -p output
mpirun -np 4 ./agile -i agile.par
```

At `time_max` the run compares itself with the exact steady state
(`check_rh`): every cell between the shock and the sponge layer, and
upstream, within `rh_tol` of the exact state, and the shock within
`drift_tol` cells of `x_shock0`. That needs `time_max` long enough for the
start-up error to leave through the sponge layer; the run prints when that
is. With a wave in the inflow, it checks the incident wave instead (as in
`shock_wall`) and the shock position.

## Plot

The Python tools are those of `shock_wall`, which read the frame from the
par files (the boundary at xprobmax1: a wall there has `'asymm'` momentum;
`--frame shock` overrides it):

```bash
python ../shock_wall/shock_rh.py -i agile.par
python ../shock_wall/plot_shock.py -i agile.par output/shock_frame00*.dat
python ../shock_wall/shock_waves.py -i agile.par -i wave.par
python ../shock_wall/plot_waves.py -i agile.par -i wave.par output/wave0*.dat --tmin 1 --quiet
```

The waves the shock emits leave the domain, so the downstream becomes
periodic and a run can be analysed over many wave periods. `plot_waves.py
--tmin` sets where that starts; it prints the coherent mean of each mode's
complex amplitude and, with `--reflected yes` (the default here), the
backward fast wave the outflow sends back. Once the downstream is
periodic, `--steady` compares it with the steady response, which costs
less over a long run than the default switch-on response.

## A shock at rest locks to its cell

A shock at rest sits at one position within its cell, and what it emits
depends on that sub-cell position, not on the resolution. At normal
incidence (fast wave, theta_Bn = 45, M_A = 3, eps = 0.01) the entropy wave
comes out at 0.70-1.79 of the linear theory and the backward slow wave at
0.75-1.9, at 256 and 512 cells per unit length alike, while the shock's
oscillation and the transmitted fast wave stay within 0-20%. At oblique
incidence the ripple and slow+ of a fast wave come out at about 0.6. This
is the slowly-moving-shock error of shock capturing (Roberts 1990; Arora &
Roe 1997).

A shock that crosses the grid does not have it. `shock_speed` moves the
frame so that the shock runs toward the inflow; at shock_speed = -u2 (the
downstream at rest, as in `shock_wall`) the waves come out at 0.8-1.15 of
the theory, as in the wall frame but with nothing reflected. Slower drifts
keep part of the error (entropy 0.77 at -0.3, 0.92 at -1.0). The domain
must hold the shock's path, x_shock0 + shock_speed t, up to `time_max`.

**What to use:** the shock at rest for long time series of its motion and
the transmitted fast wave; a moving shock (shock_speed of about -u2, or
`shock_wall`) whenever the entropy or slow waves or an oblique ripple
matter. HLL damps the emitted waves (entropy 0.43 against HLLD's 0.94 in
the wall frame), so these runs use HLLD.

## The steady shock

The start-up error leaves through the sponge layer by t ~ 0.55 for the
default domain, and the shock settles about 0.13 cells behind `x_shock0`.
With HLLD and van Leer it keeps oscillating by about 0.003 cells, the limit
cycle of limited schemes at steady shocks, and sends noise of about 1e-3
downstream (minmod: 3e-5; HLL and mcbeta: 3e-4).

## The sponge layer

The layer relaxes density, velocity and pressure (and the field, with
`sponge_b = T`) to the exact downstream state, at a rate that grows as s^2
across it. For linear waves a zero-gradient outflow alone sends back as
little (0.05-0.15% of a normally incident fast wave); the layer is there
for stronger and steeper structure, such as turbulence or a current sheet.
