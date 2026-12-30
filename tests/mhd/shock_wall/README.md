# shock_wall: an MHD shock driven by an inflow against a wall

Plasma flows in at x = xprobmin1 and hits a perfectly conducting wall at
x = xprobmax1. A fast shock runs back upstream from the wall, leaving the
plasma at rest behind it. You set the upstream plasma in physical units and
the shock by its obliquity and Alfven Mach number:

```fortran
 &usr_list
   n_up     = 5.0d0      ! cm^-3   (defaults: solar wind at 1 AU)
   t_up     = 1.0d5      ! K
   b_up     = 5.0d0      ! nT
   l_unit   = 1.0d4      ! km, unit of length
   theta_bn = 45.0d0     ! angle between B and the shock normal x (degrees)
   mach_a   = 3.0d0      ! Alfven Mach number of the shock, upstream frame
   init_mode = 'shock'   ! start from the exact jump (the default)
   x_shock0 = 0.875d0    ! where; at rest between it and the wall
 /
```

The run starts from the exact solution: at rest from the wall to
`x_shock0`, the inflow beyond, the jump smoothed over `shock_width = 0.75`
cells. That width leaves the smallest start-up error, a 1.7% density defect
at `x_shock0` that stays there. `init_mode = 'inflow'` instead fills the
domain with the inflow and lets the shock form at the wall. That is closer
to a piston, but it leaves a 5% wall-heating layer at the wall and a larger
slow wave.

The run solves the oblique Rankine-Hugoniot relations for the inflow speed
that gives this shock, and prints the result. See the top of `mod_usr.fpp`
for the physics, in particular why the wall is no-slip and why the inflow
has a tangential velocity when theta_bn is oblique.

[`../shock_frame`](../shock_frame/README.md) runs the same shock at rest, in
its own frame, with an outflow behind a sponge layer instead of the wall.
The Python scripts here serve both cases: they read the frame from the
boundary at xprobmax1 (a wall there has `'asymm'` momentum; `--frame`
overrides it).

## Run

```bash
make arch=gnu                  # OPENACC=1 / OPENMP=1 for GPUs
mkdir -p output
mpirun -np 4 ./agile -i agile.par
```

At `time_max` the run checks itself against the exact solution (`check_rh`)
and for conservation of mass and energy, and stops if either is off.
`amr.par` is the same oblique shock on three AMR levels that follow it
(Lohner on density, with `amr_wavefilter = 0.1` so that small features
behind the shock are not refined); copy its `&meshlist` to refine a run of
your own.

## Plot

The Python environment comes from `uv sync --extra analysis` (add
`--extra viz3d` for the 3D viewer).

Use `shock_rh.py` to see what a set of parameters gives before you run:

```bash
python shock_rh.py -i agile.par --theta 60 --mach 4
```

`plot_shock.py` plots profiles along x from the `.dat` files, averaged over
y-z or along one row (`--cut Y Z`). The exact solution and, on AMR runs, the
refinement level are drawn too. It also prints the largest deviation from
the exact downstream state more than 25 cells behind the shock (`--ncut`):
the start-up defect and slow waves, the background a later perturbation has
to stand out from.

```bash
python plot_shock.py -i agile.par output/shock_wall0007.dat
python plot_shock.py -i agile.par output/shock_wall000[1357].dat --physical
python plot_shock.py -i agile.par output/shock_wall*.dat --xt rho   # x-t diagram
```

`view_shock_3d.py` is an interactive 3D view of the `.vtu` files, with a
time slider. In the window, `v` cycles the variable and `e` toggles the
AMR mesh:

```bash
python view_shock_3d.py output/shock_wall*.vtu --scale 1 8 8 --edges
python view_shock_3d.py output/shock_wall*.vtu --mode slices --var b2
python view_shock_3d.py output/shock_wall*.vtu --mode contour --iso 1.7 --color-by x
python view_shock_3d.py output/shock_wall*.vtu --movie shock.mp4
```

The contour of rho between the upstream and downstream densities is the
shock front; `--color-by x` colours it by its position, which shows ripples.

## Waves through the shock

The inflow can carry one linear eigenmode of the upstream plasma into the
shock:

```fortran
 &usr_list
   wave_mode = 'fast'              ! 'fast', 'alfven', 'slow', 'entropy' ('none')
   wave_amp  = 1.0d-2              ! |dv|/phase speed; drho/rho1 for entropy
   wave_k    = 6.0d0, 4.0d0, 0.0d0 ! wave vector / 2 pi; y, z: whole wavelengths
   wave_dir  = 1                   ! phase along +k (1) or -k (-1), plasma frame
 /
```

The eigenvector is exact for any k (the run checks it against the
linearised equations). By default the wave fills the upstream at t = 0;
`wave_front` and `wave_width` start a train at a given x instead. A wave
vector with a y or z component ripples the shock. At `time_max` the run
checks the shape of the upstream perturbation against the eigenvector (to
`wave_tol`, 2%) instead of the Rankine-Hugoniot solution: the scheme damps
the amplitude on the way in, but not the shape.

The inflow can carry up to eight waves at once, each an exact eigenmode,
which add up. The `wave_*` parameters then hold one value per wave, `wave_k`
three:

```fortran
   wave_mode = 'fast', 'slow'
   wave_amp  = 1.0d-2, 1.0d-3
   wave_k    = 6.0d0, 8.0d0, 0.0d0,  4.0d0, -8.0d0, 0.0d0
```

At `time_max` the run then checks the sum: the upstream perturbation must have
the shape of the eigenmodes, and each its amplitude. `wave_pair.par` is such a
run, and [`../shock_wave_pilot`](../shock_wave_pilot/README.md) follows two
critical waves at once.

In the linear limit the shock answers with a displacement xi and six
downstream modes: entropy, the two Alfven and the two slow waves, and the
one fast wave that leaves the shock (some may be evanescent).
`shock_waves.py` solves the linearised jump conditions for them:

```bash
python shock_waves.py -i agile.par -i wave.par
python shock_waves.py -i agile.par --mode slow --k 6 4 0     # override
```

For a run with several waves it prints the response to each (`--wave N`: to
one of them).

That is the steady response. A wave that fills the upstream at t = 0 (no
`wave_front`) hits the flat shock everywhere at once, and the shock and
the downstream take a while to settle: at 75 degrees in the x-y plane
until t ~ 6 for a wavelength of 0.1 (it scales with the wavelength). At
the critical angle, where the transmitted fast wave turns evanescent
(79.4 degrees here), they never settle. `--switch-on T` prints the
response to that start up to t = T, and when it comes within 10% of the
steady one:

```bash
python shock_waves.py -i agile.par -i wave.par --switch-on 2
```

`plot_waves.py` measures the same in a run: the shock surface row by row
(a mass-deficit estimate), its Fourier component at the wave's (k_y, k_z),
and the downstream perturbation behind the shock. A wave that fills the
upstream at t = 0 and ripples the shock is compared with the switch-on
response: the downstream is fitted family by family (entropy, fast,
slow±, Alfvén±) with that response's fields. Any other wave, or
`--steady`, is compared with the steady response, a least-squares fit of
the six downstream modes. `plot_waves.py` prints run against theory and
the largest |∇·B|Δx/|B|, and plots the profiles and the ripple. Over
several snapshots it prints
the coherent mean of each amplitude (`--tmin` sets the first snapshot,
`--quiet` prints only that). `--reflected yes` adds the backward fast wave
a wall or an outflow sends back:

```bash
python plot_waves.py -i agile.par -i wave.par output/wave00*.dat --save w.png
```

[`../shock_wave_pilot`](../shock_wave_pilot/README.md) runs a fast wave at
three angles of incidence in both cases against this theory.

For normal incidence (k along x) the shock oscillates instead of
rippling; give many snapshots (`dtsave_dat` a fraction of the period). The
table gives each downstream mode's cells per wavelength: the backward slow
and Alfven waves are compressed several-fold behind the shock, and the
scheme damps them. With k in the plane of B and the normal, the Alfven
waves (polarised along z) decouple from the rest.

`shock_waves.py --sweep xy` (or `xz`) plots the theory against the angle of
incidence for `--mode`: the ripple |xi| |k| / eps and each transmitted
mode. The response does not depend on |k| otherwise, ideal MHD having no
length scale.

The ripple is small: |xi| |k| is 0.2-0.3 eps for fast and entropy waves
away from the critical angles (0.02-0.03 cells for eps = 0.01 at 35 cells
per wavelength). To see it in `view_shock_3d.py`, take eps ~ 0.1, a longer
wavelength or a critical angle (a fast wave at 80 degrees in the x-y plane
gives |xi| |k| = 3 eps).

## Turbulence in the inflow

`turb_nmodes` adds synthetic turbulence: up to 2000 linear eigenmodes with
random directions and phases, which fill the upstream at t = 0 and enter as
long as the run lasts.

```fortran
 &usr_list
   turb_nmodes = 500               ! how many waves (0: none)
   turb_seed   = 1                 ! the same seed: the same waves, anywhere
   turb_amp    = 1.0d-2            ! rms of |dv|/v_ph of all waves together
   turb_kmin   = 1.5d0             ! |k|/2 pi of the longest and the shortest;
   turb_kmax   = 8.5d0             !   at least 16 cells per wavelength
   turb_slope  = -1.6666666666666667d0  ! one-dimensional spectrum of that rms (the default)
   turb_mix    = 1.0d0, 0.0d0, 0.0d0, 0.0d0  ! energy of fast, Alfven, slow, entropy
   turb_dims   = 2                 ! k in the x-y plane, or 3: in space
 /
```

- **Amplitude.** With a the amplitude of a wave, |dv| over its own phase
  speed (drho/rho1 for the entropy mode), turb_amp^2 is the sum of a^2/2.
- **Spectrum.** Each kind in `turb_mix` gets the same number of waves, one in
  each of equal steps of ln|k|, and a^2 goes as |k|^(turb_slope + 1): on
  average over the seeds each step has its share of the spectrum, before k_y
  and k_z move.
- **Directions.** They are drawn evenly over the circle or the sphere. Then
  k_y and k_z move to the nearest values m/L that fit the periodic box, and
  k_x stays as it was drawn, so that the signal does not repeat. Each wave
  keeps its weight, so on average a line of the box gets the a^2 that the
  isotropic spectrum has within half a line of it. A wave that would pass
  `turb_kmax` goes to the next line inwards: in 2D choose `turb_kmin` L and
  `turb_kmax` L half-way between two whole numbers, or the outermost line is
  empty and the next one too strong. The longest waves can end up to half a
  line below `turb_kmin` (in 3D 0.7), and in |k| the long end of the spectrum
  shifts: with the values above and L = 1 the first of six equal steps of ln|k|
  gets 0.76 of its share on average, the second 1.27, the others 0.97 to 1.04.
- **Special directions.** Waves along the normal (k_y = k_z = 0) are kept.
  Along the field the eigenvectors are the limits of those next to it. A slow or
  Alfven wave across the field stands still: its k_x is shifted by 0.001 |k|,
  and if that does not make it move (k_y = 0 at theta_bn = 90) it is left out
  and its share goes to the other waves of its kind.
- **Entry.** The run stops if a wave does not move into the domain (group
  velocity along x in the frame of the wall). For fast waves in all directions
  that needs a shock that is fast enough: M_A > 2.7 at theta_bn = 45 degrees.
- **Random numbers.** They come from a generator in `mod_usr.fpp` that uses
  integers only, on one rank, so a seed gives the same waves on any number of
  ranks, and on CPUs and GPUs.

`<base_filename>_turb.txt` lists the waves; `shock_waves.Turbulence` rebuilds
their exact sum from it, at any point and time. The explicit waves (`wave_*`) can
be there too, but the list does not have them. At `time_max` the run prints how
far the upstream plasma is from the sum of all waves. It stops, before the last
output, if that is more than half of the sum or if the front is less than 24
cells from the inflow (`check_rh = F` skips this).

`turb_file` takes the waves from such a list instead of a draw:

```fortran
 &usr_list
   turb_nmodes = 40                ! as many as the list has
   turb_file   = 'waves.txt'       ! <base_filename>_turb.txt of a run, or a list of your own
   turb_amp    = 1.0d-2            ! the amplitudes in the list are relative
   turb_dims   = 3                 ! if a wave has a k_z
 /
```

Of each line the first six numbers count: the kind (1 fast, 2 Alfven, 3 slow, 4
entropy), k/2 pi along x, y and z, a and the phase in degrees at x = y = z = 0,
t = 0; lines that start with # are comments. The run stops if a k_y or k_z does
not fit the periodic box, if a wave has no eigenvector or cannot enter, or if the
shortest has fewer than 16 cells. The list of a run, fed back, gives that run to
the last digit (`turbulence_list.par`).

Waves steepen on the way in, all of them together: for fast waves with
|k|/2 pi from 1.8 to 10 the first break on their way over a distance of 1.9
from `turb_amp` = 0.012 to 0.019 on, depending on the seed.
[`../shock_turbulence`](../shock_turbulence/README.md) follows the ripple of
the shock under such an inflow.

## A rippled shock

`ripple_amp` displaces the shock at t = 0:

```fortran
 &usr_list
   ripple_amp = 1.6d-4             ! to x_shock0 + ripple_amp cos(2 pi ripple_k y)
   ripple_k   = 10.0d0             ! a whole number of wavelengths in y
   front_dt   = 2.5d-3             ! record the front this often (0: never)
 /
```

There is no wave in the inflow then: the ripple is free. The field behind
the front bends with it, so that ∇·B = 0. The ripple sends out waves and
dies away, unless the shock emits spontaneously along y or -y;
`shock_waves.FreeRipple` is the linear theory. The wall sends the waves
back, so put it far enough behind the shock for them to return late
(`clear_gap` in `../shock_wave_pilot/make_pars.py`).

`front_dt` writes the Fourier components along y and z of the plasma around the
front to `<base_filename>_front.dat`: at the ripple's wave number and its
double, or with waves in the inflow at the (k_y, k_z) of each wave and at
their doubles, sums and differences; with turbulence at every k_y up to twice
its largest, or with `turb_dims = 3` only at the (k_y, k_z) of its waves.
`front_lines = 12` adds all (k_y, k_z) with up to 12 wavelengths in the longer of
the y and z extents, those without a wave included: 220 in a square, of at most
512. The record needs a uniform grid.
[`../shock_wave_pilot`](../shock_wave_pilot/README.md) follows ripples with it
(`emission.py`, `pairs.py`).

## Parallel shocks

**Parallel shocks need HLL at the shock once anything varies across it.**
The tests here are planar. With 0.1% density noise in the inflow (32 cells
across), plain `hlld` decouples the rows of cells behind a shock within
about 5 degrees of parallel into density streaks one cell wide, 2-7% of
rho2: on the faces along the normal B_n vanishes, and HLLD resolves
contacts and shear exactly there.
