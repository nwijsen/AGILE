Fifth batch of wICE runs (shock_wall, hlld_blend, one A100 each), written by ../make_wice5.py: two fast waves at
once, a strong one (eps 0.01) and a weak one (0.001), each at the critical angle of its direction along the
theta_Bn = 45, M_A = 3 shock (../README.md, "Two waves at once"). A and D are the pilot's runs a and d at twice
the resolution; E is 3D, with one wavelength in y and in z. All to t 1.2.

  job wice5_test             the GPU test: two runs whose front records exist from a CPU, t 0.1       2 min
    wice_test_pair_a           A at 64 cells per wavelength of the long wave
    wice_test_pair_e           E at 32 cells: blocks and components of the front along z too
  wice_pair_a_n128           long 0.01 + short 0.001,    128 cells, 3200 x 256 x 4     37 min    5.9 GB
  wice_pair_d_n128           long 0.01 + reversed 0.001, 128 cells, 3200 x 256 x 4     37 min    5.9 GB
  wice_pair_e_n64            long 0.01 + sideways 0.001,  64 cells, 1600 x 64 x 64     40 min   11.8 GB

About 2 GPU hours and 25 GB. --time is 1.5 times the estimate (make_wice3.py), at least half an hour. Memory:
about 3 GB on the GPU and as much on the host per run (from a run of the same set-up on a CPU).

To run it, on wICE: pull, build shock_wall again (its mod_usr.fpp takes several waves now, and submit_all.sh
refuses an executable older than it), then ./submit_all.sh. It submits the GPU test and, to start only if that
succeeds, the rest; otherwise Slurm cancels them. They run the copy of the executable that the test ran,
$VSC_SCRATCH/shock_pilot/wice5_agile. The fourth batch runs the third's, wice3_agile, and its submit_all.sh
refuses one older than mod_usr.fpp. If that batch has not been submitted before this pull, build shock_wall and
run the third batch's GPU test (wice3/wice_test.slurm) once more: it puts the new executable in place. With one
wave or a free ripple the new source gives the old results to the last digit, so that test's references hold.

The test succeeds if check_gpu.py finds the records of the fronts to agree with the CPU's (wice_test_*.ref,
thinned) to 1e-6: the mean relative to the shock's jump, the components at the waves' wave numbers and at their
doubles, sums and differences relative to the largest of the waves' at the same time.

To read it, run.par and <run>_front.dat of each run are enough (0.8 GB in all), in OUTDIR/<run>/:

  python pairs.py                                  # with the pilot's runs a to d: the table and the figure
  python pairs.py --flat wice_pair_e_n64           # do the shocklets stay two-dimensional?

Predictions and the reading rule, made before any of these runs: tests/mhd/output/shock_wave_pilot/
pairs_predictions.txt (read-only), SHA-1 53123cf5a12f21cca4740d1d4874163630de7e09, with its numbers in
pairs_predictions.json, SHA-1 bccd2e178cb9acfbac3926de654f281e57c553cf.
