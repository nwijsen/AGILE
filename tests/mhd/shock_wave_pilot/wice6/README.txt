Sixth batch of wICE runs (shock_wall, hlld_blend, one A100 each), written by ../make_wice6.py: how close in direction
must a strong and a weak critical wave be for the strong one to hold down the ripple of the weak one (../README.md,
"All angles at once")? Seven fast waves into the theta_Bn = 45, M_A = 3 shock, to t 1.2: a strong one along y, eps
0.01, and six weak ones, 3e-4, with 1.5 times its k_y and k_z = 0 to 5 times 2 pi/L_z, so at azimuths 0, 7.6, 14.9,
21.8, 28.1 and 33.7 degrees, each at the critical angle of its own. 1600 x 128 x 160 cells: 64 per 0.1 in x and y,
two strong wavelengths in y, five in z with cells twice as long.

  job wice6_test             the GPU test: the same box at 32 cells, 800 x 64 x 80, t 0.1            about 1 min
  wice_angles_n64            the run                                                    3.5 h    3.3 GB
  wice_angles_weak_n64       the control: all amplitudes divided by 30                  3.5 h    3.3 GB

About 7 GPU hours and 7 GB: per run one snapshot, at the end, of 2.4 GB, and a record of the front of 0.9 GB. The
estimate is from the speed of wice_pair_e_n64 (2.7e7 cells a step and second), 9600 steps by those of the test on a CPU,
and at most 20 minutes for the record. --time is 1.5 times it, 5:15 h. On the GPU about 19 GB (1056 blocks of 32^3).

To run it, on wICE: pull, build shock_wall again (its mod_usr.fpp has changed since the fifth batch, and submit_all.sh
refuses an executable older than it), then ./submit_all.sh. It submits the GPU test and, to start only if that
succeeds, the two runs; otherwise Slurm cancels them. They run the copy of the executable that the test ran,
$VSC_SCRATCH/shock_pilot/wice6_agile.

The test succeeds if check_gpu.py finds the record of the front to agree with the CPU's (wice_test_angles.ref,
thinned): to 1e-6 the mean, over the shock's jump, and the strong wave's component, over itself; to 1e-5 those of the
weak waves and at the doubles, sums and differences, over the largest of the weak waves'.

To read them, run.par, run.out, <run>.log and <run>_front.dat of each run are enough (1.8 GB in all), in OUTDIR/<run>/.
The snapshots can stay on the scratch.

The two runs were made on the CPUs of Hortense instead, with these par files: 500 processes with 2 blocks each, 96 minutes.

Predictions, made before the runs: predictions.txt (read-only), SHA-1 44a781fd3366376cea1073b2a0ccfc95c9fa3b3b,
with its numbers in predictions.json, SHA-1 4fd031c63c6a112a10e4c9d3e9f1ae3f1139b599.
