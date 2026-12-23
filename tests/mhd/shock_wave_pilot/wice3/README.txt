Third batch of wICE runs (shock_wall, hlld_blend, one A100 each), written by ../make_wice3.py: the M_A = 4
shock, which emits fast waves spontaneously at azimuth 180, and its control at M_A = 2.6 (../README.md,
"Spontaneous emission"). Free ripples have k_y zeta_0 = 0.004; driven fronts a fast wave at azimuth 180.

  job wice_test              the GPU test: two runs whose front records exist from a CPU, t 0.5, 128 cells
    wice_test_em               driven at 87.0897 deg (omega_e), eps 5e-5
    wice_test_free_m26         free ripple, M_A = 2.6
  wice_free_m4_n128          free ripple, M_A = 4,   128 cells, t 6,   L = 13.75      4.7 h
  wice_free_m26_n128         free ripple, M_A = 2.6, 128 cells, t 6,   L = 11.05      3.0 h
  wice_em_n128               driven at 87.0897 deg, eps 5e-5, 128 cells, t 6          3.6 h
  wice_em870_n128            driven at 87.0 deg,    eps 5e-5, 128 cells, t 6          3.6 h
  wice_em872_n128            driven at 87.2 deg,    eps 5e-5, 128 cells, t 6          3.6 h
  wice_free_m4_n256          free ripple, M_A = 4,   256 cells, t 2.2, 6592 blocks    5.2 h
  wice_em_e0003_n128         driven at 87.0897 deg, eps 0.003, 128 cells, t 2         33 min
  wice_em_e001_n128          driven at 87.0897 deg, eps 0.01,  128 cells, t 1         11 min
  job wice_n64               three runs at 64 cells                                   21 min
    wice_free_m4_n64           free ripple, M_A = 4, t 2.2: with 128 and 256 cells, the growth at zero cell size
    wice_em_e0003_n64          as wice_em_e0003_n128, and
    wice_em_e001_n64           as wice_em_e001_n128: the second resolution of the shocklet test

About 25 GPU hours and 41 GB. --time is 1.5 times the estimate, from the logs of the first two batches (cells x
steps x 3 stages / update rate, plus output and records). The records to t 2.2 are for a window to t = 2: the
split into azimuths loses the last 0.15.

To run it, on wICE: pull, build shock_wall again (the front's recorder is new since the second batch, and
submit_all.sh refuses an executable older than mod_usr.fpp), then ./submit_all.sh. It submits the GPU test and,
to start only if that succeeds, the rest; otherwise Slurm cancels them. They run the copy of the executable that
the test ran, $VSC_SCRATCH/shock_pilot/wice3_agile.

The test succeeds if check_gpu.py finds the front's records of both runs to agree with those of the same runs on
a CPU (wice_test_*.ref, thinned) to 1e-6: the mean over y relative to the shock's jump, the k_y and 2 k_y
components relative to the k_y one of the same time. Two CPU binaries, with and without fused multiply-adds,
differ by 8e-10 at most (32 and 64 cells); the .ref files' single precision adds 1e-7.

Predictions, made before the runs: tests/mhd/output/shock_wave_pilot/wice3_predictions.txt (read-only), SHA-1
0099e7b3fc7a91a52520846641afe2d8df075579, with its numbers in wice3_predictions.json, SHA-1
e6472783e084bbc05446301e2507e3f622d6efa6. Each is there twice, by the theory alone and with the scheme's error.
