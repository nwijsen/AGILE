Fourth batch of wICE runs (shock_wall, hlld_blend, one A100 each), written by ../make_wice4.py: does the ceiling
rule hold at other shocks (../README.md, "The fourth batch")? A fast wave of eps = 0.01 at the critical angle,
azimuth 0, in the box 'far', at 128 cells per wavelength with a twin at 64.

  wice_ac_m41_n128     theta_Bn 45, M_A 4.1,   theta_c 75.714 deg, t 1.2      26 min   6.3 GB
  wice_ac_m475_n128    theta_Bn 45, M_A 4.75,  theta_c 74.372 deg, t 1.2      30 min   6.7 GB
  wice_ac_m8_n128      theta_Bn 45, M_A 8,     theta_c 70.535 deg, t 1.1      51 min   7.6 GB
  wice_ac_th80_n128    theta_Bn 80, M_A 3,     theta_c 82.058 deg, t 1.5      29 min   9.0 GB
  job wice4_n64        the same four at 64 cells, wice_ac_*_n64               40 min   7.6 GB

About 2.9 GPU hours and 37 GB. --time is 1.5 times the estimate (make_wice3.py), and at least half an hour.

To run it, on wICE, once the third batch's GPU test has passed: pull, then ./submit_all.sh. The jobs run the
executable of that test, $VSC_SCRATCH/shock_pilot/wice3_agile: shock_wall has not changed since, so there is
nothing to build.

To read it, run.par and <run>_front.dat of each run are enough (0.9 GB in all), in OUTDIR/<run>/:

  python ceiling.py wice_ac_m41_n128 wice_ac_m475_n128 wice_ac_m8_n128 wice_ac_th80_n128 [and the _n64]

Predictions and the reading rule, made before the runs: tests/mhd/output/shock_wave_pilot/wice4_predictions.txt
(read-only), SHA-1 cbdade89f3677ac41fab022e5b03076055bf95c7, with its numbers in wice4_predictions.json, SHA-1
2af4e1b521f476047f411781a4624d9920f267fa.
