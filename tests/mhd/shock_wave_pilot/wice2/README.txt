Second batch of wICE runs (shock_wall, hlld_blend, one A100 each), written by ../make_wice.py from run.par
files in tests/mhd/output/shock_wave_pilot/; only the fields make_wice.py names differ from the source.

  wice_acp05_n128           theta_c + 0.5 deg, eps 0.01, 128 cells, t 1, pilot box     (from wall_acp1_hlld_blend_n128)
  wice_acp1_e002_n128       theta_c + 1 deg,   eps 0.02, 128 cells, t 1, pilot box     (from wall_acp1_hlld_blend_n128)
  wice_acp2_e002_n128       theta_c + 2 deg,   eps 0.02, 128 cells, t 1, pilot box     (from wall_acp2_hlld_blend)
  wice_ac_e00025_t3_n128    theta_c, eps 0.0025, 128 cells, t 3, L = 4.625            (from wice_ac_e00025_t2_n128)
  wice_ac_e00025_t22_n256   theta_c, eps 0.0025, 256 cells, t 2.2, L = 3.5            (from wice_ac_e00025_t2_n128)

The last two are alternatives: submit_all.sh submits the 128-cell one; swap the comment for the other.

Wall time, from the first batch's logs (cells x steps x 3 stages / update rate, plus output), and data:
  the three runs above theta_c   0.21 h each, --time 0:30, 41 snapshots, 3.7 GB each
  wice_ac_e00025_t3_n128         1.31 h,      --time 2:00, 121 snapshots, 26.4 GB
  wice_ac_e00025_t22_n256        5.58 h,      --time 8:30, 45 snapshots, 29.7 GB, 4704 blocks on one GPU

Predictions, made before the runs: tests/mhd/output/shock_wave_pilot/wice2_predictions.txt (read-only),
SHA-1 422bcf68369ffa11fdae2fb26dd1c54b0420af27; and wice2_predictions_addendum.txt (read-only), SHA-1
547b9d6c064ef839632e3f0caa8a21de1a5cb0d2, the times of sigma_tr = 1, which the first file left NaN.
