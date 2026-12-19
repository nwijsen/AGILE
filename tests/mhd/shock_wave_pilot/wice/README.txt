wICE runs (128 cells per wavelength, shock_wall, hlld_blend), generated from the run.par files in
tests/mhd/output/shock_wave_pilot/. Only base_filename, wave_amp, time_max, dtsave_dat, the box
(xprobmax1, domain_nx1, x_shock0; for the off-angle runs domain_nx2, block_nx2, xprobmax3) and
max_blocks (all blocks on one GPU rank, +5%) differ from their source.

  wice_ac_e00025_t2_n128   theta_c, eps 2.5e-3, t 2.0, L 3.25   (does the cap at sigma_tr ~ 1 hold when resolved?)
  wice_ac_e0001_t25_n128   theta_c, eps 1.0e-3, t 2.5, L 3.95   (same, smallest eps)
  wice_ac_e00006_t3_n128   theta_c, eps 6.0e-4, t 3.0, L 4.625  (#6 long linear run)
  wice_ac_e00003_t3_n128   theta_c, eps 3.0e-4, t 3.0, L 4.625  (#6, linearity pair)
  wice_acm1_n128           theta_c - 1 deg, eps 1e-2, t 1, pilot box (early shock near the front)
  wice_acm2_n128           theta_c - 2 deg, eps 1e-2, t 1, pilot box (resolved entropy check)

Cost relative to the GPU check run (wall_ac_hlld_blend_n128, t = 1): 3.4, 5.2, 7.3, 7.3, 1.0, 1.0.
Set --time from the check run's wall time x cost x 1.5. Output goes to $VSC_SCRATCH/shock_pilot/<name>/.
