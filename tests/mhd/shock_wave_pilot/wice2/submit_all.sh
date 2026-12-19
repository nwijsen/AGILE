#!/bin/bash
# Submit the second batch (run from any directory on a wICE login node): the three runs
# above theta_c, and one of the two eps = 0.0025 runs.
cd $VSC_DATA/AGILE/tests/mhd/shock_wave_pilot/wice2
sbatch wice_acp05_n128.slurm
sbatch wice_acp1_e002_n128.slurm
sbatch wice_acp2_e002_n128.slurm
sbatch wice_ac_e00025_t3_n128.slurm        # or:
# sbatch wice_ac_e00025_t22_n256.slurm
