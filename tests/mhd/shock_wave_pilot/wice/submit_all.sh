#!/bin/bash
# Submit all wICE runs (run from any directory on a wICE login node).
cd $VSC_DATA/AGILE/tests/mhd/shock_wave_pilot/wice
sbatch wice_ac_e00025_t2_n128.slurm
sbatch wice_ac_e0001_t25_n128.slurm
sbatch wice_ac_e00006_t3_n128.slurm
sbatch wice_ac_e00003_t3_n128.slurm
sbatch wice_acm1_n128.slurm
sbatch wice_acm2_n128.slurm
