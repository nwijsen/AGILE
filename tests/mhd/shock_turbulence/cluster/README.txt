strong3d on a cluster: turbulence in space in front of the shock
================================================================

2000 fast waves in all directions, of rms amplitude 0.01, in a box of 800 x 272 x 272 cells to t = 1.2 (../README.md,
"In space"; ../expectations_3d.txt and its addendum have what it should show, written before the run). It runs on wICE or
on Hortense:

                  wICE (KU Leuven), one A100              Hortense (Tier-1), one node of 128 cores
  tests           10 to 15 minutes                        10 to 15 minutes, building included
  strong3d        about 2 h                               1 to 2 h
  price           about 20,000 credits                    130 to 260 core-hours
  memory          30 GB on the GPU, 25 GB on the host     50 GB
  disk            18 GB                                   18 GB

These times are estimates, for wICE from the speed of a smaller 3D run there (shock_wave_pilot/wice5, 8.2e7 cells per second)
and for Hortense from published ones of its processors. The tests say how long it will take: they hold the turbulence against
the same runs on another CPU, in 2D (on the GPU) and in 3D, and then take 40 steps of strong3d (test.sh). strong3d refuses to
start if they have not passed. The turbulence has not run on a GPU before.

On wICE, once this branch is in $VSC_DATA/AGILE: build shock_wall as before, with the modules and the OMPI_FC of
wice_test.slurm, AGILE_DIR and the venv, and submit
    cd $VSC_DATA/AGILE/tests/mhd/shock_wall && make arch=nvidia OPENACC=1
    $VSC_DATA/AGILE/tests/mhd/shock_turbulence/cluster/wice_submit.sh
which sends the GPU test (wice_test.slurm) and strong3d (wice_strong3d.slurm), to start only if the test passes. What the test
says is in strong3d_test-<job>.out in the folder of the jobs, cluster/. To read that first, do there "sbatch wice_test.slurm"
and then "sbatch wice_strong3d.slurm". The runs are in $VSC_SCRATCH/shock_turbulence.

On Hortense, once, on a login node: a clone and a venv in the scratch folder of the project ($VSC_SCRATCH itself has 3 GB)
    cd $VSC_SCRATCH_PROJECTS_BASE/PROJECT
    git clone -b science/shock-study https://github.com/nwijsen/AGILE.git && cd AGILE
    module swap cluster/dodrio/cpu_milan_rhel9
    module load Python/3.13.1-GCCcore-14.2.0
    python -m venv .venv && .venv/bin/pip install fypp fortdepend f90nml
Then the tests, and strong3d when strong3d_test.o<job> says that they have passed (after a new login the "module swap" first):
    cd $VSC_SCRATCH_PROJECTS_BASE/PROJECT/AGILE/tests/mhd/shock_turbulence/cluster
    qsub -A PROJECT hortense_test.pbs
    qsub -A PROJECT hortense_strong3d.pbs
The runs are in tests/mhd/output/shock_turbulence. The names of the modules are in hortense_env.sh, in case they have
changed ("module avail Python").

strong3d does not start while its folder is there, so that nothing writes over a run: to run it again, move that away.

To read it: copy the folder strong3d to tests/mhd/output/shock_turbulence/ on a computer with the analysis environment (uv
sync --extra analysis), without the last state strong3d0000.dat (4 GB). The six snapshots (13 GB) are only needed for how steep
the waves are; the rest is 0.8 GB. Then in tests/mhd/shock_turbulence
    python box.py > box.txt

Files: strong3d_*.par and test3d_*.par are written by "python make_runs.py --cluster"; test3d.ref and test3d_cpu.txt are the
record of the front and the check of the upstream of test3d_cpu.par on 6 cores of an M1 Pro, the former thinned by
wice5/check_gpu.py --write; turb.par, turb.ref and turb_cpu.txt are the same in 2D, with the 500 waves of the run strong.
