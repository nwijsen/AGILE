The runs in space on a cluster
==============================

All have the shock of ../README.md in a box of 800 x 272 x 272 cells, 32 per 0.1, to t = 1.2, in 3200 blocks of 16 x 34 x 34:

  fan, crowd, round, fan_weak, round_weak    many critical waves, on Hortense (../README.md, "Many critical waves")
  steep3d, weak3d                            turbulence of rms 0.02 and of 1e-4, on Hortense (../README.md, "In space")
  alfven10, alfven20, alfven_weak            Alfven waves of rms delta B/B = 0.1, 0.2 and 1e-4, on Hortense (the same, "Alfven waves")
  alfven20_away, alfven_away_weak            those of 0.2 and 1e-4, all turned to run away from the front, likewise
  strong3d                                   turbulence of rms 0.01, on Hortense or wICE (the same)

What they should show was written before they ran: in ../expectations_crowd.txt, ../expectations_3d.txt and ../expectations_alfven.txt,
each with an addendum, in ../expectations_alfven_away.txt and in ../expectations_steep3d.txt.

The Python scripts that read them on your own computer need the environment of the clone, with Python 3.13 or later: in the clone,
"source .venv/bin/activate" first.


MANY CRITICAL WAVES, ON HORTENSE (Tier-1)

  hortense_test.slurm      builds shock_wall, holds 2000 waves in space against the same run on another CPU (test3d), and
                           times 40 steps of crowd
  hortense_run.slurm       the run after which the job is named
  hortense_env.sh          the modules of both, those with which wice6 ran there

Both on 5 nodes of 128 cores, 5 blocks for each process:

              time                 core-hours     disk there                      to bring back
  the test    about 10 minutes     100            0.1 GB
  a run       29 to 35 minutes     310 to 370     6 GB, fan and crowd 10 GB       1.6 GB
  all five                         1630           38 GB                           8.2 GB

These are the times that the runs took: 4.9e5 cells per process, second and stage, with three stages in each of 3072 to 3639 steps.

1. On your own computer, in the clone:

    git push origin science/shock-study

2. On a login node of Hortense, in the folder with the clone. PROJECT is the project that pays:

    cd AGILE && git pull
    cd tests/mhd/shock_turbulence/cluster
    . ./hortense_env.sh
    export SBATCH_ACCOUNT=PROJECT
    sbatch hortense_test.slurm crowd

   hortense_env.sh loads the modules and says "ready", or what is missing. When hortense_test-<job>.out ends with "all tests
   passed" (in a new shell: again in cluster/, after hortense_env.sh and SBATCH_ACCOUNT):

    for run in fan crowd round fan_weak round_weak; do sbatch --job-name=$run hortense_run.slurm; done

   They run in $OUT/cluster, OUT being tests/mhd/output/shock_turbulence in the clone. How far they are, and when they have
   ended ("Finished AGILE"):

    tail -n 2 $OUT/cluster/*/run.out

3. On your own computer, in the clone. HORTENSE is the login node for ssh, FOLDER the one with the clone there:

    rsync -av --exclude='*[0-9].dat' HORTENSE:FOLDER/AGILE/tests/mhd/output/shock_turbulence/cluster/ tests/mhd/output/shock_turbulence/

   This leaves the snapshots of fan and crowd at t = 0.6 and 1.2 (2.1 GB each) and the last states (4.3 GB each) there. Then

    cd tests/mhd/shock_turbulence && python crowd.py

prints the tables next to expectations_crowd.txt, and python trapped.py those next to its addendum. The first of the two takes 4
minutes per run on 6 cores.

A run does not start while its folder is there, so that nothing writes over it: to run it again, move that away. Nor does it if the
test has not passed with this executable.

If hortense_env.sh says "NOT ready": the build needs fypp, fortdepend and f90nml, which it takes from .venv in the clone. Make that
anew, on the login node, and source hortense_env.sh again:

    module load Python/3.11.5-GCCcore-13.2.0
    python -m venv --clear $AGILE_DIR/.venv && $AGILE_DIR/.venv/bin/pip install fypp fortdepend f90nml

Or build shock_wall as for wice6 and let the test take that executable: "export EXE=$AGILE_DIR/tests/mhd/shock_wall/agile" before
sbatch.


TURBULENCE OF RMS 0.02 AND OF 1E-4, steep3d AND weak3d, ON HORTENSE

2000 fast waves in all directions, and the same ones so weak that they are linear. On the 5 nodes of the runs above they took:

              time                 core-hours     disk there                      to bring back
  steep3d     30 minutes           323            9 GB                            0.8 GB
  weak3d      30 minutes           316            5 GB                            0.8 GB

1. On your own computer, in the clone:

    git push origin science/shock-study

2. On a login node of Hortense, in the folder with the clone:

    cd AGILE && git pull
    cd tests/mhd/shock_turbulence/cluster
    . ./hortense_env.sh
    export SBATCH_ACCOUNT=PROJECT
    for run in steep3d weak3d; do sbatch --job-name=$run hortense_run.slurm; done

   The two take the executable that hortense_test.slurm built and tested for the runs above; the code is the same. If a job says
   that the test has not passed with it, send "sbatch hortense_test.slurm steep3d" first. How far they are:

    tail -n 2 $OUT/cluster/{steep3d,weak3d}/run.out

3. On your own computer, in the clone, as above:

    rsync -av --exclude='*[0-9].dat' HORTENSE:FOLDER/AGILE/tests/mhd/output/shock_turbulence/cluster/ tests/mhd/output/shock_turbulence/

   This leaves the snapshots of steep3d at t = 0.6 and 1.2 (2.1 GB each) and the last states (4.3 GB each) there, and skips the
   runs that are here already. For how steep the waves get on their way in, bring the two snapshots too:

    rsync -av --include='steep3d_snap*' --exclude='*' HORTENSE:FOLDER/AGILE/tests/mhd/output/shock_turbulence/cluster/steep3d/ tests/mhd/output/shock_turbulence/steep3d/

   Then

    cd tests/mhd/shock_turbulence
    python steep.py
    python box.py steep3d --against weak3d --expect expectations_steep3d.txt

The first prints the share per ring and in time next to the forecast and draws it, the second has every line. Half a minute each on
5 cores.


ALFVEN WAVES, alfven10, alfven20, alfven_weak, alfven20_away AND alfven_away_weak, ON HORTENSE

2000 Alfven waves as strong as in the solar wind, and the same ones so weak that they are linear; and the same with all of them
turned to run away from the front, which have a weak twin of their own. On the 5 nodes of the runs above they took:

              time                 core-hours     disk there                      to bring back
  a run       29 to 35 minutes     310 to 370     6 GB, alfven20 10 GB            1.6 GB
  all five                         1700           34 GB                           8 GB

1. On your own computer, in the clone:

    git push origin science/shock-study

2. On a login node of Hortense, in the folder with the clone:

    cd AGILE && git pull
    cd tests/mhd/shock_turbulence/cluster
    . ./hortense_env.sh
    export SBATCH_ACCOUNT=PROJECT
    for run in alfven20 alfven10 alfven_weak; do sbatch --job-name=$run hortense_run.slurm; done
    for run in alfven20_away alfven_away_weak; do sbatch --job-name=$run hortense_run.slurm; done

   The two of the second line read their waves from ../alfven_away.txt, which the job copies for them. All five take the executable
   that hortense_test.slurm built and tested for the runs above; the code is the same. If a job says that the test has not passed
   with it, send "sbatch hortense_test.slurm alfven20" first. How far they are, and the delta B/B of the waves as they are sent:

    tail -n 2 $OUT/cluster/alfven*/run.out
    grep -A 1 "rms drho/rho1" $OUT/cluster/alfven*/run.out

3. On your own computer, in the clone, as above:

    rsync -av --exclude='*[0-9].dat' HORTENSE:FOLDER/AGILE/tests/mhd/output/shock_turbulence/cluster/ tests/mhd/output/shock_turbulence/

   This leaves the snapshots of alfven20 at t = 0.6 and 1.2 (2.1 GB each) and the last states (4.3 GB each) there, and skips the
   runs that are here already. Then

    cd tests/mhd/shock_turbulence && python alfven.py

prints the strong runs that have ended and are here with their twins, next to their forecast, and draws them; how much of its linear
ripple the front keeps, per direction; and then, for alfven20 next to alfven20_away, how much of what the linear theory misses comes
from the way in and how much is made at the front. Three minutes on 5 cores.


TURBULENCE OF RMS 0.01, strong3d

2000 fast waves in all directions, of rms amplitude 0.01.

                  wICE (KU Leuven), one A100              Hortense, one node of 128 cores
  tests           10 to 15 minutes                        10 to 15 minutes, building included
  strong3d        about 2 h                               1 to 2 h
  price           about 20,000 credits                    130 to 260 core-hours
  memory          30 GB on the GPU, 25 GB on the host     50 GB
  disk            18 GB                                   18 GB

These are estimates, for wICE from the speed of a smaller 3D run there (shock_wave_pilot/wice5, 8.2e7 cells per second). The tests
say how long it will take: they hold the turbulence against the same runs on another CPU, in 2D (on the GPU) and in 3D, and then
take 40 steps of strong3d (test.sh). The turbulence has not run on a GPU before.

On wICE, once this branch is in $VSC_DATA/AGILE: build shock_wall as before, with the modules and the OMPI_FC of
wice_test.slurm, AGILE_DIR and the venv, and submit
    cd $VSC_DATA/AGILE/tests/mhd/shock_wall && make arch=nvidia OPENACC=1
    $VSC_DATA/AGILE/tests/mhd/shock_turbulence/cluster/wice_submit.sh
which sends the GPU test (wice_test.slurm) and strong3d (wice_strong3d.slurm), to start only if the test passes. What the test
says is in strong3d_test-<job>.out in the folder of the jobs, cluster/. To read that first, do there "sbatch wice_test.slurm"
and then "sbatch wice_strong3d.slurm". The runs are in $VSC_SCRATCH/shock_turbulence.

On Hortense, after the first four lines of step 2 above, on one node:
    sbatch --nodes=1 hortense_test.slurm strong3d
    sbatch --nodes=1 --time=06:00:00 --job-name=strong3d hortense_run.slurm

To read it: copy the folder strong3d to tests/mhd/output/shock_turbulence/ on a computer with the analysis environment (uv
sync --extra analysis), without the last state strong3d0000.dat (4 GB). The six snapshots (13 GB) are only needed for how steep
the waves are; the rest is 0.8 GB. Then in tests/mhd/shock_turbulence
    python box.py > box.txt


Files: *_cpu.par and *_gpu.par are written by "python make_runs.py --cluster"; test3d.ref and test3d_cpu.txt are the record of the
front and the check of the upstream of test3d_cpu.par on 6 cores of an M1 Pro, the former thinned by wice5/check_gpu.py --write;
turb.par, turb.ref and turb_cpu.txt are the same in 2D, with the 500 waves of the run strong.
