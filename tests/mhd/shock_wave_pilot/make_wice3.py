"""The third batch of wICE runs (wice3/): the M_A = 4 shock, which emits fast
waves spontaneously at azimuth 180, and its control at M_A = 2.6 (README.md,
"Spontaneous emission"). Par files from make_pars.py, with max_blocks for all
blocks on one GPU rank, plus 5%, in multiples of 16; and the jobs.

TEST are the two runs of the GPU test, the par files of make_pars.EMIT_REF
but for base_filename and max_blocks. Its job holds their front records
against those of the same runs on a CPU (wice3/check_gpu.py, *.ref) and
fails if they disagree; the other jobs depend on its success and run the
binary that it ran.

Each job's --time is 1.5 times an estimate, and at least half an hour: cells
times steps over the update rate of the first two batches, plus the output
and the records.

    python make_wice3.py            # writes wice3/<run>.par, <job>.slurm and submit_all.sh
    python make_wice3.py --refs     # the CPU records of make_pars.EMIT_REF, thinned: wice3/<run>.ref
"""
import argparse
import math
import os
import subprocess
import sys

import numpy as np

from make_wice import HERE, IO_PER_MB, OUTDIR, STAGES, ShockSolution, getkey, mp, num, setkey, shock_par

DEST = os.path.join(HERE, 'wice3')
FREE = mp.FREE._replace(amp=4.0e-3, tmax=6.0, cells=128, dtsave=1.0)
EM = mp.Run('wall', 'em', 'hlld_blend', 5.0e-5, 6.0, 'far', 128, 1.0, 4.0, 180, 0.0025, 0.9)
RUNS = {
    'wice_free_m4_n128': FREE,
    'wice_free_m26_n128': FREE._replace(mach=2.6),
    'wice_em_n128': EM,
    'wice_em870_n128': EM._replace(angle='emm'),
    'wice_em872_n128': EM._replace(angle='emp'),
    # the growth of the ringing by resolution: a record to 2.2, since the split into azimuths needs 0.15 after 2
    'wice_free_m4_n256': FREE._replace(tmax=2.2, cells=256),
    'wice_free_m4_n64': FREE._replace(tmax=2.2, cells=64),
    # the front's own steepening, and the wave behind it at two resolutions
    'wice_em_e0003_n128': EM._replace(amp=3.0e-3, tmax=2.0, dtsave=0.05),
    'wice_em_e001_n128': EM._replace(amp=1.0e-2, tmax=1.0, dtsave=0.025),
    'wice_em_e0003_n64': EM._replace(amp=3.0e-3, tmax=2.0, cells=64, dtsave=0.05),
    'wice_em_e001_n64': EM._replace(amp=1.0e-2, tmax=1.0, cells=64, dtsave=0.025),
}
TEST = dict(zip(('wice_test_em', 'wice_test_free_m26'), mp.EMIT_REF))
SMALL = [n for n in RUNS if n.endswith('_n64')]             # one job
JOBS = {n: [n] for n in RUNS if n not in SMALL} | {'wice_n64': SMALL}
# the first two batches (run.out): cells, update rate (cells per second, each of ssprk3's three stages
# counted); below them a guess
RATES = [(300000, 3.0e7), (1245184, 9.36e7), (2129920, 1.067e8), (2588672, 1.085e8), (3031040, 1.120e8),
         (9175040, 1.218e8)]
STEPS_128 = {4.0: 12480, 2.6: 9520}                         # per unit time at 128 cells and courantpar 0.9, by M_A
RECORD = 0.15                                               # seconds per record of the front at 128 cells


def text_of(name, run):
    text = mp.par_text(run, None, ShockSolution(shock_par(run.mach)))
    text = setkey(text, 'base_filename', f"'{name}'")
    blocks = int(getkey(text, 'domain_nx1')) // 32 * (int(getkey(text, 'domain_nx2')) // 16)
    return setkey(text, 'max_blocks', str(16 * math.ceil(1.05 * blocks / 16)))


def estimate(text, run):
    """(seconds, snapshots, GB of snapshots and of the front's record)"""
    nx, ny = int(getkey(text, 'domain_nx1')), int(getkey(text, 'domain_nx2'))
    cells = nx * ny * mp.NZ
    rate = float(np.interp(cells, [c for c, _ in RATES], [r for _, r in RATES]))
    nsnap = math.floor(run.tmax / run.dtsave + 1e-9) + 1
    nrec = round(run.tmax / run.front_dt) + 1
    mb = cells * 9 * 8 / 2**20
    sec = (cells * STEPS_128[run.mach] * ny / 128 * run.tmax * STAGES / rate + nsnap * mb * IO_PER_MB
           + nrec * RECORD * (ny / 128)**2)
    return sec, nsnap, nsnap * mb * 2**20 / 1e9, nrec * (16 + 0.6 * 10 * run.cells) * 40 * 8 / 1e9


HEAD = """#!/bin/bash -l
#SBATCH --job-name={job}
#SBATCH --clusters=wice
#SBATCH --partition=gpu_a100
#SBATCH --account=lp_cmpa
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=1
#SBATCH --time={time}
#SBATCH --output=%x-%j.out

# {job}: shock_wall, one A100 (estimate {est}).
module load cluster/wice/gpu_a100
module load OpenMPI/5.0.8-nvidia-compilers-25.9-CUDA-12.9.1
export OMPI_FC=nvfortran

HERE=$VSC_DATA/AGILE/tests/mhd/shock_wave_pilot/wice3
OUT=$VSC_SCRATCH/shock_pilot
nvidia-smi -L
status=0
"""
TESTED = """PY=$(command -v python3 || echo /usr/libexec/platform-python)
mkdir -p $OUT
cp -L $VSC_DATA/AGILE/tests/mhd/shock_wall/agile $OUT/wice3_agile || exit 1    # the other jobs run this copy
"""
BODY = """
mkdir -p $OUT/{name} && cd $OUT/{name} || exit 1
rm -f {name}_front.dat
cp $HERE/{name}.par run.par && cp $OUT/wice3_agile ./agile || exit 1
mpirun -np 1 ./agile -i run.par > run.out 2>&1 || status=1
tail -3 run.out
"""
CHECK = """$PY $HERE/check_gpu.py {name}_front.dat $HERE/{name}.ref || status=1
"""
SUBMIT = """#!/bin/bash
# Submit the third batch (run on a wICE login node, from any directory): the GPU test, and the
# rest to start only if its front records agree with the CPU's (check_gpu.py). If they do not,
# Slurm cancels the rest.
set -euo pipefail
cd $VSC_DATA/AGILE/tests/mhd/shock_wave_pilot/wice3
exe=../../shock_wall/agile
if [ ! -e $exe ] || [ ../../shock_wall/mod_usr.fpp -nt $exe ]; then
  echo "build shock_wall first: its mod_usr.fpp is newer than the executable" >&2
  exit 1
fi
test=$(sbatch --parsable wice_test.slurm)
test=${{test%%;*}}
echo "GPU test: job $test"
for job in {jobs}; do
  sbatch --dependency=afterok:$test --kill-on-invalid-dep=yes $job.slurm
done
"""


def hours(sec):
    return f'{sec / 60:.0f} min' if sec < 3600 else f'{sec / 3600:.1f} h'


def slurm(job, names, sec, test=False):
    limit = max(1800, 900 * math.ceil(1.5 * sec / 900))
    text = HEAD.format(job=job, time=f'{limit // 3600:02d}:{limit % 3600 // 60:02d}:00', est=hours(sec))
    text += TESTED if test else ''
    return text + ''.join(BODY.format(name=n) + (CHECK.format(name=n) if test else '') for n in names) + 'exit $status\n'


def main():
    os.makedirs(DEST, exist_ok=True)
    cost = {}
    for name, run in {**TEST, **RUNS}.items():
        text = text_of(name, run)
        with open(os.path.join(DEST, f'{name}.par'), 'w') as f:
            f.write(text)
        sec, nsnap, gb, rec = cost[name] = estimate(text, run)
        nx, ny = int(getkey(text, 'domain_nx1')), int(getkey(text, 'domain_nx2'))
        print(f'{name:<20s} t {run.tmax:g}, {nx} x {ny} x {mp.NZ} cells, L = {num(getkey(text, "xprobmax1")):.3f}, max_blocks '
              f'{getkey(text, "max_blocks"):>4s}: {hours(sec):>7s}, {nsnap:2d} snapshots {gb:4.1f} GB, record {rec:.2f} GB')
    for job, names in {'wice_test': list(TEST), **JOBS}.items():
        with open(os.path.join(DEST, f'{job}.slurm'), 'w') as f:
            f.write(slurm(job, names, sum(cost[n][0] for n in names), job == 'wice_test'))
    with open(os.path.join(DEST, 'submit_all.sh'), 'w') as f:
        f.write(SUBMIT.format(jobs=' '.join(JOBS)))
    os.chmod(os.path.join(DEST, 'submit_all.sh'), 0o755)
    every = [cost[n] for n in list(TEST) + list(RUNS)]
    print(f'all: {sum(c[0] for c in every) / 3600:.1f} GPU hours, {sum(c[2] + c[3] for c in every):.0f} GB')


def refs():
    """the CPU's records, thinned, after checking that the par files are the test's"""
    for name, run in TEST.items():
        cpu = mp.name_of(run)
        with open(os.path.join(OUTDIR, cpu, 'run.par')) as f:
            text = f.read()
        with open(os.path.join(DEST, f'{name}.par')) as f:
            for a, b in zip(text.splitlines(), f.read().splitlines(), strict=True):
                if a != b and a.split()[0] not in ('base_filename', 'max_blocks'):
                    raise SystemExit(f'{name} and {cpu} differ: {a} | {b}')
        subprocess.run([sys.executable, os.path.join(DEST, 'check_gpu.py'), '--write',
                        os.path.join(OUTDIR, cpu, f'{cpu}_front.dat'), os.path.join(DEST, f'{name}.ref')], check=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--refs', action='store_true', help='thin the CPU records of the GPU test')
    if ap.parse_args().refs:
        refs()
    else:
        main()
