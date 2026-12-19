"""The second batch of wICE runs (wice2/): par files and job scripts, from
run.par files in OUTDIR as for wice/. Only the fields a run's changes name
differ from its source: base_filename, wave_amp, the angle (wave_k,
xprobmax2 and the comment line), time_max with a box long enough for it
(x_shock0, xprobmax1, domain_nx1: make_pars.long_box, or that of a run named
as box), the resolution
(domain_nx1, domain_nx2, xprobmax3), dtsave_dat, and max_blocks: every
block on one GPU rank, plus 5%, in multiples of 16.

Each job's --time is 1.5 times an estimate from the first batch's logs:
cells times steps over the update rate, plus the output.

    python make_wice.py         # writes wice2/<run>.par, .slurm and submit_all.sh
"""
import importlib.util
import math
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
# this directory's make_pars, whatever else is on the path (wave_damping has one too)
_spec = importlib.util.spec_from_file_location('pilot_make_pars', os.path.join(HERE, 'make_pars.py'))
mp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mp)
OUTDIR, ShockSolution, shock_par = mp.OUTDIR, mp.ShockSolution, mp.shock_par
DEST = os.path.join(HERE, 'wice2')
# run: (source in OUTDIR, changes)
RUNS = {
    'wice_acp05_n128': ('wall_acp1_hlld_blend_n128', dict(angle=-0.5, dtsave=0.025)),
    'wice_acp1_e002_n128': ('wall_acp1_hlld_blend_n128', dict(amp=0.02, dtsave=0.025)),
    'wice_acp2_e002_n128': ('wall_acp2_hlld_blend', dict(amp=0.02, cells=128, dtsave=0.025)),
    'wice_ac_e00025_t3_n128': ('wice_ac_e00025_t2_n128', dict(tmax=3.0, box='wice_ac_e00006_t3_n128')),
    'wice_ac_e00025_t22_n256': ('wice_ac_e00025_t2_n128', dict(tmax=2.2, cells=256, dtsave=0.05)),
}
# the first batch (wice/ run.out): cells, update rate (cells per second, each
# of ssprk3's three stages counted); 18280 to 18320 steps per unit time at 128
# cells; 2.07 s of output per 218 MB snapshot
RATES = [(1245184, 9.36e7), (2129920, 1.067e8), (2588672, 1.085e8), (3031040, 1.120e8)]
STEPS_128 = 18320
STAGES = 3
IO_PER_MB = 2.07 / 218.3


def setkey(text, key, value):
    """the par line '   key = ...' with the value replaced"""
    new, n = re.subn(rf'^(\s*{re.escape(key)}\s*=\s*).*$', lambda m: m.group(1) + value, text, flags=re.M)
    if n != 1:
        raise ValueError(f'{key}: {n} lines')
    return new


def getkey(text, key):
    return re.search(rf'^\s*{re.escape(key)}\s*=\s*(.*)$', text, flags=re.M).group(1).strip()


def num(v):
    return float(v.split(',')[0].replace('d0', '').replace('d', 'e'))


def make(name, source, ch, u2):
    with open(os.path.join(OUTDIR, source, 'run.par')) as f:
        text = f.read()
    text = setkey(text, 'base_filename', f"'{name}'")
    if 'amp' in ch:
        text = setkey(text, 'wave_amp', f"{ch['amp']:.4e}")
    if 'angle' in ch:
        kx, ky = (float(v.replace('d0', '')) for v in getkey(text, 'wave_k').split(',')[:2])
        a = math.atan2(ky, kx) + math.radians(ch['angle'])
        kx, ky = 10.0 * math.cos(a), 10.0 * math.sin(a)
        text = setkey(text, 'wave_k', f'{kx:.16f}d0, {ky:.16f}d0, 0.0d0')
        text = setkey(text, 'xprobmax2', f'{1.0 / ky:.16f}d0')
        text = re.sub(r'angle of incidence [0-9.]+ deg', f'angle of incidence {math.degrees(a):.6f} deg', text)
    cells0 = int(getkey(text, 'domain_nx2'))           # one wavelength of k_y in as many cells
    cells = ch.get('cells', cells0)
    nx = int(getkey(text, 'domain_nx1')) * cells // cells0
    if 'tmax' in ch:
        if 'box' in ch:
            with open(os.path.join(OUTDIR, ch['box'], 'run.par')) as f:
                other = f.read()
            lx, x0 = num(getkey(other, 'xprobmax1')), num(getkey(other, 'x_shock0'))
            nx = int(getkey(other, 'domain_nx1')) * cells // int(getkey(other, 'domain_nx2'))
        else:
            lx, x0 = mp.long_box('ac', ch['tmax'], u2)
            nx = round(lx / mp.DX) * cells // 64
        text = setkey(text, 'time_max', f"{ch['tmax']}d0")
        text = setkey(text, 'x_shock0', f'{x0:.6f}d0')
        text = setkey(text, 'xprobmax1', f'{lx:.10f}d0')
    text = setkey(text, 'domain_nx1', str(nx))
    text = setkey(text, 'domain_nx2', str(cells))
    text = setkey(text, 'xprobmax3', f'{mp.NZ * 0.1 / cells:.10f}d0')
    if 'dtsave' in ch:
        text = setkey(text, 'dtsave_dat', f"{ch['dtsave']}d0")
    blocks = nx // 32 * (cells // 16)
    text = setkey(text, 'max_blocks', str(16 * math.ceil(1.05 * blocks / 16)))
    return text


def estimate(text):
    """(seconds, snapshots, GB of snapshots) for a par file"""
    nx, ny = int(getkey(text, 'domain_nx1')), int(getkey(text, 'domain_nx2'))
    cells = nx * ny * mp.NZ
    rate = RATES[-1][1] if cells >= RATES[-1][0] else float(
        __import__('numpy').interp(cells, [c for c, _ in RATES], [r for _, r in RATES]))
    tmax, dts = num(getkey(text, 'time_max')), num(getkey(text, 'dtsave_dat'))
    steps = STEPS_128 * ny / 128 * tmax
    nsnap = round(tmax / dts) + 1
    mb = cells * 9 * 8 / 2**20
    return cells * steps * STAGES / rate + nsnap * mb * IO_PER_MB, nsnap, nsnap * mb * 2**20 / 1e9


SLURM = """#!/bin/bash -l
#SBATCH --job-name={name}
#SBATCH --clusters=wice
#SBATCH --partition=gpu_a100
#SBATCH --account=lp_cmpa
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=1
#SBATCH --time={time}
#SBATCH --output=%x-%j.out

# {name}: shock_wall, {cells} cells per wavelength, one A100 (estimate {est:.1f} h).
module load cluster/wice/gpu_a100
module load OpenMPI/5.0.8-nvidia-compilers-25.9-CUDA-12.9.1
export OMPI_FC=nvfortran

PAR=$VSC_DATA/AGILE/tests/mhd/shock_wave_pilot/wice2/{name}.par
RUN=$VSC_SCRATCH/shock_pilot/{name}
mkdir -p $RUN && cd $RUN
cp $PAR run.par
cp -L $VSC_DATA/AGILE/tests/mhd/shock_wall/agile ./agile   # own copy: a later rebuild can't change a queued run
nvidia-smi -L
mpirun -np 1 ./agile -i run.par > run.out 2>&1
tail -3 run.out
"""


def main():
    os.makedirs(DEST, exist_ok=True)
    u2 = ShockSolution(shock_par()).u2
    lines = []
    for name, (source, ch) in RUNS.items():
        text = make(name, source, ch, u2)
        sec, nsnap, gb = estimate(text)
        limit = 900 * math.ceil(1.5 * sec / 900)
        with open(os.path.join(DEST, f'{name}.par'), 'w') as f:
            f.write(text)
        with open(os.path.join(DEST, f'{name}.slurm'), 'w') as f:
            f.write(SLURM.format(name=name, time=f'{limit // 3600:02d}:{limit % 3600 // 60:02d}:00',
                                 cells=int(getkey(text, 'domain_nx2')), est=sec / 3600))
        lines.append(f'{name:<26s} from {source:<28s} {sec / 3600:5.2f} h, --time {limit / 3600:5.2f} h, '
                     f'{nsnap} snapshots, {gb:5.1f} GB, max_blocks {getkey(text, "max_blocks")}')
    with open(os.path.join(DEST, 'submit_all.sh'), 'w') as f:
        f.write('#!/bin/bash\n# Submit the second batch (run from any directory on a wICE login node): the three runs\n'
                '# above theta_c, and one of the two eps = 0.0025 runs.\n'
                'cd $VSC_DATA/AGILE/tests/mhd/shock_wave_pilot/wice2\n'
                + ''.join(f'sbatch {n}.slurm\n' for n in list(RUNS)[:3])
                + f'sbatch {list(RUNS)[3]}.slurm        # or:\n# sbatch {list(RUNS)[4]}.slurm\n')
    os.chmod(os.path.join(DEST, 'submit_all.sh'), 0o755)
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
