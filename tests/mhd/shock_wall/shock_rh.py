"""Exact solution of the shock_wall and shock_frame cases, from their par files.

The Python twin of set_shock_parameters/solve_rh in mod_usr.fpp: it reads the
same par files (later files override earlier ones, as in AGILE), applies the
same units and solves the same oblique MHD Rankine-Hugoniot relations, so the
plotting scripts can draw the exact solution next to the simulation.

The two cases run the same shock in two frames. shock_wall runs it in the
downstream rest frame, against a wall at xprobmax1. ../shock_frame runs it in
the normal incidence frame of the shock, where it stays put, with an outflow
at xprobmax1. The frame is read from that boundary: the wall's momentum is
'asymm' there. --frame overrides it.

Run it on its own to see what a set of parameters gives before running AGILE:

    python shock_rh.py -i agile.par
    python shock_rh.py -i agile.par --theta 60 --mach 4

Needs numpy and f90nml (both in the project's environment).
"""

import argparse
import math
from dataclasses import dataclass

import f90nml
import numpy as np

# cgs constants, as in src/mod_constants.fpp
MP_CGS = 1.672621777e-24
KB_CGS = 1.3806488e-16

USR_DEFAULTS = dict(n_up=5.0, t_up=1.0e5, b_up=5.0, l_unit=1.0e4,
                    theta_bn=45.0, mach_a=3.0, init_mode='shock',
                    x_shock0=-1.0e30, sponge_width=-1.0, shock_speed=0.0)
MHD_DEFAULTS = dict(mhd_gamma=5.0 / 3.0, he_abundance=0.1, h_ion_fr=1.0,
                    he_ion_fr=1.0, he_ion_fr2=1.0)
FRAMES = ('wall', 'shock')


def frame_of(par):
    """'wall' for a shock_wall run (downstream rest frame, a wall at
    xprobmax1), 'shock' for a shock_frame run (the shock's normal incidence
    frame, an outflow at xprobmax1): the wall is the boundary whose momentum
    is 'asymm'. Without a &boundlist, 'wall'."""
    tb = par.get('boundlist', {}).get('typeboundary_max1')
    if tb is None:
        return 'wall'
    tb = [tb] if isinstance(tb, str) else tb
    return 'wall' if any(str(t).strip().lower() == 'asymm' for t in tb
                         if t is not None) else 'shock'


def read_par(files):
    """Merge the namelists of the par files, later files winning, the way
    AGILE reads them. Returns {group: {name: value}} with lower-case keys."""
    merged = {}
    for fname in files:
        nml = f90nml.read(fname)
        for group, values in nml.items():
            # a group can appear more than once; f90nml then gives a list
            blocks = values if isinstance(values, list) else [values]
            for block in blocks:
                merged.setdefault(group.lower(), {}).update(
                    {k.lower(): v for k, v in block.items()})
    return merged


@dataclass
class Units:
    """cgs units of the run, from the upstream plasma as in mod_usr.fpp"""
    numberdensity: float
    temperature: float
    length: float
    density: float
    pressure: float
    velocity: float
    time: float
    magneticfield: float

    @classmethod
    def from_upstream(cls, n_up, t_up, l_unit_km, he, h_ion, he_ion, he_ion2):
        a = 1.0 + 4.0 * he
        b = 1.0 + h_ion + he * (he_ion * (he_ion2 + 1.0) + 1.0)
        density = a * MP_CGS * n_up
        pressure = b * n_up * KB_CGS * t_up
        velocity = math.sqrt(pressure / density)
        length = l_unit_km * 1.0e5
        return cls(n_up, t_up, length, density, pressure, velocity,
                   length / velocity, math.sqrt(4.0 * math.pi * pressure))


def solve_rh(gam, rho1, p1, bx, by1, u1, nscan=4000, nbisect=200):
    """Fast-shock solution in the normal incidence frame: upstream velocity
    (u1,0,0) and field (bx,by1,0). Returns r, u2, by2, vy2, p2 (see solve_rh
    in mod_usr.fpp for the method)."""
    mflux = rho1 * u1

    def jump(r):
        u2 = u1 / r
        by2 = by1 * r * (u1**2 - bx**2 / rho1) / (u1**2 - r * bx**2 / rho1)
        vy2 = bx * (by2 - by1) / mflux
        p2 = p1 + mflux * (u1 - u2) + 0.5 * (by1**2 - by2**2)
        fe1 = u1 * (0.5 * rho1 * u1**2 + gam / (gam - 1) * p1 + by1**2)
        fe2 = (u2 * (0.5 * r * rho1 * (u2**2 + vy2**2) + gam / (gam - 1) * p2
                     + by2**2) - bx * vy2 * by2)
        return fe2 - fe1, (u2, by2, vy2, p2)

    rmax = (gam + 1) / (gam - 1)
    if bx != 0.0:
        rmax = min(rmax, u1**2 * rho1 / bx**2)
    ra = 1.0 + 1e-7 * (rmax - 1.0)
    fa = jump(ra)[0]
    for i in range(1, nscan + 1):
        rb = 1.0 + (rmax - 1.0) * (1e-7 + (1.0 - 2e-7) * i / nscan)
        fb = jump(rb)[0]
        if math.copysign(1.0, fa) != math.copysign(1.0, fb):
            break
        ra, fa = rb, fb
    else:
        raise ValueError("no fast-shock solution of the Rankine-Hugoniot "
                         "relations")
    for _ in range(nbisect):
        rc = 0.5 * (ra + rb)
        fc = jump(rc)[0]
        if math.copysign(1.0, fc) == math.copysign(1.0, fa):
            ra, fa = rc, fc
        else:
            rb = rc
    r = 0.5 * (ra + rb)
    return (r,) + jump(r)[1]


class ShockSolution:
    """Upstream and downstream states of the run, in code units and in the
    simulation frame, plus the units and the shock path.

    The jump is solved in the normal incidence frame (NIF): upstream
    (u1, 0, 0), downstream (u2, vy2, 0). The simulation frame moves at V
    relative to it: (u2, vy2, 0) for shock_wall (downstream at rest, shock
    moving at -u2), zero for shock_frame (shock at rest)."""

    # primitive variables in the order of the .dat/.vtu files
    names = ['rho', 'v1', 'v2', 'v3', 'p', 'b1', 'b2', 'b3']

    def __init__(self, par, frame=None):
        usr = dict(USR_DEFAULTS, **par.get('usr_list', {}))
        mhd = dict(MHD_DEFAULTS, **par.get('mhd_list', {}))
        mesh = par.get('meshlist', {})
        self.usr = usr
        self.frame = frame or frame_of(par)
        if self.frame not in FRAMES:
            raise ValueError(f"frame must be one of {FRAMES}, not '{self.frame}'")
        self.gamma = float(mhd['mhd_gamma'])
        self.units = Units.from_upstream(
            usr['n_up'], usr['t_up'], usr['l_unit'], mhd['he_abundance'],
            mhd['h_ion_fr'], mhd['he_ion_fr'], mhd['he_ion_fr2'])
        self.xmin = float(mesh.get('xprobmin1', 0.0))
        self.xmax = float(mesh.get('xprobmax1', 1.0))

        self.theta = float(usr['theta_bn'])
        self.mach_a = float(usr['mach_a'])
        self.rho1 = 1.0
        self.p1 = 1.0
        self.bmag = usr['b_up'] * 1e-5 / self.units.magneticfield
        th = math.radians(self.theta)
        self.bx = 0.0 if abs(math.cos(th)) < 1e-12 else self.bmag * math.cos(th)
        self.by1 = 0.0 if abs(math.sin(th)) < 1e-12 else self.bmag * math.sin(th)

        self.cs1 = math.sqrt(self.gamma * self.p1 / self.rho1)
        self.va1 = self.bmag / math.sqrt(self.rho1)
        ca = self.cs1**2 + self.va1**2
        self.cf1 = math.sqrt(0.5 * (ca + math.sqrt(max(
            ca**2 - 4 * self.cs1**2 * self.bx**2 / self.rho1, 0.0))))
        self.u1 = self.mach_a * self.va1
        if self.u1 <= self.cf1 * (1 + 1e-6):
            raise ValueError(f"mach_a = {self.mach_a} is below the fast speed "
                             f"at theta_bn = {self.theta}")
        (self.r, self.u2, self.by2, self.vy2, self.p2) = solve_rh(
            self.gamma, self.rho1, self.p1, self.bx, self.by1, self.u1)
        self.rho2 = self.r * self.rho1
        # the frame's velocity relative to the NIF (shock_frame: minus the
        # shock's own velocity, 0 by default); inflow v_x in the run
        self.V = (np.array([self.u2, self.vy2, 0.0]) if self.frame == 'wall'
                  else np.array([-float(usr['shock_speed']), 0.0, 0.0]))
        self.vin = self.u1 - self.V[0]
        x0 = float(usr['x_shock0'])
        length = self.xmax - self.xmin
        self.sponge_start = self.xmax
        if self.frame == 'shock':
            # as in shock_frame/mod_usr.fpp: 1/4 of the domain from the
            # inflow by default; the sponge layer, 1/4 of it by default
            self.x_start = (x0 if self.xmin < x0 < self.xmax
                            else self.xmin + 0.25 * length)
            w = float(usr['sponge_width'])
            if w < 0:
                w = 0.25 * length
            self.sponge_start = self.xmax - w
        elif usr['init_mode'] != 'shock':
            self.x_start = self.xmax
        elif self.xmin < x0 < self.xmax:
            self.x_start = x0
        else:                       # the default: 1/8 of the domain from the wall
            self.x_start = self.xmax - 0.125 * length

    @classmethod
    def from_files(cls, files, frame=None, **override):
        """Solution for the par files, with optional &usr_list overrides"""
        par = read_par(files)
        par.setdefault('usr_list', {}).update(override)
        return cls(par, frame)

    @property
    def beta(self):
        return 2.0 * self.p1 / self.bmag**2

    def upstream(self):
        """primitive upstream state (rho, v1, v2, v3, p, b1, b2, b3)"""
        return np.array([self.rho1, self.u1 - self.V[0], -self.V[1], 0.0,
                         self.p1, self.bx, self.by1, 0.0])

    def downstream(self):
        """primitive downstream state: at rest in the wall frame"""
        return np.array([self.rho2, self.u2 - self.V[0], self.vy2 - self.V[1],
                         0.0, self.p2, self.bx, self.by2, 0.0])

    def shock_position(self, t):
        return self.x_start - self.V[0] * np.asarray(t)

    def exact(self, x, t):
        """Exact primitive variables at positions x and time t, shape
        (len(x), 8)"""
        x = np.asarray(x)
        down = x > self.shock_position(t)
        return np.where(down[:, None], self.downstream()[None, :],
                        self.upstream()[None, :])

    def summary(self):
        u, kms = self.units, self.units.velocity * 1e-5
        if self.frame == 'wall':
            frame_rows = [
                ('inflow v_x (km/s)', self.vin * kms),
                ('inflow v_y (km/s)', -self.vy2 * kms),
                ('shock speed, -x (km/s)', self.u2 * kms),
                ('shock speed, -x (code)', self.u2),
                ('shock starts at x (code)', self.x_start)]
        else:
            frame_rows = [
                ('inflow v_x (km/s)', (self.u1 - self.V[0]) * kms),
                ('outflow v_x (km/s)', (self.u2 - self.V[0]) * kms),
                ('outflow v_y (km/s)', self.vy2 * kms),
                ('shock speed, x (code)', -self.V[0]),
                ('shock starts at x (code)', self.x_start),
                ('sponge layer from x (code)', self.sponge_start)]
        rows = [
            ('upstream n (cm^-3)', self.usr['n_up']),
            ('upstream T (K)', self.usr['t_up']),
            ('upstream |B| (nT)', self.usr['b_up']),
            ('unit of length (km)', u.length * 1e-5),
            ('unit of time (s)', u.time),
            ('unit of velocity (km/s)', kms),
            ('theta_Bn (deg)', self.theta),
            ('plasma beta', self.beta),
            ('sound speed (km/s)', self.cs1 * kms),
            ('Alfven speed (km/s)', self.va1 * kms),
            ('fast speed along the normal (km/s)', self.cf1 * kms),
            ('Alfven Mach number', self.u1 / self.va1),
            ('fast Mach number', self.u1 / self.cf1),
            ('sonic Mach number', self.u1 / self.cs1),
            ('compression ratio rho2/rho1', self.r),
            ('p2/p1', self.p2 / self.p1),
            ('T2/T1', (self.p2 / self.rho2) / (self.p1 / self.rho1)),
            ('B2/B1', math.hypot(self.bx, self.by2) / self.bmag),
            ('theta_Bn downstream (deg)',
             math.degrees(math.atan2(abs(self.by2), abs(self.bx)))),
        ] + frame_rows
        head = (f'{"frame":>36s}  {self.frame} ('
                + ('downstream at rest, wall at xprobmax1)' if self.frame == 'wall'
                   else 'normal incidence frame, shock at rest)'))
        return head + '\n' + '\n'.join(f'{name:>36s}  {value:.6e}'
                                       for name, value in rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('-i', nargs='+', required=True, metavar='PAR',
                    help='par file(s), as given to agile -i')
    ap.add_argument('--theta', type=float, help='override theta_bn (deg)')
    ap.add_argument('--mach', type=float, help='override mach_a')
    ap.add_argument('--frame', choices=FRAMES,
                    help='override the frame read from the par files')
    args = ap.parse_args()
    override = {}
    if args.theta is not None:
        override['theta_bn'] = args.theta
    if args.mach is not None:
        override['mach_a'] = args.mach
    print(ShockSolution.from_files(args.i, args.frame, **override).summary())


if __name__ == '__main__':
    main()
