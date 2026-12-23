"""
linear_solver.py

Linear theory of a corrugated planar fast MHD shock in ideal MHD: the response of the front to an incident wave and
the free modes of the front (spontaneous emission and growing corrugations).  This is the code with which the
calculations of Paper I were made, "Corrugation of collisionless fast-magnetosonic shocks. I. Driven response and
free modes of the front".  Parts 1 to 4 are the code of the paper as it was run, collected in one file.  The only
changes are the import lines, two comments that pointed to other files, a renamed helper in Part 2b, and the choice
of amplitude in Part 3, whose default is the measure of the paper (below).  Part 5 holds the rules with which the
paper classifies the shocks and finds the onset of emission.  Part 6 adds functions for common tasks, with the
treatment of special directions that the paper's single-wave maps used, and Part 7 is a self-test
(python linear_solver.py, a few seconds) that recomputes numbers printed in the paper.

Requirements: Python 3, numpy, scipy, sympy (Part 1 builds the flux Jacobians symbolically, 1-2 s at import).

The problem
  A planar fast shock at rest; the front is displaced to x = zeta(y, z, t).  Upstream (1) fills x < 0 and flows
  along +x, downstream (2) fills x > 0.  Perturbations ~ exp[i(k_x x + k_y y + k_z z - omega t)].
  The linearized jump conditions at the moving, tilted front contain zeta and the amplitudes of the six outgoing
  downstream waves (entropy, two Alfven, three magnetosonic; radiation condition: Im k_x > 0 at omega + i0).
  Six conditions (mass, three momentum, two tangential induction; div B is linearly dependent for omega != 0) give
  the six amplitudes; the energy condition then gives
        k_perp D(Omega, phi) zeta = S,
  with D the dispersion function of the front, Omega = omega/k_perp the along-front phase speed and S the forcing
  of the incident wave.  With S = 0 the zeros of D are the free modes: a real zero above the critical phase speed
  Omega_c(phi) is spontaneous emission, a zero with Im Omega > 0 a growing corrugation.
  Damping (Paper I, Appendix C): the six downstream waves and the motion of the front at Omega + i nu/k_perp, the
  incident wave at real Omega, and the div B condition dropped (Part 2b, used by wave_response and D_front for nu > 0).

Geometry and conventions
  B_1 = B_1 (cos theta_Bn, 0, sin theta_Bn),  V_1 = (U_1, 0, 0),  V_2 = (U_2, 0, V_z2),  [[A]] = A_2 - A_1.
  k_perp = k_perp (0, sin phi, cos phi): phi is measured from +z, the direction of B_1perp, toward +y.
  phi = 0 is k_perp along B_1perp, phi = 180 deg against it; phi and -phi are equivalent (reflection y -> -y).
  Incident wave: k_hat = (cos theta_k, sin theta_k sin phi, sin theta_k cos phi), theta_k measured from +x.
  Shock-frame frequency omega = k_x U_1 + omega'(k), with omega' >= 0 the upstream plasma-frame frequency (the sense
  whose phase velocity is along k_hat).  A wave with omega < 0 is the complex conjugate of the one at (-k, -omega).
  The critical angles are those at which Omega = Omega_c(phi) or Omega = -Omega_c(phi + 180 deg); between them the
  transmitted fast wave is evanescent.
  A frame with B_1 in the x-y plane (B_1perp along +y) maps on this one by y <-> z.
  Angles: the functions of Parts 2 and 3 (critical_speed, emission_zeros, khat_of) take radians, Parts 4 to 6 degrees.

Units
  rho_1 = 1, v_A1 = 1, p_1 = beta/2 (beta the upstream total plasma beta), gamma = 5/3 unless given.
  Parts 1 to 3 use Heaviside-Lorentz units (|B_1| = 1), Part 4 Gaussian units (B_1 = (4 pi)^1/2); the speeds,
  frequencies and D are the same numbers in both.  Speeds are in units of v_A1, so U_1 = M_A; frequencies are per
  unit wavenumber.  The paper quotes D in units of rho_1 U_1^3 (divide by U_1^3) and the emission criterion as
  D_c/(i Omega_c rho_1 U_1^2).

Amplitude of the incident wave
  As in the paper, the forcing is proportional to the amplitude eps of the incident wave, which is |dV|/v_A1 for fast,
  Alfven and slow waves and |d rho|/rho_1 for entropy waves, with |dV| and |d rho| the peak amplitudes: norm="paper",
  the default.  |dV| vanishes for no fast, Alfven or slow wave, so the response per unit eps is finite in every
  direction.  Also available: norm="drho", "dB", "energy" and "v3" (the measure of the first production maps,
  |dB|/B_1 for fast and Alfven, |d rho|/rho_1 for slow and entropy waves); these vanish along +-B_1 for some families,
  where the response per unit amplitude diverges (see amplitude()).  Entropy waves are always measured by |d rho|/rho_1.
  zeta k and the slope s = k_perp |zeta| are per unit eps and independent of the wavelength.  slope() of Part 3 keeps
  its name from the production code and returns |k||zeta| per unit amplitude, which wave_response calls the ripple.

Special directions
  Along +-B_1 the Alfven wave and the magnetosonic wave with phase speed v_A1 there (fast if v_A1 > c_s1, slow if
  c_s1 > v_A1) are degenerate, so the polarization and the response depend on the direction of approach; on the
  circle k_hat.B_1 = 0 Alfven, slow and entropy waves have omega' = 0 and the downstream slow roots merge with the
  entropy root.  The raw functions of Parts 2 and 3 return unreliable values at these directions; wave_response
  returns nan along +-B_1 and the one-sided limit on the circle, the rules of the paper's single-wave maps.

Contents
  Part 1  densities, fluxes and Jacobians of the conservation laws (symbolic)
  Part 2  Shock (Rankine-Hugoniot state); downstream roots and eigenvectors; front_response (D and the row
          functional that gives S); critical_speed (Omega_c); emission_zeros (real zeros of D above Omega_c)
  Part 2b damped_response (the damped front of the paper)
  Part 3  incident waves of the four families ("F", "A", "S", "E"); slope (|k||zeta|) per unit amplitude
  Part 4  Front, the second formulation used for the classification, the onsets and the growth rates:
          D at Omega_c with the double root (D_critical, dc_refined), real_zeros, the argument-principle count
          winding_count, newton_zero, find_uhp_zeros
  Part 5  the rules of the paper: emits (D_c/(i Omega_c) < 0 at one of 13 azimuths), onset (M_on), beta_star
  Part 6  shock, wave_response, special_directions, critical_phase_speed, critical_angles, D_front, Dc_criterion,
          emitting_azimuths, emission_phase_speed, growing_modes
  Part 7  self_test

Quick start
  import linear_solver as ls
  sh = ls.shock(45.0, 1.6, MA=3.0)                     # theta_Bn (deg), beta, and M_A or M_f
  r = ls.wave_response(sh, "F", 43.3, 45.0)             # fast wave at theta_k = 43.3 deg, phi = 45 deg
  print(r["ripple"], r["slope"], r["phase"])            # |zeta||k|/eps, k_perp|zeta|/eps, phase of zeta
  print(ls.wave_response(sh, "F", 43.3, 45.0, nu=0.04)["slope"])   # damped at nu = 0.04 k_perp v_A1
  print(ls.critical_phase_speed(sh, 180.0))             # Omega_c at phi = 180 deg, units of v_A1
  print(ls.Dc_criterion(45.0, 1.6, sh.Mf, 180.0))       # dict: Dc = D_c/(i Omega_c rho_1 U_1^2) < 0 means emission
  print(ls.onset(45.0, 1.6)["M_on"])                    # onset of emission M_on (rule of Figure 4(a))
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import itertools
import numpy as np
import sympy as sp
import scipy.linalg as sla
from scipy.optimize import brentq, minimize_scalar


# =====================================================================================================================
# Part 1. Conservation laws of ideal MHD: densities Q, fluxes F_j and their Jacobians (Heaviside-Lorentz units)
# =====================================================================================================================
GAM = 5.0/3.0

# ---------- symbolic Jacobians ----------
_rho,_ux,_uy,_uz,_p,_bx,_by,_bz,_g = sp.symbols('rho ux uy uz p bx by bz g')
_W = [_rho,_ux,_uy,_uz,_p,_bx,_by,_bz]
_u = sp.Matrix([_ux,_uy,_uz]); _b = sp.Matrix([_bx,_by,_bz])
_P = _p + (_b.dot(_b))/2
def _Q():
    return [_rho, _rho*_ux, _rho*_uy, _rho*_uz, _bx, _by, _bz,
            _rho*_u.dot(_u)/2 + _p/(_g-1) + _b.dot(_b)/2, sp.Integer(0)]
def _F(j):
    d = [0,0,0]; d[j]=1
    rows = [_rho*_u[j]]
    for i in range(3):
        rows.append(_rho*_u[j]*_u[i] + _P*d[i] - _b[j]*_b[i])
    for i in range(3):
        rows.append(_u[j]*_b[i] - _b[j]*_u[i])
    Lam = _rho*_u.dot(_u)/2 + _g/(_g-1)*_p + _b.dot(_b)
    rows.append(Lam*_u[j] - _u.dot(_b)*_b[j])
    rows.append(_b[j])
    return rows
_Qs = sp.Matrix(_Q()); _Fs = [sp.Matrix(_F(j)) for j in range(3)]
_A0 = _Qs.jacobian(_W); _Aj = [F.jacobian(_W) for F in _Fs]
fQ = sp.lambdify([_W,_g], _Qs, 'numpy'); fF = [sp.lambdify([_W,_g], F, 'numpy') for F in _Fs]
fA0 = sp.lambdify([_W,_g], _A0, 'numpy'); fAj = [sp.lambdify([_W,_g], A, 'numpy') for A in _Aj]
RSEL = [0,1,2,3,5,6,7,8]  # drop indx (its x-flux is identically zero)
ROWNAMES = ['mass','momx','momy','momz','indy','indz','energy','div']

def Qv(W, g=GAM): return np.array(fQ(W,g),dtype=float).ravel()
def Fv(W, j, g=GAM): return np.array(fF[j](W,g),dtype=float).ravel()
def A0(W, g=GAM): return np.array(fA0(W,g),dtype=float)
def Aj(W, j, g=GAM): return np.array(fAj[j](W,g),dtype=float)


# =====================================================================================================================
# Part 2. Driven response (production solver): shock, downstream waves, D and S, critical phase speed
# =====================================================================================================================
I_MASS, I_MX, I_MY, I_MZ, I_INDY, I_INDZ, I_EN, I_DIV = range(8)
EPS_CLASS = 1e-8            # causal shift used only to classify roots (see downstream_roots)
import itertools
PERM4 = np.array(list(itertools.permutations(range(4))))


# ---------------------------------------------------------------------------------------
# base state
# ---------------------------------------------------------------------------------------
def fast_normal_speed(beta, theta_deg, g=GAM):
    th = np.radians(theta_deg)
    cs2 = g * beta / 2.0
    a2 = cs2 + 1.0
    return np.sqrt(0.5 * (a2 + np.sqrt(a2 * a2 - 4.0 * cs2 * np.cos(th) ** 2)))


class Shock:
    """Planar oblique fast shock in the manuscript convention."""

    def __init__(self, theta_deg, beta, Mf, g=GAM):
        self.theta, self.beta, self.Mf, self.g = float(theta_deg), float(beta), float(Mf), g
        th = np.radians(theta_deg)
        self.Bx, self.Bz1 = np.cos(th), np.sin(th)
        self.p1 = beta / 2.0
        self.U1 = Mf * fast_normal_speed(beta, theta_deg, g)
        self.W1 = np.array([1.0, self.U1, 0.0, 0.0, self.p1, self.Bx, 0.0, self.Bz1])
        self.r = self._solve_r()
        self.W2 = self._down(self.r)
        self.rho2, self.U2, self.Vz2, self.p2, self.Bz2 = (self.W2[0], self.W2[1], self.W2[3],
                                                           self.W2[4], self.W2[7])
        # flux Jacobians and base-state jumps (py, HL units)
        self.Ax1 = Aj(self.W1, 0, g)[RSEL]
        self.Ax2 = Aj(self.W2, 0, g)[RSEL]
        self.A01 = A0(self.W1, g)[RSEL]
        self.Ay1 = Aj(self.W1, 1, g)[RSEL]
        self.Az1 = Aj(self.W1, 2, g)[RSEL]
        self.dQ = (Qv(self.W2, g) - Qv(self.W1, g))[RSEL]
        self.dFy = (Fv(self.W2, 1, g) - Fv(self.W1, 1, g))[RSEL]
        self.dFz = (Fv(self.W2, 2, g) - Fv(self.W1, 2, g))[RSEL]
        self.rh_res = (Fv(self.W2, 0, g) - Fv(self.W1, 0, g))
        # downstream speeds
        self.c2sq = g * self.p2 / self.rho2
        self.ax2 = self.Bx / np.sqrt(self.rho2)
        self.az2 = self.Bz2 / np.sqrt(self.rho2)
        self.c1sq = g * self.p1
        A2 = self.ax2 ** 2 + self.az2 ** 2
        disc = np.sqrt((self.c2sq + A2) ** 2 - 4 * self.c2sq * self.ax2 ** 2)
        self.vfn2 = np.sqrt(0.5 * (self.c2sq + A2 + disc))
        self.vsn2 = np.sqrt(max(0.5 * (self.c2sq + A2 - disc), 0.0))
        self.vAn2 = self.ax2
        self.MA1 = self.U1          # v_A1 = 1

    def _down(self, r):
        U1, Bx, Bz1, p1 = self.U1, self.Bx, self.Bz1, self.p1
        m = U1
        U2 = U1 / r
        Bz2 = Bz1 * r * (U1 ** 2 - Bx ** 2) / (U1 ** 2 - r * Bx ** 2)
        Vz2 = Bx * (Bz2 - Bz1) / m
        p2 = m * U1 + p1 + 0.5 * Bz1 ** 2 - m * U2 - 0.5 * Bz2 ** 2
        return np.array([r, U2, 0.0, Vz2, p2, Bx, 0.0, Bz2])

    def _eres(self, r):
        W2 = self._down(r)
        return Fv(W2, 0, self.g)[7] - Fv(self.W1, 0, self.g)[7]

    def _solve_r(self):
        g = self.g
        rmax = (g + 1) / (g - 1)
        if self.Bx > 0:
            rmax = min(rmax, self.U1 ** 2 / self.Bx ** 2)
        grid = np.linspace(1 + 1e-9, rmax * (1 - 1e-9), 1601)
        f = np.array([self._eres(r) for r in grid])
        cands = []
        for i in np.nonzero(np.sign(f[:-1]) != np.sign(f[1:]))[0]:
            if not (np.isfinite(f[i]) and np.isfinite(f[i + 1])):
                continue
            rr = brentq(self._eres, grid[i], grid[i + 1], xtol=1e-15, rtol=1e-15)
            W2 = self._down(rr)
            if W2[4] <= 0:
                continue
            c2 = g * W2[4] / W2[0]
            ax = W2[5] / np.sqrt(W2[0]); az = W2[7] / np.sqrt(W2[0])
            A2 = ax * ax + az * az
            vf = np.sqrt(0.5 * (c2 + A2 + np.sqrt((c2 + A2) ** 2 - 4 * c2 * ax * ax)))
            if ax < W2[1] < vf:
                cands.append(rr)
        if len(cands) != 1:
            raise RuntimeError(f"fast-shock root not unique: {cands}")
        return cands[0]


# ---------------------------------------------------------------------------------------
# small batched polynomial helpers (coefficients lowest order first, last axis)
# ---------------------------------------------------------------------------------------
def _pmul(a, b):
    na, nb = a.shape[-1], b.shape[-1]
    out = np.zeros(a.shape[:-1] + (na + nb - 1,), dtype=np.result_type(a, b))
    for i in range(na):
        out[..., i:i + nb] += a[..., i:i + 1] * b
    return out


def _peval(c, x):
    y = c[..., -1]
    for j in range(c.shape[-1] - 2, -1, -1):
        y = y * x + c[..., j]
    return y


def _pder(c):
    n = c.shape[-1]
    return c[..., 1:] * np.arange(1, n)


def _cbrt(z):
    return np.abs(z) ** (1.0 / 3.0) * np.exp(1j * np.angle(z) / 3.0)


def quartic_roots_ferrari(c):
    """Closed-form roots of batched quartics (Ferrari, complex arithmetic)."""
    lead = c[..., 4]
    b, cc, d, e = (c[..., 3] / lead, c[..., 2] / lead, c[..., 1] / lead, c[..., 0] / lead)
    p = cc - 3 * b * b / 8
    q = d - b * cc / 2 + b ** 3 / 8
    r = e - b * d / 4 + b * b * cc / 16 - 3 * b ** 4 / 256
    # resolvent cubic m^3 + p m^2 + (p^2/4 - r) m - q^2/8 = 0
    a2, a1, a0 = p, p * p / 4 - r, -q * q / 8
    P = a1 - a2 * a2 / 3
    Q = 2 * a2 ** 3 / 27 - a2 * a1 / 3 + a0
    disc = np.sqrt(Q * Q / 4 + P ** 3 / 27 + 0j)
    u3a = -Q / 2 + disc
    u3b = -Q / 2 - disc
    u3 = np.where(np.abs(u3a) >= np.abs(u3b), u3a, u3b)
    u = _cbrt(u3)
    best = None
    om3 = np.exp(2j * np.pi / 3)
    for kk in range(3):
        uk = u * om3 ** kk
        vk = np.where(np.abs(uk) > 0, -P / (3 * np.where(np.abs(uk) > 0, uk, 1.0)), 0.0)
        mk = uk + vk - a2 / 3
        best = mk if best is None else np.where(np.abs(mk) > np.abs(best), mk, best)
    m = best
    s2m = np.sqrt(2 * m + 0j)
    s2m_safe = np.where(np.abs(s2m) > 0, s2m, 1.0)
    t = q / (2 * s2m_safe)
    roots = []
    for sg in (+1, -1):
        # y^2 + sg*(s2m y - t) + p/2 + m = 0
        B_ = sg * s2m
        C_ = p / 2 + m - sg * t
        dq = np.sqrt(B_ * B_ - 4 * C_ + 0j)
        roots.append((-B_ + dq) / 2)
        roots.append((-B_ - dq) / 2)
    y = np.stack(roots, axis=-1)
    return y - (b / 4)[..., None]


def quartic_roots(c):
    """Roots of batched quartics c[...,0..4] (lowest first): closed form (Ferrari),
    polished by Newton; rows where the closed form fails fall back to companion
    eigenvalues."""
    x = quartic_roots_ferrari(c)
    bad = ~np.all(np.isfinite(x), axis=-1)
    if np.any(bad):
        lead = c[bad, 4]
        b = c[bad, :4] / lead[:, None]
        C = np.zeros((bad.sum(), 4, 4), dtype=complex)
        C[:, 0, :] = -b[:, ::-1]
        C[:, 1, 0] = 1.0; C[:, 2, 1] = 1.0; C[:, 3, 2] = 1.0
        x[bad] = np.linalg.eigvals(C)
    d = _pder(c)
    f = _peval(c[:, None, :], x)
    for _ in range(4):
        fp = _peval(d[:, None, :], x)
        ok = np.abs(fp) > 0
        dx = np.where(ok, f / np.where(ok, fp, 1.0), 0.0)
        xn = x - dx
        fn = _peval(c[:, None, :], xn)
        acc = np.abs(fn) < np.abs(f)          # safeguarded: accept only improving steps
        x = np.where(acc, xn, x)
        f = np.where(acc, fn, f)
    return x


# ---------------------------------------------------------------------------------------
# eigenvectors (primitive state: drho, dvx, dvy, dvz, dp, dBx, dBy, dBz), HL units
# ---------------------------------------------------------------------------------------
def ms_eigvec(k, wp, rho, B, csq):
    """Magnetosonic eigenvector for wavevector k (N,3, complex ok) and plasma-frame
    frequency wp (N,): dv = wp^2 k - (k.a) K a  (a = B/sqrt(rho), K = k.k bilinear)."""
    a = B / np.sqrt(rho)
    ka = k @ a
    K = np.sum(k * k, axis=1)
    dv = (wp ** 2)[:, None] * k - (ka * K)[:, None] * a[None, :]
    kdv = np.sum(k * dv, axis=1)
    drho = rho * kdv / wp
    dp = csq * drho
    kB = k @ B
    dB = (B[None, :] * kdv[:, None] - dv * kB[:, None]) / wp[:, None]
    out = np.zeros((k.shape[0], 8), dtype=complex)
    out[:, 0] = drho; out[:, 1:4] = dv; out[:, 4] = dp; out[:, 5:8] = dB
    return out


def alf_eigvec(k, sgn, rho, B):
    """Alfven eigenvector: dv = k x a, dB = -sgn sqrt(rho) dv for wp = sgn k.a."""
    a = B / np.sqrt(rho)
    dv = np.cross(k, np.broadcast_to(a, k.shape))
    out = np.zeros((k.shape[0], 8), dtype=complex)
    out[:, 1:4] = dv
    out[:, 5:8] = -np.asarray(sgn)[..., None] * np.sqrt(rho) * dv
    return out


def energy_density(psi, rho, csq):
    """Time-averaged plasma-frame wave energy density of Re[psi e^{i theta}]:
    (1/2)[rho|dv|^2/2 + |dB|^2/2 + |dp|^2/(2 rho c^2)] (HL)."""
    kin = rho * np.sum(np.abs(psi[:, 1:4]) ** 2, axis=1)
    mag = np.sum(np.abs(psi[:, 5:8]) ** 2, axis=1)
    th = np.abs(psi[:, 4]) ** 2 / (rho * csq) if csq > 0 else 0.0
    return 0.25 * (kin + mag + th)


# ---------------------------------------------------------------------------------------
# incident (upstream) waves
# ---------------------------------------------------------------------------------------
def upstream_phase_speed(sh, khat, fam, sgn):
    """Plasma-frame frequency per unit |k| for family fam in {'A','F','S'} and sign sgn.
    'A': wp = sgn k.v_A (Elsasser sense: sgn=+1 propagates along +B_1).
    'S': wp = sgn sign(cos Theta_kB) v_s (propagates along sgn B_1).
    'F': wp = sgn v_f."""
    B1 = sh.W1[5:8]
    cosT = khat @ B1
    csq, a2 = sh.c1sq, 1.0
    disc = np.sqrt(np.maximum((csq + a2) ** 2 - 4 * csq * a2 * cosT ** 2, 0.0))
    if fam == "A":
        return sgn * cosT
    if fam == "F":
        return sgn * np.sqrt(0.5 * (csq + a2 + disc))
    if fam == "S":
        # v_s = |cosT| sqrt(2 csq a2/(csq + a2 + disc)) (no cancellation)
        return sgn * cosT * np.sqrt(2 * csq * a2 / (csq + a2 + disc))
    raise ValueError(fam)


def incident_wave(sh, khat, fam, sgn):
    """omega (per unit |k|, shock frame), the unit-energy eigenvector psi_inc (N,8), and
    the upstream shock-frame normal group velocity v_gx1 for incident directions khat (N,3)."""
    khat = np.asarray(khat, float)
    wp = upstream_phase_speed(sh, khat, fam, sgn)
    om = khat[:, 0] * sh.U1 + wp
    B1 = sh.W1[5:8]
    if fam == "A":
        psi = alf_eigvec(khat.astype(complex), np.full(khat.shape[0], float(sgn)), 1.0, B1)
    else:
        psi = ms_eigvec(khat.astype(complex), wp.astype(complex), 1.0, B1, sh.c1sq)
    e = energy_density(psi, 1.0, sh.c1sq)
    psi = psi / np.sqrt(e)[:, None]
    return om, psi, wp


def upstream_vgx(sh, khat, fam, sgn, h=1e-6):
    """Shock-frame x-group velocity of the incident wave, U1 + d wp/d k_x (numerical)."""
    kp = khat.copy(); km = khat.copy()
    kp[:, 0] += h; km[:, 0] -= h
    np_ = np.linalg.norm(kp, axis=1); nm = np.linalg.norm(km, axis=1)
    wpp = upstream_phase_speed(sh, kp / np_[:, None], fam, sgn) * np_
    wpm = upstream_phase_speed(sh, km / nm[:, None], fam, sgn) * nm
    return sh.U1 + (wpp - wpm) / (2 * h)


# ---------------------------------------------------------------------------------------
# downstream solve
# ---------------------------------------------------------------------------------------
def ms_quartic_coeffs(sh, om, ky, kz):
    """Coefficients (N,5) of F(k_x) = wp^4 - (c^2+a^2) K wp^2 + c^2 (k.a)^2 K."""
    N = om.shape[0]
    U2, Vz2, ax, az, csq = sh.U2, sh.Vz2, sh.ax2, sh.az2, sh.c2sq
    A2 = ax * ax + az * az
    w0 = om - kz * Vz2
    wp = np.stack([w0, np.full(N, -U2, dtype=complex)], axis=-1)
    P1 = _pmul(wp, wp)
    P2 = _pmul(P1, P1)
    kp2 = (ky * ky + kz * kz).astype(complex)
    K = np.stack([kp2, np.zeros(N, complex), np.ones(N, complex)], axis=-1)
    ka = np.stack([(kz * az).astype(complex), np.full(N, ax, dtype=complex)], axis=-1)
    ka2 = _pmul(ka, ka)
    return P2 - (csq + A2) * _pmul(K, P1) + csq * _pmul(K, ka2)


def ms_group_velocity(sh, om, kx, ky, kz):
    """Shock-frame group velocity (vx, vy, vz) of a magnetosonic root (downstream)."""
    U2, Vz2, ax, az, csq = sh.U2, sh.Vz2, sh.ax2, sh.az2, sh.c2sq
    A2 = ax * ax + az * az
    wp = om - kx * U2 - kz * Vz2
    K = kx * kx + ky * ky + kz * kz
    ka = kx * ax + kz * az
    Fw = 4 * wp ** 3 - 2 * (csq + A2) * K * wp
    FK = -(csq + A2) * wp ** 2 + csq * ka ** 2
    Fka = 2 * csq * ka * K
    vx = U2 - (2 * kx * FK + ax * Fka) / Fw
    vy = -(2 * ky * FK) / Fw
    vz = Vz2 - (2 * kz * FK + az * Fka) / Fw
    return vx, vy, vz


def downstream_roots(sh, om, ky, kz):
    """Six outgoing downstream roots at (om, ky, kz), om real or complex.
    Radiation condition: a root is retained if Im k_x > 0 at om + i*shift (causality),
    shift = EPS_CLASS (|om| + k_perp U_1).  The retained roots returned are the unshifted
    roots matched one to one (best permutation) to the retained shifted roots, so D is
    evaluated at om itself.  Returns kx (N,6) = [entropy, alf+, alf-, ms, ms, ms], the flag
    'ev' (retained fast root complex, i.e. evanescent), the flag 'slowc' (another retained
    ms root complex beyond round-off) and the number of retained shifted ms roots."""
    om = np.asarray(om, complex)
    ky = np.asarray(ky, float); kz = np.asarray(kz, float)
    N = om.shape[0]
    U2, Vz2, ax, az = sh.U2, sh.Vz2, sh.ax2, sh.az2
    kp = np.sqrt(ky * ky + kz * kz)
    omc = om + 1j * EPS_CLASS * (np.abs(om) + kp * sh.U1)
    w0 = om - kz * Vz2
    k_ent = w0 / U2
    ka0 = kz * az
    k_ap = (w0 - ka0) / (U2 + ax)      # wp = +k.a
    k_am = (w0 + ka0) / (U2 - ax)      # wp = -k.a
    r0 = quartic_roots(ms_quartic_coeffs(sh, om, ky, kz))
    rc = quartic_roots(ms_quartic_coeffs(sh, omc, ky, kz))
    keepc = rc.imag > 0
    nkeep = keepc.sum(axis=1)
    for eps2 in (1e-6, 1e-4):           # near-double roots (slow crossing): larger shift
        bad = nkeep != 3
        if not np.any(bad):
            break
        omb = om[bad] + 1j * eps2 * (np.abs(om[bad]) + kp[bad] * sh.U1)
        rb = quartic_roots(ms_quartic_coeffs(sh, omb, ky[bad], kz[bad]))
        kb = rb.imag > 0
        good = kb.sum(axis=1) == 3
        idx = np.nonzero(bad)[0][good]
        rc[idx] = rb[good]; keepc[idx] = kb[good]; nkeep[idx] = 3
    d = np.abs(rc[:, None, :] - r0[:, PERM4])            # rc[a] <-> r0[perm[a]]
    p = np.argmin(d.max(axis=2), axis=1)
    perm = PERM4[p]
    keep0 = np.zeros_like(keepc)
    rows = np.arange(N)[:, None]
    keep0[rows, perm] = keepc
    order = np.argsort(~keep0, axis=1, kind="stable")
    rs = np.take_along_axis(r0, order, axis=1)[:, :3]
    kx = np.column_stack([k_ent, k_ap, k_am, rs])
    # fast/slow labels of all four roots: x = w'^2/K equals one root of
    # x^2 - (c^2 + A^2) x + c^2 (k.a)^2/K = 0; the fast root is x_+ (principal square root)
    csq = sh.c2sq
    A2 = ax * ax + az * az
    wp0 = om[:, None] - r0 * U2 - kz[:, None] * Vz2
    K0 = r0 * r0 + (kp * kp)[:, None]
    ka = r0 * ax + kz[:, None] * az
    xr = wp0 * wp0 / K0
    sq = np.sqrt((csq + A2) ** 2 - 4 * csq * ka * ka / K0 + 0j)
    dp_ = np.abs(xr - 0.5 * (csq + A2 + sq)); dm_ = np.abs(xr - 0.5 * (csq + A2 - sq))
    isfast = dp_ < dm_
    fast_r = np.take_along_axis(isfast, order, axis=1)[:, :3]
    scale = np.abs(rs) + kp[:, None] + np.abs(om)[:, None] / U2
    cplx = np.abs(rs.imag) / scale > 1e-7
    ev = np.any(cplx & fast_r, axis=1)
    slowc = np.any(cplx & ~fast_r, axis=1)
    # label consistency: one retained fast and two retained slow roots
    nkeep = np.where(fast_r.sum(axis=1) == 1, nkeep, -nkeep)
    return kx, ev, slowc, nkeep


def downstream_columns(sh, om, ky, kz, kx):
    """Flux columns A_x2 psi_j (N,8,6) of the six retained waves (unit-norm psi_j)."""
    om = np.asarray(om, complex)
    N = om.shape[0]
    rho2 = sh.rho2
    B2 = sh.W2[5:8]
    V2 = sh.W2[1:4]
    psis = np.zeros((N, 6, 8), dtype=complex)
    psis[:, 0, 0] = 1.0                                   # entropy
    for j, sgn in ((1, +1.0), (2, -1.0)):
        k = np.stack([kx[:, j], ky.astype(complex), kz.astype(complex)], axis=-1)
        psis[:, j, :] = alf_eigvec(k, np.full(N, sgn), rho2, B2)
    for j in (3, 4, 5):
        k = np.stack([kx[:, j], ky.astype(complex), kz.astype(complex)], axis=-1)
        wp = om - k @ V2
        psis[:, j, :] = ms_eigvec(k, wp, rho2, B2, sh.c2sq)
    nrm = np.sqrt(np.sum(np.abs(psis) ** 2, axis=2))
    psis = psis / nrm[..., None]
    cols = np.einsum("ab,njb->naj", sh.Ax2, psis)
    return cols, psis


def m_zeta(sh, om, ky, kz):
    return 1j * (om[:, None] * sh.dQ[None, :] - ky[:, None] * sh.dFy[None, :]
                 - kz[:, None] * sh.dFz[None, :])


def front_response(sh, om, ky, kz, want_cols=False):
    """D and the row functional R (N,8) such that S = R . b for a RHS b = A_x1 psi_inc,
    plus diagnostics.  om may be complex (then it is used as is, with the causal shift
    only for the root selection)."""
    om = np.asarray(om, complex)
    ky = np.asarray(ky, float); kz = np.asarray(kz, float)
    N = om.shape[0]
    kx, ev, slowc, nkeep = downstream_roots(sh, om, ky, kz)
    cplx = ev[:, None]
    cols, psis = downstream_columns(sh, om, ky, kz, kx)
    mz = m_zeta(sh, om, ky, kz)
    # dependent row: largest |coefficient| in omega*div + ky*indy + kz*indz = 0
    coef = np.stack([np.abs(om), np.abs(ky), np.abs(kz)], axis=-1)
    which = np.argmax(coef, axis=1)
    drop = np.array([I_DIV, I_INDY, I_INDZ])[which]
    all_rows = np.arange(8)
    elim = np.zeros((N, 6), dtype=int)
    for n_, d_ in enumerate((I_DIV, I_INDY, I_INDZ)):
        rows = [i for i in all_rows if i not in (I_EN, d_)]
        elim[which == n_] = rows
    Mdd = np.take_along_axis(cols, elim[:, :, None], axis=1)             # (N,6,6)
    md = np.take_along_axis(mz, elim, axis=1)                             # (N,6)
    ell = cols[:, I_EN, :]                                                # (N,6)
    MT = np.transpose(Mdd, (0, 2, 1))
    try:
        y = np.linalg.solve(MT, ell[..., None])[..., 0]                   # Mdd^T y = l
        sing = np.zeros(N, bool)
    except np.linalg.LinAlgError:
        # exactly degenerate rows (coincident slow roots at k.B_2 = 0, omega' = 0): solve
        # row by row and mark the singular ones (their D is set to NaN)
        y = np.full((N, 6), np.nan, dtype=complex)
        cn = np.linalg.norm(MT, axis=1)                                   # column norms
        det = np.abs(np.linalg.det(MT / np.where(cn > 0, cn, 1.0)[:, None, :]))
        sing = ~(det > 1e-13)
        ok = ~sing
        if np.any(ok):
            y[ok] = np.linalg.solve(MT[ok], ell[ok][..., None])[..., 0]
    D = mz[:, I_EN] - np.sum(y * md, axis=1)
    R = np.zeros((N, 8), dtype=complex)
    R[:, I_EN] = 1.0
    np.put_along_axis(R, elim, -y, axis=1)
    out = dict(D=D, R=R, kx=kx, cplx=cplx, ev=ev, slowc=slowc, nkeep=nkeep, drop=drop, sing=sing)
    if want_cols:
        out.update(cols=cols, mz=mz, psis=psis)
    return out


def zeta_hat(sh, om, ky, kz, psi_inc, resp=None):
    """Displacement per unit incident amplitude, zeta = S/D (|k| scale as given)."""
    if resp is None:
        resp = front_response(sh, om, ky, kz)
    b = np.einsum("ab,nb->na", sh.Ax1, psi_inc)
    S = np.sum(resp["R"] * b, axis=1)
    return S / resp["D"], S, resp


# ---------------------------------------------------------------------------------------
# critical point and emission zeros along the radiating branch
# ---------------------------------------------------------------------------------------
def fast_plasma_freq(sh, k):
    a = sh.W2[5:8] / np.sqrt(sh.rho2)
    K = k @ k
    ka2 = (k @ a) ** 2
    s = sh.c2sq + a @ a
    return np.sqrt(0.5 * (s * K + np.sqrt(max((s * K) ** 2 - 4 * sh.c2sq * ka2 * K, 0.0))))


def critical_speed(sh, phi):
    """Along-front critical phase speed s_c(phi) = omega_c/k_perp (k_perp = 1): the
    minimum over real k_x of the downstream forward fast frequency k.V_2 + omega_f(k).
    Also returns k_x at the critical point."""
    ky, kz = np.sin(phi), np.cos(phi)
    V2 = sh.W2[1:4]
    f = lambda kx: kx * V2[0] + kz * V2[2] + fast_plasma_freq(sh, np.array([kx, ky, kz]))
    res = minimize_scalar(f, bounds=(-60.0, 60.0), method="bounded",
                          options=dict(xatol=1e-14, maxiter=3000))
    kx = res.x
    # Newton on dF/dk_x = 0 with F the quartic at omega = f(kx)
    for _ in range(40):
        w = f(kx)
        c = ms_quartic_coeffs(sh, np.array([w], complex), np.array([ky]), np.array([kz]))[0]
        d1 = _pder(c); d2 = _pder(d1)
        g1 = _peval(d1, kx).real; g2 = _peval(d2, kx).real
        if g2 == 0:
            break
        dk = -g1 / g2
        kx += dk
        if abs(dk) < 1e-15 * (1 + abs(kx)):
            break
    return f(kx), kx


def Delta(sh, s, phi):
    """D at k_perp = 1, omega = s (s real or complex array), azimuth phi (scalar)."""
    s = np.atleast_1d(np.asarray(s, complex))
    ky = np.full(s.shape, np.sin(phi)); kz = np.full(s.shape, np.cos(phi))
    return front_response(sh, s, ky, kz)["D"]


def emission_zeros(sh, phi, sc=None, npts=240, xmax=30.0):
    """Real zeros of D on the radiating branch above the critical speed at azimuth phi.
    Returns (sc, list of dict(s_e, dDds, vg_perp, offset))."""
    if sc is None:
        sc, _ = critical_speed(sh, phi)
    x = np.logspace(-11, np.log10(xmax), npts)
    s = sc * (1 + x)
    D = Delta(sh, s, phi)
    d = D.imag                                        # D is i*d on the radiating branch
    zeros = []
    dmax = np.max(np.abs(d))
    for i in np.nonzero(np.sign(d[:-1]) != np.sign(d[1:]))[0]:
        if abs(d[i]) + abs(d[i + 1]) > 0.5 * dmax:    # a pole, not a zero
            continue
        fz = lambda xx: Delta(sh, sc * (1 + xx), phi)[0].imag
        xz = brentq(fz, x[i], x[i + 1], xtol=1e-16, rtol=1e-14)
        se = sc * (1 + xz)
        # derivative dD/ds by a symmetric difference well inside (s_c, 2 s_e - s_c)
        h = 1e-3 * (se - sc)
        Dp = Delta(sh, np.array([se + h, se - h]), phi)
        h2 = 0.5 * h
        Dp2 = Delta(sh, np.array([se + h2, se - h2]), phi)
        d1 = (Dp[0] - Dp[1]) / (2 * h)
        d2 = (Dp2[0] - Dp2[1]) / (2 * h2)
        dDds = (4 * d2 - d1) / 3.0
        # emitted fast wave: along-front group velocity
        ky, kz = np.sin(phi), np.cos(phi)
        kxr, _, _, _ = downstream_roots(sh, np.array([se], complex), np.array([ky]), np.array([kz]))
        vg = []
        for kk in kxr[0, 3:]:
            vx, vy, vz = ms_group_velocity(sh, se, kk.real, ky, kz)
            # the emitted wave is the retained fast root: largest |k_x - k_x,ent| ambiguity is
            # resolved by the plasma-frame phase speed
            wp = se - kk.real * sh.U2 - kz * sh.Vz2
            K = kk.real ** 2 + 1.0
            vg.append((abs(wp) / np.sqrt(K), vx, vy, vz))
        vg.sort(key=lambda t: -t[0])                 # fast root has the largest phase speed
        _, vx, vy, vz = vg[0]
        zeros.append(dict(s_e=se, offset=xz, dDds=dDds, vgx=vx, vg_perp=float(np.hypot(vy, vz)),
                          D_re_over_abs=float(abs(Delta(sh, se, phi)[0].real) / (abs(d1) * (se - sc) + 1e-300))))
    return sc, zeros


# =====================================================================================================================
# Part 2b. Damped front (production solver of the damped response, Paper I Appendix C: div B condition dropped)
# =====================================================================================================================
def _fast_downstream_columns(sh, om, ky, kz, kx):
    """As downstream_columns of Part 2 (flux columns A_x2 psi_j of the six retained waves), matmul product."""
    om = np.asarray(om, complex)
    N = om.shape[0]
    rho2 = sh.rho2
    B2 = sh.W2[5:8]
    V2 = sh.W2[1:4]
    psis = np.zeros((N, 6, 8), dtype=complex)
    psis[:, 0, 0] = 1.0
    kyc = ky.astype(complex); kzc = kz.astype(complex)
    for j, sgn in ((1, +1.0), (2, -1.0)):
        k = np.stack([kx[:, j], kyc, kzc], axis=-1)
        psis[:, j, :] = alf_eigvec(k, np.full(N, sgn), rho2, B2)
    for j in (3, 4, 5):
        k = np.stack([kx[:, j], kyc, kzc], axis=-1)
        wp = om - k @ V2
        psis[:, j, :] = ms_eigvec(k, wp, rho2, B2, sh.c2sq)
    nrm = np.sqrt(np.sum(np.abs(psis) ** 2, axis=2))
    psis = psis / nrm[..., None]
    cols = np.matmul(psis, sh.Ax2.T.astype(complex)).transpose(0, 2, 1)      # (N, 8, 6)
    return cols


PRESCRIPTIONS = ("complex", "downstream", "old")
PRESCRIPTION = "complex"                            # production damping (v4c): D_eta(omega) = D(omega + i nu)
ROWS7 = (I_MASS, I_MX, I_MY, I_MZ, I_INDY, I_INDZ, I_EN)   # divergence row dropped
TRIPLE = (I_DIV, I_INDY, I_INDZ)


def _bsolve(A, rhs):
    """Batched solve A x = rhs (N,n,n), (N,n); exactly singular rows (normalized det < 1e-13) -> NaN, flagged."""
    N = A.shape[0]
    try:
        return np.linalg.solve(A, rhs[..., None])[..., 0], np.zeros(N, bool)
    except np.linalg.LinAlgError:
        x = np.full(rhs.shape, np.nan, dtype=complex)
        cn = np.linalg.norm(A, axis=1)
        det = np.abs(np.linalg.det(A / np.where(cn > 0, cn, 1.0)[:, None, :]))
        sing = ~(det > 1e-13)
        ok = ~sing
        if np.any(ok):
            x[ok] = np.linalg.solve(A[ok], rhs[ok][..., None])[..., 0]
        return x, sing


def roots_at(sh, omt, ky, kz, causal=None):
    """Six retained downstream roots [entropy, alf+, alf-, ms x3] at the (complex) frequency omt.
    Rows with causal=True: downstream_roots of Part 2 (causal classification at omt + i 1e-8 scale, for real omt);
    other rows: the magnetosonic roots with Im k_x > 0 at omt, downstream_roots of Part 2 where
    that count is not three.  Returns kx (N,6) and bad (N,) = not three outgoing magnetosonic roots."""
    omt = np.asarray(omt, complex)
    ky = np.asarray(ky, float); kz = np.asarray(kz, float)
    N = omt.shape[0]
    causal = np.zeros(N, bool) if causal is None else np.broadcast_to(np.asarray(causal, bool), (N,))
    kx = np.zeros((N, 6), complex)
    bad = np.zeros(N, bool)
    idx = np.nonzero(~causal)[0]
    if idx.size:
        o, y, z = omt[idx], ky[idx], kz[idx]
        w0 = o - z * sh.Vz2
        ka0 = z * sh.az2
        r0 = quartic_roots(ms_quartic_coeffs(sh, o, y, z))
        keep = r0.imag > 0
        nk = keep.sum(axis=1)
        order = np.argsort(~keep, axis=1, kind="stable")
        rs = np.take_along_axis(r0, order, axis=1)[:, :3]
        kx[idx] = np.column_stack([w0 / sh.U2, (w0 - ka0) / (sh.U2 + sh.ax2), (w0 + ka0) / (sh.U2 - sh.ax2), rs])
        fb = nk != 3
        if np.any(fb):
            kx2, _, _, nkeep = downstream_roots(sh, o[fb], y[fb], z[fb])
            kx[idx[fb]] = kx2
            bad[idx[fb]] = np.abs(nkeep) != 3
    idx = np.nonzero(causal)[0]
    if idx.size:
        kx2, _, _, nkeep = downstream_roots(sh, omt[idx], ky[idx], kz[idx])
        kx[idx] = kx2
        bad[idx] = np.abs(nkeep) != 3
    return kx, bad


def elim_rows(om, ky, kz, close, rows):
    """(N,6) indices of the six rows eliminated when `close` is solved last.
    rows = "7": the rows of ROWS7 other than close (divergence row dropped; downstream prescription).
    rows = "coef": core's choice, the row of (div, indy, indz) with the largest of |om|, |k_y|, |k_z| is dropped
    (among the two that are not the closing row); for close = energy identical to core/_solve_D."""
    N = np.shape(om)[0]
    if rows == "7":
        return np.tile(np.array([r for r in ROWS7 if r != close]), (N, 1))
    coef = np.stack([np.abs(om), np.abs(ky), np.abs(kz)], axis=-1).astype(float)
    if close in TRIPLE:
        coef[:, TRIPLE.index(close)] = -1.0
    which = np.argmax(coef, axis=1)
    elim = np.zeros((N, 6), dtype=int)
    for n_, d_ in enumerate(TRIPLE):
        if d_ != close:
            elim[which == n_] = [i for i in range(8) if i not in (close, d_)]
    return elim


def row_functional(cols, elim, close):
    """R (N,8) with R[close] = 1, zero on the two rows not in (close, elim), and R . c_j = 0 on the rows
    (close, elim) for the six columns cols (N,8,6); sing flags exactly singular eliminations."""
    N = cols.shape[0]
    Mdd = np.take_along_axis(cols, elim[:, :, None], axis=1)
    ell = cols[:, close, :]
    y, sing = _bsolve(np.transpose(Mdd, (0, 2, 1)), ell)
    R = np.zeros((N, 8), dtype=complex)
    R[:, close] = 1.0
    np.put_along_axis(R, elim, -y, axis=1)
    return R, sing


def damped_response(sh, om, ky, kz, nu, b=None, prescription=None, close=I_EN, want=False, strict7=False):
    """D and S of the damped front for incident waves at shock-frame frequency om (N,) (real; complex only for
    analytic continuation), along-front wavevector (ky, kz), damping rate nu (N,) >= 0 (nu = eta k_perp v_A1
    in the units of om), incident flux columns b = A_x1 psi_inc (N,8) or None.
    prescription: "complex" (default, PRESCRIPTION), "downstream" or "old" (see module docstring); close: the row solved
    last.  Rows with nu = 0 (undamped, all eight rows consistent) drop core's best-conditioned dependent row
    unless strict7 (then the divergence row, as at nu > 0; used only to test the algebra at eta = 0).
    Returns dict(D, S (None without b), bad); with want=True also R, the root arrays and m_zeta."""
    p = PRESCRIPTION if prescription is None else prescription
    if p not in PRESCRIPTIONS:
        raise ValueError(p)
    om = np.asarray(om, complex)
    ky = np.asarray(ky, float); kz = np.asarray(kz, float)
    N = om.shape[0]
    nu = np.broadcast_to(np.asarray(nu, float), (N,))
    omt = om + 1j * nu
    causal = nu == 0.0
    kxt, badt = roots_at(sh, omt, ky, kz, causal)
    colst = _fast_downstream_columns(sh, omt, ky, kz, kxt)
    out = {}
    if p in ("downstream", "complex"):
        elim = elim_rows(omt, ky, kz, close, "7")
        if np.any(causal) and not strict7:
            # nu = 0: the eight rows are consistent (all columns obey omega div + k_y indy + k_z indz = 0), so the
            # dependent row is core's best-conditioned choice; dropping the divergence row there has condition
            # number ~ k_perp/|omega|, which is unbounded as omega -> 0 (at nu > 0 it is bounded by ~ 1/eta)
            elim[causal] = elim_rows(om[causal], ky[causal], kz[causal], close, "coef")
        R, sing = row_functional(colst, elim, close)
        # complex: the front moves at omega_t as well, so D_eta(omega) is the dispersion function at omega + i nu
        mz = m_zeta(sh, omt if p == "complex" else om, ky, kz)
        D = np.sum(R * mz, axis=1)
        S = None if b is None else np.sum(R * b, axis=1)
        bad = badt | sing
    else:
        R, sing = row_functional(colst, elim_rows(omt, ky, kz, close, "coef"), close)
        mz = m_zeta(sh, omt, ky, kz)
        D = np.sum(R * mz, axis=1)
        bad = badt | sing
        S = None
        if b is not None:
            kx0, bad0 = roots_at(sh, om, ky, kz, np.ones(N, bool))
            R0, s0 = row_functional(_fast_downstream_columns(sh, om, ky, kz, kx0), elim_rows(om, ky, kz, close, "coef"),
                                    close)
            S = np.sum(R0 * b, axis=1)
            bad = bad | bad0 | s0
            out["R0"] = R0
    out.update(D=D, S=S, bad=bad)
    if want:
        out.update(R=R, kx=kxt, cols=colst, mz=mz)
    return out


def zeta_direct7(sh, om, ky, kz, nu, b):
    """Downstream prescription by a direct 7 x 7 solve of sum_j a_j c_j(omega_t) + zeta m_zeta(omega) = b on
    ROWS7 (no elimination order); returns zeta (per the |k| scale of the inputs) and bad."""
    om = np.asarray(om, complex)
    ky = np.asarray(ky, float); kz = np.asarray(kz, float)
    N = om.shape[0]
    nu = np.broadcast_to(np.asarray(nu, float), (N,))
    omt = om + 1j * nu
    kxt, badt = roots_at(sh, omt, ky, kz, nu == 0.0)
    cols = _fast_downstream_columns(sh, omt, ky, kz, kxt)
    mz = m_zeta(sh, om, ky, kz)
    r7 = np.array(ROWS7)
    A = np.concatenate([cols[:, r7, :], mz[:, r7, None]], axis=2)
    x, sing = _bsolve(A, b[:, r7])
    return x[:, 6], badt | sing


def damped_DS(sh, om, ky, kz, nu, b, prescription=None, chunk=6000):
    """damped_response in chunks; returns D, S, bad."""
    N = np.shape(om)[0]
    D = np.zeros(N, complex); S = np.zeros(N, complex); bad = np.zeros(N, bool)
    nu = np.broadcast_to(np.asarray(nu, float), (N,))
    for c0 in range(0, N, chunk):
        sl = slice(c0, min(c0 + chunk, N))
        r = damped_response(sh, om[sl], ky[sl], kz[sl], nu[sl], b[sl], prescription)
        D[sl], S[sl], bad[sl] = r["D"], r["S"], r["bad"]
    return D, S, bad


# =====================================================================================================================
# Part 3. Incident fast, Alfven, slow and entropy waves; slope per unit amplitude
# =====================================================================================================================
FAMILIES = ("F", "A", "S", "E")
NAMES = {"F": "fast", "A": "Alfven", "S": "slow", "E": "entropy"}


def default_sense(sh, khat, fam):
    """Sense with wp >= 0 (phase velocity along khat in the upstream plasma frame)."""
    khat = np.asarray(khat, float)
    if fam in ("F", "E"):
        return np.ones(khat.shape[0])
    cosT = khat @ sh.W1[5:8]
    return np.where(cosT >= 0.0, 1.0, -1.0)


NORMS = ("paper", "v3", "dB", "drho", "energy")


def amplitude(psi, fam, norm="paper", c1sq=None):
    """The amplitude that defines 'unit amplitude' (peak amplitudes, rho_1 = v_A1 = |B_1| = 1):
      norm="paper"   |dV|/v_A1 for F, A, S and |d rho|/rho_1 for E (the measure of Paper I, final version)
      norm="v3"      |dB|/B_1 for A, F and |d rho|/rho_1 for S, E (the measure of the first production maps)
      norm="dB"      |dB|/B_1 for F, A, S and |d rho|/rho_1 for E
      norm="drho"    |d rho|/rho_1 for every family (zero, so undefined, for Alfven waves)
      norm="energy"  unit plasma-frame wave energy density rho_1 v_A1^2 (F, A, S; needs c1sq = c_s1^2)
    Entropy waves are always measured by |d rho|/rho_1.  |dV| vanishes for no fast, Alfven or slow wave, so the
    response per unit |dV|/v_A1 is finite in every direction.  The other measures vanish along +-B_1 for some families,
    where the response per unit amplitude diverges: |dB| for the acoustic wave along B_1 (fast if c_s1 > v_A1, slow if
    c_s1 < v_A1), |d rho| for the transverse ones (Alfven; fast if v_A1 > c_s1; slow if c_s1 > v_A1).
    For A waves |dV|/v_A1 = |dB|/B_1."""
    if norm not in NORMS:
        raise ValueError("norm must be one of %s" % (NORMS,))
    if fam == "E":
        return np.abs(psi[:, 0])
    if norm == "energy":
        if c1sq is None:
            raise ValueError('norm="energy" needs c1sq, the upstream c_s^2 (Shock.c1sq)')
        return np.sqrt(energy_density(psi, 1.0, c1sq))
    if norm == "paper":
        return np.sqrt(np.sum(np.abs(psi[:, 1:4]) ** 2, axis=1))
    if norm == "drho":
        return np.abs(psi[:, 0])
    if norm == "dB" or fam in ("A", "F"):
        return np.sqrt(np.sum(np.abs(psi[:, 5:8]) ** 2, axis=1))
    return np.abs(psi[:, 0])


def incident(sh, khat, fam, sgn=None, norm="paper"):
    """Incident wave for unit wavevectors khat (N,3).
    Returns omega (N,) shock-frame frequency per unit |k|, psi (N,8) per unit amplitude
    (see amplitude(); norm="paper" is the measure of Paper I), wp (N,) plasma-frame frequency per unit |k|, sgn (N,) the sense used,
    and the unit-energy amplitude X (N,): the normalizing amplitude of the unit-energy
    eigenmode (so |g per unit energy|^2 = X^2 |g per unit amplitude|^2)."""
    khat = np.asarray(khat, float)
    N = khat.shape[0]
    if sgn is None:
        sgn = default_sense(sh, khat, fam)
    sgn = np.broadcast_to(np.asarray(sgn, float), (N,)).copy()
    if fam == "E":
        om = khat[:, 0] * sh.U1
        psi = np.zeros((N, 8), complex)
        psi[:, 0] = 1.0
        wp = np.zeros(N)
        # unit-energy amplitude: the entropy mode carries no plasma-frame wave energy in the
        # energy_density() sense (no dv, dp, dB); X is undefined, set to NaN
        return om, psi, wp, sgn, np.full(N, np.nan)
    om = np.empty(N); wp = np.empty(N); psi = np.empty((N, 8), complex)
    for s in (+1.0, -1.0):
        m = sgn == s
        if not np.any(m):
            continue
        o_, p_, w_ = incident_wave(sh, khat[m], fam, s)      # unit plasma-frame energy
        om[m] = o_; wp[m] = w_; psi[m] = p_
    X = amplitude(psi, fam, norm, sh.c1sq)
    with np.errstate(divide="ignore", invalid="ignore"):
        psi = psi / X[:, None]
    psi[~(X > 0)] = np.nan
    return om, psi, wp, sgn, X


def khat_of(theta_k, phi):
    """Unit wavevector from theta_k (angle from +x, the flow direction) and the azimuth phi about
    x measured from +z (B_1perp) toward +y (radians)."""
    st = np.sin(theta_k)
    return np.stack([np.cos(theta_k), st * np.sin(phi), st * np.cos(phi)], axis=-1)


def slope(sh, khat, fam, sgn=None, chunk=20000, norm="paper"):
    """|k zeta| per unit amplitude (scale free, |k| = 1) for incident directions khat (N,3), plus
    diagnostics: omega, ev (transmitted fast root complex), slowc (a retained slow root complex),
    bad (singular elimination, wrong outgoing count or non-finite), and the unit-energy X.
    zeta = S(omega)/D(omega), both at real omega (no damping)."""
    khat = np.asarray(khat, float)
    N = khat.shape[0]
    out = dict(g=np.full(N, np.nan), omega=np.empty(N), ev=np.zeros(N, bool),
               slowc=np.zeros(N, bool), bad=np.zeros(N, bool), X=np.empty(N), wp=np.empty(N))
    for c0 in range(0, N, chunk):
        sl = slice(c0, min(c0 + chunk, N))
        kh = khat[sl]
        sg_in = sgn if (sgn is None or np.ndim(sgn) == 0) else np.asarray(sgn)[sl]
        om, psi, wp, sg, X = incident(sh, kh, fam, sg_in, norm)
        with np.errstate(all="ignore"):
            rr = front_response(sh, om.astype(complex), kh[:, 1], kh[:, 2])
            b = np.einsum("ab,nb->na", sh.Ax1, psi)
            S = np.sum(rr["R"] * b, axis=1)
            z = S / rr["D"]
        g = np.abs(z)
        bad = rr["sing"] | (np.abs(rr["nkeep"]) != 3) | ~np.isfinite(g)
        out["g"][sl] = np.where(bad, np.nan, g)
        out["omega"][sl] = om
        out["ev"][sl] = rr["ev"]
        out["slowc"][sl] = rr["slowc"]
        out["bad"][sl] = bad
        out["X"][sl] = X
        out["wp"][sl] = wp
    return out


def check_incident(sh, n=64, seed=3):
    """Residual of the upstream bulk equations (-omega A0 + k_j A_j) psi = 0 for every family
    (relative to |A psi| scale), and the dependent-row identity of the right-hand side
    omega b_div + k_y b_indy + k_z b_indz = 0, b = A_x1 psi."""
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(n, 3))
    kh = v / np.linalg.norm(v, axis=1)[:, None]
    kh[:, 0] = np.abs(kh[:, 0])                          # k_x > 0 (entropy needs omega > 0)
    res = {}
    for fam in FAMILIES:
        om, psi, wp, sg, X = incident(sh, kh, fam)
        Ab = (-om[:, None, None] * sh.A01[None] + kh[:, 0, None, None] * sh.Ax1[None]
              + kh[:, 1, None, None] * sh.Ay1[None] + kh[:, 2, None, None] * sh.Az1[None])
        r = np.einsum("nab,nb->na", Ab, psi)
        scale = np.max(np.abs(sh.Ax1)) * np.max(np.abs(psi), axis=1)
        b = np.einsum("ab,nb->na", sh.Ax1, psi)
        dep = om * b[:, I_DIV] + kh[:, 1] * b[:, I_INDY] + kh[:, 2] * b[:, I_INDZ]
        res[fam] = dict(bulk_rel=float(np.max(np.max(np.abs(r), axis=1) / scale)),
                        dependent_row=float(np.max(np.abs(dep) / (np.abs(b).max(axis=1) + 1e-300))),
                        min_wp=float(wp.min()),
                        unit_amplitude=float(np.max(np.abs(amplitude(psi, fam) - 1.0))))
    return res


# =====================================================================================================================
# Part 4. Free modes of the front (second formulation, Gaussian units): D, D_c, real zeros, growing modes
# =====================================================================================================================
FOURPI = 4.0 * np.pi
ROWS = ("mass", "mom_x", "mom_y", "mom_z", "energy", "ind_y", "ind_z", "div")
ELIM_ROWS = [0, 1, 2, 3, 5, 6]     # rows used to eliminate the six amplitudes
CLOSE_ROW = 4                      # energy row closes
DROP_ROW = 7                       # div B row (dependent for omega != 0)


# ----------------------------------------------------------------------------------------
# conservation laws (hand-written, polynomial in the primitive state -> complex-step safe)
# ----------------------------------------------------------------------------------------
def dens_flux(psi, g=GAM):
    """Q[8], J[3,8] for rows (mass, mom_x, mom_y, mom_z, energy, ind_y, ind_z, div).
    psi = (rho, Vx, Vy, Vz, p, Bx, By, Bz)."""
    rho, Vx, Vy, Vz, p, Bx, By, Bz = psi
    V = [Vx, Vy, Vz]
    B = [Bx, By, Bz]
    V2 = Vx * Vx + Vy * Vy + Vz * Vz
    B2 = Bx * Bx + By * By + Bz * Bz
    VB = Vx * Bx + Vy * By + Vz * Bz
    dt = np.result_type(np.asarray(psi).dtype, float)
    Q = np.zeros(8, dtype=dt)
    J = np.zeros((3, 8), dtype=dt)
    Q[0] = rho
    Q[1], Q[2], Q[3] = rho * Vx, rho * Vy, rho * Vz
    Q[4] = 0.5 * rho * V2 + p / (g - 1) + B2 / (2 * FOURPI)
    Q[5], Q[6], Q[7] = By, Bz, 0.0
    lam = 0.5 * rho * V2 + g * p / (g - 1)
    for j in range(3):
        J[j, 0] = rho * V[j]
        for i in range(3):
            J[j, 1 + i] = rho * V[j] * V[i] + (p + B2 / (2 * FOURPI)) * (1.0 if i == j else 0.0) \
                - B[j] * B[i] / FOURPI
        J[j, 4] = lam * V[j] + (B2 * V[j] - VB * B[j]) / FOURPI
        J[j, 5] = V[j] * By - Vy * B[j]
        J[j, 6] = V[j] * Bz - Vz * B[j]
        J[j, 7] = B[j]
    return Q, J


# ----------------------------------------------------------------------------------------
# base state
# ----------------------------------------------------------------------------------------
def fast_speed_n(cs2, vA2, vAn2):
    s = cs2 + vA2
    return np.sqrt(0.5 * (s + np.sqrt(max(s * s - 4 * cs2 * vAn2, 0.0))))


def base_state(theta_deg, beta, Mf, g=GAM):
    th = np.deg2rad(theta_deg)
    rho1 = 1.0
    B1 = np.sqrt(FOURPI)                       # v_A1 = 1
    Bx, Bz1 = B1 * np.cos(th), B1 * np.sin(th)
    p1 = beta * B1 ** 2 / (2 * FOURPI)        # = beta/2
    cs1sq = g * p1 / rho1
    vAx1sq = Bx ** 2 / (FOURPI * rho1)
    vfn1 = fast_speed_n(cs1sq, 1.0, vAx1sq)
    U1 = Mf * vfn1
    m = rho1 * U1
    psi1 = np.array([rho1, U1, 0.0, 0.0, p1, Bx, 0.0, Bz1])
    Q1, J1 = dens_flux(psi1, g)

    def down(r):
        U2 = U1 / r
        a = Bx ** 2 / (FOURPI * m)               # = v_Ax1^2 / U1
        Bz2 = Bz1 * (U1 - a) / (U2 - a)
        Vz2 = Bx * (Bz2 - Bz1) / (FOURPI * m)
        p2 = p1 + m * (U1 - U2) + (Bz1 ** 2 - Bz2 ** 2) / (2 * FOURPI)
        return np.array([r * rho1, U2, 0.0, Vz2, p2, Bx, 0.0, Bz2])

    def res(r):
        return dens_flux(down(r), g)[1][0, 4] - J1[0, 4]

    rmax = (g + 1) / (g - 1)
    MAn2 = U1 ** 2 / vAx1sq if vAx1sq > 0 else np.inf
    rmax = min(rmax, MAn2) * (1 - 1e-12)
    rr = np.linspace(1 + 1e-9, rmax, 6001)

    def res_vec(r):
        U2 = U1 / r
        a = Bx ** 2 / (FOURPI * m)
        Bz2 = Bz1 * (U1 - a) / (U2 - a)
        Vz2 = Bx * (Bz2 - Bz1) / (FOURPI * m)
        p2 = p1 + m * (U1 - U2) + (Bz1 ** 2 - Bz2 ** 2) / (2 * FOURPI)
        rho2 = r * rho1
        V2 = U2 ** 2 + Vz2 ** 2
        B2 = Bx ** 2 + Bz2 ** 2
        VB = U2 * Bx + Vz2 * Bz2
        JE = (0.5 * rho2 * V2 + g * p2 / (g - 1)) * U2 + (B2 * U2 - VB * Bx) / FOURPI
        return JE - J1[0, 4]

    vv = res_vec(rr)
    cands = []
    for i in np.where(np.sign(vv[:-1]) * np.sign(vv[1:]) < 0)[0]:
        cands.append(brentq(res, rr[i], rr[i + 1], xtol=1e-15, rtol=1e-15, maxiter=300))
    fast = []
    for r in cands:
        psi2 = down(r)
        rho2, U2, p2, Bz2 = psi2[0], psi2[1], psi2[4], psi2[7]
        cs2 = g * p2 / rho2
        vA2 = (Bx ** 2 + Bz2 ** 2) / (FOURPI * rho2)
        vAn2 = Bx ** 2 / (FOURPI * rho2)
        if p2 > 0 and U2 ** 2 > vAn2 and U2 ** 2 < fast_speed_n(cs2, vA2, vAn2) ** 2:
            fast.append(r)
    if len(fast) != 1:
        raise RuntimeError(f"fast root not unique: {cands} -> {fast}")
    r = fast[0]
    psi2 = down(r)
    Q2, J2 = dens_flux(psi2, g)
    rho2, U2, Vz2, p2, Bz2 = psi2[0], psi2[1], psi2[3], psi2[4], psi2[7]
    cs2sq = g * p2 / rho2
    vA2sq = (Bx ** 2 + Bz2 ** 2) / (FOURPI * rho2)
    vAn2sq = Bx ** 2 / (FOURPI * rho2)
    out = dict(theta=theta_deg, beta=beta, Mf=Mf, g=g, r=r, psi1=psi1, psi2=psi2,
               U1=U1, U2=U2, Vz2=Vz2, p1=p1, p2=p2, rho2=rho2, Bx=Bx, Bz1=Bz1, Bz2=Bz2,
               vfn1=vfn1, cs1=np.sqrt(cs1sq),
               MA=U1 / 1.0, Ms=U1 / np.sqrt(cs1sq) if cs1sq > 0 else np.inf,
               Bz2_over_Bz1=Bz2 / Bz1 if Bz1 != 0 else np.nan,
               theta2=np.degrees(np.arctan2(Bz2, Bx)),
               cs2=np.sqrt(cs2sq), vA2=np.sqrt(vA2sq), vAn2=np.sqrt(vAn2sq),
               vfn2=fast_speed_n(cs2sq, vA2sq, vAn2sq),
               vsln2=np.sqrt(max(0.5 * (cs2sq + vA2sq - np.sqrt(max((cs2sq + vA2sq) ** 2
                                                                     - 4 * cs2sq * vAn2sq, 0))), 0)),
               beta2=FOURPI * 2 * p2 / (Bx ** 2 + Bz2 ** 2),
               RH_resid=float(np.max(np.abs(J2[0] - J1[0]) / (np.abs(J1[0]) + 1.0))))
    out['U2_over_vAn2'] = U2 / out['vAn2']
    out['U2_over_vfn2'] = U2 / out['vfn2']
    return out


# ----------------------------------------------------------------------------------------
# the front
# ----------------------------------------------------------------------------------------
class Front:
    def __init__(self, theta_deg, beta, Mf, g=GAM):
        bs = base_state(theta_deg, beta, Mf, g)
        self.bs = bs
        self.__dict__.update(bs)
        self.g = g
        psi1, psi2 = bs['psi1'], bs['psi2']
        # normal-flux Jacobian at state 2 (complex step)
        h = 1e-30
        J = np.zeros((8, 8))
        for i in range(8):
            e = np.zeros(8, dtype=complex)
            e[i] = 1j * h
            J[:, i] = np.imag(dens_flux(psi2.astype(complex) + e, g)[1][0]) / h
        self.J2 = J
        h1 = np.zeros((8, 8))
        for i in range(8):
            e = np.zeros(8, dtype=complex)
            e[i] = 1j * h
            h1[:, i] = np.imag(dens_flux(psi1.astype(complex) + e, g)[1][0]) / h
        self.J1 = h1
        Q1, F1 = dens_flux(psi1, g)
        Q2, F2 = dens_flux(psi2, g)
        self.dQ = Q2 - Q1
        self.dJy = F2[1] - F1[1]
        self.dJz = F2[2] - F1[2]
        self.rho = bs['rho2']
        self.p = bs['p2']
        self.B = np.array([bs['Bx'], 0.0, bs['Bz2']])
        self.V = np.array([bs['U2'], 0.0, bs['Vz2']])
        self.vA = self.B / np.sqrt(FOURPI * self.rho)
        self.cs2sq = g * self.p / self.rho
        self.asq = self.cs2sq + self.vA @ self.vA
        self.scaleU = bs['U1']

    # --- displacement column ---
    def mcol(self, w, ky, kz):
        w = np.asarray(w, dtype=complex)
        return 1j * (w[..., None] * self.dQ - ky * self.dJy - kz * self.dJz)

    # --- linear MHD operator, 9 rows x 8, batched over (w, kx) ---
    def Lmat(self, w, kx, ky, kz):
        w = np.atleast_1d(np.asarray(w, dtype=complex))
        kx = np.atleast_1d(np.asarray(kx, dtype=complex))
        N = max(w.size, kx.size)
        w = np.broadcast_to(w, (N,))
        kx = np.broadcast_to(kx, (N,))
        rho, p, g = self.rho, self.p, self.g
        Bv = self.B
        U2, Vz2 = self.V[0], self.V[2]
        wp = w - kx * U2 - kz * Vz2
        kB = kx * Bv[0] + kz * Bv[2]
        k = [kx, np.full(N, ky, dtype=complex), np.full(N, kz, dtype=complex)]
        L = np.zeros((N, 9, 8), dtype=complex)
        L[:, 0, 0] = -wp
        for j in range(3):
            L[:, 0, 1 + j] = rho * k[j]
        for i in range(3):
            L[:, 1 + i, 1 + i] = -wp * rho
            L[:, 1 + i, 4] = k[i]
            for j in range(3):
                L[:, 1 + i, 5 + j] += k[i] * Bv[j] / FOURPI
            L[:, 1 + i, 5 + i] += -kB / FOURPI
        L[:, 4, 4] = -wp
        for j in range(3):
            L[:, 4, 1 + j] = g * p * k[j]
        for i in range(3):
            L[:, 5 + i, 5 + i] = -wp
            L[:, 5 + i, 1 + i] += -kB
            for j in range(3):
                L[:, 5 + i, 1 + j] += Bv[i] * k[j]
        for j in range(3):
            L[:, 8, 5 + j] = k[j]
        return L

    # --- pencil (A0 + kx A1) v = 0 with rows mass, mom(3), p, ind_y, ind_z, div ---
    def pencil(self, w, ky, kz):
        L0 = self.Lmat(w, 0.0, ky, kz)[0]
        L1 = self.Lmat(w, 1.0, ky, kz)[0] - L0
        sel = [0, 1, 2, 3, 4, 6, 7, 8]
        return L0[sel], L1[sel]

    # --- quartic coefficients (fast/slow) in kx, batched over w ---
    def quartic(self, w, ky, kz):
        w = np.asarray(w, dtype=complex)
        U = self.V[0]
        P = ky * ky + kz * kz
        wb = w - kz * self.V[2]
        a = self.asq
        c = self.cs2sq
        b1 = self.vA[0]
        b0 = kz * self.vA[2]
        c4 = (U ** 4 - a * U ** 2 + c * b1 ** 2) * np.ones_like(wb)
        c3 = -4 * U ** 3 * wb + 2 * a * U * wb + 2 * c * b0 * b1
        c2 = 6 * U ** 2 * wb ** 2 - a * (P * U ** 2 + wb ** 2) + c * (b1 ** 2 * P + b0 ** 2)
        c1 = -4 * U * wb ** 3 + 2 * a * P * U * wb + 2 * c * b0 * b1 * P
        c0 = wb ** 4 - a * P * wb ** 2 + c * b0 ** 2 * P
        return np.stack([c0, c1, c2, c3, c4], axis=-1)      # low -> high

    def F_and_derivs(self, w, kx, ky, kz):
        """F(w,kx), dF/dkx, dF/dw for the magnetosonic dispersion relation."""
        U = self.V[0]
        wp = w - kx * U - kz * self.V[2]
        ksq = kx * kx + ky * ky + kz * kz
        kb = kx * self.vA[0] + kz * self.vA[2]
        a, c = self.asq, self.cs2sq
        F = wp ** 4 - a * ksq * wp ** 2 + c * kb ** 2 * ksq
        dFdwp = 4 * wp ** 3 - 2 * a * ksq * wp
        dFdkx_wp = -2 * a * kx * wp ** 2 + c * (2 * kb * self.vA[0] * ksq + kb ** 2 * 2 * kx)
        dFdkx = dFdwp * (-U) + dFdkx_wp
        dFdw = dFdwp
        return F, dFdkx, dFdw

    def ms_roots(self, w, ky, kz, polish=2):
        w = np.atleast_1d(np.asarray(w, dtype=complex))
        co = self.quartic(w, ky, kz)
        N = w.size
        C = np.zeros((N, 4, 4), dtype=complex)
        C[:, 0, :] = -co[:, 3::-1] / co[:, 4:5]
        C[:, 1, 0] = C[:, 2, 1] = C[:, 3, 2] = 1.0
        r = np.linalg.eigvals(C)
        for _ in range(polish):
            F, Fk, _ = self.F_and_derivs(w[:, None], r, ky, kz)
            step = np.where(np.abs(Fk) > 0, F / np.where(np.abs(Fk) > 0, Fk, 1.0), 0.0)
            rn = r - step
            Fn = self.F_and_derivs(w[:, None], rn, ky, kz)[0]
            r = np.where(np.abs(Fn) < np.abs(F), rn, r)
        return r

    def alfven_roots(self, w, ky, kz):
        w = np.asarray(w, dtype=complex)
        wb = w - kz * self.V[2]
        U = self.V[0]
        return [(wb - s * kz * self.vA[2]) / (U + s * self.vA[0]) for s in (+1, -1)]

    def entropy_root(self, w, ky, kz):
        w = np.asarray(w, dtype=complex)
        return (w - kz * self.V[2]) / self.V[0]

    def retained_ms(self, w, ky, kz, real_tol=1e-7):
        """Three retained magnetosonic roots per w (N,3) and a flag array ok (N,).
        Real w: complex roots kept if Im > 0; real roots kept if v_gx > 0.
        Complex w (Im w > 0): kept if Im kx > 0."""
        w = np.atleast_1d(np.asarray(w, dtype=complex))
        r = self.ms_roots(w, ky, kz)
        N = w.size
        out = np.full((N, 3), np.nan + 0j)
        ok = np.zeros(N, bool)
        isreal_w = np.abs(w.imag) == 0
        scale = np.maximum(np.abs(r), 1.0)
        for n in range(N):
            rn = r[n]
            if isreal_w[n]:
                re = np.abs(rn.imag) < real_tol * scale[n]
                keep = []
                for j in range(4):
                    if re[j]:
                        kk = rn[j].real
                        # polish on the real axis
                        for _ in range(3):
                            F, Fk, _ = self.F_and_derivs(w[n].real, kk, ky, kz)
                            if Fk != 0:
                                kn = kk - F / Fk
                                if abs(self.F_and_derivs(w[n].real, kn, ky, kz)[0]) < abs(F):
                                    kk = kn
                        F, Fk, Fw = self.F_and_derivs(w[n].real, kk, ky, kz)
                        vg = -Fk / Fw
                        if vg > 0:
                            keep.append(complex(kk))
                    else:
                        if rn[j].imag > 0:
                            keep.append(rn[j])
                if len(keep) == 3:
                    out[n] = keep
                    ok[n] = True
            else:
                keep = rn[rn.imag > 0]
                if keep.size == 3:
                    out[n] = keep
                    ok[n] = True
        return out, ok

    def nullvec(self, w, kx, ky, kz):
        L = self.Lmat(w, kx, ky, kz)
        # row scaling for conditioning
        L = L / np.maximum(np.linalg.norm(L, axis=2, keepdims=True), 1e-300)
        u, s, vh = np.linalg.svd(L)
        return vh[:, -1, :].conj(), s

    def columns(self, w, ky, kz, kms=None, ok=None):
        """8x6 flux columns J2 @ v for the six retained waves, batched (N,8,6)."""
        w = np.atleast_1d(np.asarray(w, dtype=complex))
        N = w.size
        if kms is None:
            kms, ok = self.retained_ms(w, ky, kz)
        ke = self.entropy_root(w, ky, kz)
        kA = self.alfven_roots(w, ky, kz)
        V = np.zeros((N, 8, 6), dtype=complex)
        V[:, 0, 0] = 1.0                                   # entropy: drho only
        B = self.B
        sq = np.sqrt(FOURPI * self.rho)
        for idx, s in enumerate((+1, -1)):
            kx = kA[idx]
            kvec = np.stack([kx, np.full(N, ky, complex), np.full(N, kz, complex)], axis=-1)
            dV = np.cross(kvec, B.astype(complex))
            nrm = np.linalg.norm(dV, axis=1)
            bad = nrm < 1e-10 * np.maximum(np.linalg.norm(kvec, axis=1), 1.0) * np.linalg.norm(B)
            dB = -s * sq * dV
            v = np.concatenate([np.zeros((N, 1)), dV, np.zeros((N, 1)), dB], axis=1)
            if np.any(bad):
                vv, _ = self.nullvec(w[bad], kx[bad], ky, kz)
                v[bad] = vv
            V[:, :, 1 + idx] = v / np.linalg.norm(v, axis=1, keepdims=True)
        wr = np.repeat(w, 3)
        kr = kms.reshape(-1)
        good = np.isfinite(kr)
        vv = np.full((N * 3, 8), np.nan + 0j)
        if np.any(good):
            vv[good], _ = self.nullvec(wr[good], kr[good], ky, kz)
        V[:, :, 3:] = vv.reshape(N, 3, 8).transpose(0, 2, 1)
        C = np.einsum('ij,njk->nik', self.J2, V)
        return C, ok, kms

    def D(self, w, ky, kz, kms=None, ok=None, return_M=False):
        """Energy-closed dispersion function of the front, batched over w."""
        w = np.atleast_1d(np.asarray(w, dtype=complex))
        C, ok, kms = self.columns(w, ky, kz, kms, ok)
        m = self.mcol(w, ky, kz)                        # (N,8)
        Mdd = C[:, ELIM_ROWS, :]
        md = m[:, ELIM_ROWS]
        lE = C[:, CLOSE_ROW, :]
        mE = m[:, CLOSE_ROW]
        Dv = np.full(w.size, np.nan + 0j)
        good = ok & np.all(np.isfinite(C.reshape(w.size, -1)), axis=1)
        if np.any(good):
            x = np.linalg.solve(Mdd[good], md[good][..., None])[..., 0]
            Dv[good] = mE[good] - np.einsum('nk,nk->n', lE[good], x)
        if return_M:
            M = np.concatenate([C, m[..., None]], axis=2)   # (N,8,7)
            return Dv, M, ok, kms
        return Dv

    def Dn(self, w, ky, kz, **kw):
        """D / (i omega rho_1 U_1^2)"""
        w = np.atleast_1d(np.asarray(w, dtype=complex))
        return self.D(w, ky, kz, **kw) / (1j * w * self.U1 ** 2)

    def sigma7(self, w, ky, kz):
        """smallest singular value of the column-normalised 7x7 boundary matrix (div row
        dropped), and of the 7x6 amplitude block."""
        Dv, M, ok, kms = self.D(w, ky, kz, return_M=True)
        rows = [0, 1, 2, 3, 4, 5, 6]
        M7 = M[:, rows, :]
        M7 = M7 / np.linalg.norm(M7, axis=1, keepdims=True)
        s7 = np.linalg.svd(M7, compute_uv=False)[:, -1]
        s6 = np.linalg.svd(M7[:, :, :6], compute_uv=False)[:, -1]
        return s7, s6

    # ------------------------------------------------------------------------------------
    # critical frequency: every merger of real magnetosonic roots (extrema of the real branches)
    # ------------------------------------------------------------------------------------
    def branch_omega(self, kx, ky, kz, which):
        """real branches omega(kx) at real kx: which in ('f+','f-','s+','s-')."""
        kx = np.asarray(kx, float)
        ksq = kx * kx + ky * ky + kz * kz
        kb = kx * self.vA[0] + kz * self.vA[2]
        a, c = self.asq, self.cs2sq
        disc = np.sqrt(np.maximum(a * a * ksq * ksq - 4 * c * ksq * kb * kb, 0.0))
        Wf = np.sqrt(0.5 * (a * ksq + disc))
        Ws = np.sqrt(np.maximum(0.5 * (a * ksq - disc), 0.0))
        base = kz * self.V[2] + self.V[0] * kx
        return {'f+': base + Wf, 'f-': base - Wf, 's+': base + Ws, 's-': base - Ws}[which]

    def mergers(self, ky, kz, nt=24001):
        """all local extrema of the four real branches omega(kx): list of (omega, kx, branch, kind)."""
        t = np.linspace(-np.pi / 2, np.pi / 2, nt + 2)[1:-1]
        K0 = 2.0
        kx = K0 * np.tan(t)
        out = []
        for br in ('f+', 'f-', 's+', 's-'):
            om = self.branch_omega(kx, ky, kz, br)
            d = np.diff(om)
            sgn = np.sign(d)
            idx = np.where(sgn[:-1] * sgn[1:] < 0)[0]
            for i in idx:
                kind = 'min' if sgn[i] < 0 else 'max'
                lo, hi = t[i], t[i + 2]
                f = (lambda tt, br=br, s=(1 if kind == 'min' else -1):
                     s * self.branch_omega(K0 * np.tan(tt), ky, kz, br))
                res = minimize_scalar(f, bounds=(lo, hi), method='bounded',
                                      options=dict(xatol=1e-14, maxiter=500))
                kxs = K0 * np.tan(res.x)
                out.append((float(self.branch_omega(kxs, ky, kz, br)), float(kxs), br, kind))
        out.sort()
        return out

    def nreal_ms(self, w, ky, kz, tol=1e-7):
        r = self.ms_roots(np.array([w]), ky, kz)[0]
        return int(np.sum(np.abs(r.imag) < tol * np.maximum(np.abs(r), 1.0)))

    def window_structure(self, ky, kz):
        """Frequencies (omega > 0) of all mergers, the real-root count on each interval, and
        the critical frequency omega_c = lowest omega > 0 above which all four
        magnetosonic roots stay real (fast pair real)."""
        mg = self.mergers(ky, kz)
        pos = [m for m in mg if m[0] > 0]
        edges = [0.0] + [m[0] for m in pos] + [np.inf]
        counts = []
        for a, b in zip(edges[:-1], edges[1:]):
            if np.isinf(b):
                mid = a * 1.5 + 1.0
            else:
                mid = 0.5 * (a + b)
            counts.append(self.nreal_ms(mid, ky, kz))
        # omega_c: the upper edge of the uppermost interval with fewer than four real roots
        wc = 0.0
        kc = None
        brc = None
        for i in range(len(counts) - 1, -1, -1):
            if counts[i] < 4:
                wc = edges[i + 1]
                if i < len(pos):
                    kc = pos[i][1]
                    brc = pos[i][2]
                break
        windows = []
        for i, cnt in enumerate(counts):
            if cnt < 4:
                windows.append((edges[i], edges[i + 1], cnt))
        return dict(wc=wc, kc=kc, branch=brc, mergers=pos, edges=edges, counts=counts,
                     windows=windows, nwin=len(windows))

    # ------------------------------------------------------------------------------------
    # D at the critical frequency (retained fast root = the double root)
    # ------------------------------------------------------------------------------------
    def D_critical(self, ky, kz, ws=None):
        if ws is None:
            ws = self.window_structure(ky, kz)
        wc, kc = ws['wc'], ws['kc']
        if kc is None or wc <= 0:
            return np.nan + 0j, ws
        co = self.quartic(np.array([wc + 0j]), ky, kz)[0]
        # deflate by (k - kc)^2
        q, rem = np.polydiv(co[::-1], np.poly([kc, kc]))
        rest = np.roots(q)
        # the two remaining roots must be real and retained (v_gx > 0)
        keep = [complex(kc)]
        for kk in rest:
            if abs(kk.imag) < 1e-6 * max(1, abs(kk)):
                F, Fk, Fw = self.F_and_derivs(wc, kk.real, ky, kz)
                if -Fk / Fw > 0:
                    keep.append(complex(kk.real))
            elif kk.imag > 0:
                keep.append(kk)
        if len(keep) != 3:
            return np.nan + 0j, ws
        kms = np.array([keep])
        Dc = self.D(np.array([wc + 0j]), ky, kz, kms=kms, ok=np.array([True]))[0]
        return Dc, ws


def unitk(phi_deg):
    """k_perp unit vector at azimuth phi from +z (new convention): (k_y, k_z)."""
    ph = np.deg2rad(phi_deg)
    ky, kz = np.sin(ph), np.cos(ph)
    if abs(ky) < 1e-15:
        ky = 0.0
    if abs(kz) < 1e-15:
        kz = 0.0
    return ky, kz


# ----------------------------------------------------------------------------------------
# real zeros of D on the radiating branch (explicit search)
# ----------------------------------------------------------------------------------------
def real_zeros(fr, ky, kz, ws=None, dmin=1e-10, dmax=1e3, n=200, verify=True):
    """Search for real zeros of D/(i omega) on every real-omega interval where all four
    magnetosonic roots are real (the transmitted fast wave propagates).  The main interval is
    (omega_c, infinity); intermediate intervals (between complex-root windows) are also scanned.
    Returns dict with zeros (list of dicts), poles (sign changes through |D| -> infinity),
    Dc (D at omega_c / (i omega_c rho1 U1^2)), and the scan arrays."""
    if ws is None:
        ws = fr.window_structure(ky, kz)
    wc = ws['wc']
    U1sq = fr.U1 ** 2
    out = dict(wc=wc, windows=ws['windows'], nwin=ws['nwin'], zeros=[], poles=[], inter_zeros=[],
               inter_poles=[])
    Dc, _ = fr.D_critical(ky, kz, ws)
    out['Dc'] = (Dc / (1j * wc * U1sq)) if wc > 0 else np.nan
    out['Dc_k'] = Dc / (1j * U1sq * fr.U1)          # D_c / (i k_perp rho1 U1^3), k_perp = 1

    def fval(w):
        v = fr.Dn(np.atleast_1d(w).astype(complex), ky, kz)
        return v

    def scan_interval(a, b, store_z, store_p, main):
        if main:
            d = np.geomspace(dmin, dmax, n)
            w = a * (1 + d) if a > 0 else np.geomspace(1e-6, 1e3, n)
        else:
            # intermediate interval (a, b): map with offsets from both ends
            L = b - a
            s = np.concatenate([np.geomspace(1e-10, 0.5, n // 2), 1 - np.geomspace(1e-10, 0.5, n // 2)[::-1]])
            w = a + L * np.unique(s)
        f = fval(w)
        fr_ = f.real
        good = np.isfinite(fr_)
        res = dict(w=w, f=f)
        for i in range(len(w) - 1):
            if not (good[i] and good[i + 1]):
                continue
            if fr_[i] * fr_[i + 1] < 0:
                g = lambda x: fval(x)[0].real
                try:
                    x0 = brentq(g, w[i], w[i + 1], xtol=1e-15 * w[i], rtol=1e-15, maxiter=200)
                except Exception:
                    continue
                fz = fval(x0)[0]
                # classify: zero if |f| at root tiny relative to endpoint magnitudes
                ref = max(abs(fr_[i]), abs(fr_[i + 1]))
                entry = dict(w=float(x0), d=float(x0 / wc - 1) if wc > 0 else np.nan,
                             f_at=complex(fz), ref=float(ref),
                             vphase=float(x0 / np.hypot(ky, kz)))
                if verify:
                    s7, s6 = fr.sigma7(np.array([x0 + 0j]), ky, kz)
                    entry['s7'] = float(s7[0])
                    entry['s6'] = float(s6[0])
                if abs(fz) < 1e-6 * max(ref, 1e-3) or (verify and entry['s7'] < 1e-9):
                    store_z.append(entry)
                else:
                    store_p.append(entry)
        return res

    if wc > 0:
        out['scan'] = scan_interval(wc, np.inf, out['zeros'], out['poles'], True)
    else:
        out['scan'] = scan_interval(0.0, np.inf, out['zeros'], out['poles'], True)
    # intermediate intervals with four real roots below omega_c
    edges, counts = ws['edges'], ws['counts']
    for i, cnt in enumerate(counts):
        a, b = edges[i], edges[i + 1]
        if cnt == 4 and b <= wc * (1 + 1e-12) and b > 0 and a < wc:
            scan_interval(a, b, out['inter_zeros'], out['inter_poles'], False)
    return out


# ----------------------------------------------------------------------------------------
# growing modes: argument-principle count with a transported (analytic) basis of the
# outgoing subspace (discrete Kato transport)
# ----------------------------------------------------------------------------------------
def outgoing_subspace(fr, w, ky, kz):
    """Orthonormal basis S (8 x n) of the outgoing subspace (Im kx > 0) of the pencil at
    complex w, the spectral projector P, and n (must be 6 for Im w > 0)."""
    A0, A1 = fr.pencil(w, ky, kz)
    K = -np.linalg.solve(A1, A0)
    sc = max(abs(w), np.hypot(ky, kz), 1.0)
    T, Q, n = sla.schur(K, output='complex', sort=lambda x: x.imag > 1e-11 * sc)
    if n == 0 or n == 8:
        return Q[:, :n], None, n
    T11, T12, T22 = T[:n, :n], T[:n, n:], T[n:, n:]
    X = sla.solve_sylvester(T11, -T22, T12)
    Pm = np.zeros((8, 8), dtype=complex)
    Pm[:n, :n] = np.eye(n)
    Pm[:n, n:] = X
    P = Q @ Pm @ Q.conj().T
    return Q[:, :n], P, n


def lop_det(fr, w, ky, kz, R):
    """det of the 7x7 boundary matrix: rows mass, mom_x, mom_y, mom_z, energy,
    (k_z ind_y - k_y ind_z), div; columns J2 R (6) and the displacement column."""
    FL = fr.J2 @ R
    m = fr.mcol(np.array([w]), ky, kz)[0]
    M8 = np.column_stack([FL, m])
    M7 = np.vstack([M8[0], M8[1], M8[2], M8[3], M8[4], kz * M8[5] - ky * M8[6], M8[7]])
    return np.linalg.det(M7), M7


def winding_count(fr, ky, kz, eps_rel=1e-4, R_rel=60.0, dphi=0.25, dch=0.05, maxsteps=200000):
    """Number of zeros of the boundary determinant with Im w > eps inside |w| < R, from the
    phase accumulated along the line Im w = eps (w from -R to R) and the upper semicircle,
    with the outgoing basis transported by R_{j+1} = P_{j+1} R_j.
    Speed scale S = U1 + |V_2| + fast speed downstream (k_perp = 1).
    Returns dict(count=float, closure=det of basis holonomy, nbad=steps with n != 6, nsteps)."""
    S = fr.U1 + np.hypot(fr.V[0], fr.V[2]) + np.sqrt(fr.asq)
    eps = eps_rel * S
    R = R_rel * S
    a = 0.05 * S
    Lsh = np.arcsinh(np.sqrt(R ** 2 - eps ** 2) / a)
    # parametrise: s in [0,1] line, s in [1,2] arc
    def path(s):
        if s <= 1.0:
            t = -Lsh + 2 * Lsh * s
            return a * np.sinh(t) + 1j * eps
        th = (s - 1.0) * np.pi
        return np.sqrt(R ** 2 - eps ** 2) * np.cos(th) + 1j * (eps + R * np.sin(th))
    w0 = path(0.0)
    S0, P0, n0 = outgoing_subspace(fr, w0, ky, kz)
    Rb = S0.copy()
    D0, _ = lop_det(fr, w0, ky, kz, Rb)
    Dcur = D0
    total = 0.0
    s, ds = 0.0, 1.0 / 2000
    nbad = 0 if n0 == 6 else 1
    nsteps = 0
    while s < 2.0 - 1e-15 and nsteps < maxsteps:
        ds = min(ds, 2.0 - s)
        wn = path(s + ds)
        Sn, Pn, nn = outgoing_subspace(fr, wn, ky, kz)
        if nn != 6 or Pn is None:
            nbad += 1
            if ds > 1e-10:
                ds *= 0.3
                continue
            Rn = Sn if nn == 6 else Rb
        else:
            Rn = Pn @ Rb
        Dn, _ = lop_det(fr, wn, ky, kz, Rn)
        dph = np.angle(Dn / Dcur)
        ch = np.linalg.norm(Rn - Rb) / np.linalg.norm(Rb)
        nsteps += 1
        if (abs(dph) < dphi and ch < dch) or ds < 1e-10:
            total += dph
            Rb, Dcur, s = Rn, Dn, s + ds
            ds *= 1.6
        else:
            ds *= 0.3
    # holonomy of the transported basis (should be identity)
    Ccoef = np.linalg.lstsq(S0, Rb, rcond=None)[0]
    closure = np.linalg.det(Ccoef)
    return dict(count=total / (2 * np.pi), closure=complex(closure), nbad=nbad, nsteps=nsteps,
                eps=eps, R=R)


def newton_zero(fr, ky, kz, w0, tol=1e-12, itmax=60):
    """Newton iteration on D (energy-closed dispersion function) at complex w (Im w > 0)."""
    w = complex(w0)
    for _ in range(itmax):
        h = 1e-7 * max(1.0, abs(w))
        ws = np.array([w, w + h, w - h, w + 1j * h, w - 1j * h])
        Dv = fr.D(ws, ky, kz)
        if not np.all(np.isfinite(Dv)):
            return w, False
        dD = (Dv[1] - Dv[2]) / (2 * h)
        dw = -Dv[0] / dD
        if abs(dw) > 0.2 * max(1.0, abs(w)):
            dw *= 0.2 * max(1.0, abs(w)) / abs(dw)
        w = w + dw
        if w.imag <= 0:
            w = complex(w.real, 1e-9)
        if abs(dw) < tol * max(1.0, abs(w)):
            return w, True
    return w, False


def find_uhp_zeros(fr, ky, kz, re_max=None, im_min=2e-4, im_max=0.4, nre=161, nim=28):
    """grid search of |D| minima in the upper half plane, then Newton; returns verified zeros."""
    if re_max is None:
        re_max = 1.5 * (fr.U1 + np.sqrt(fr.asq))
    Rs = np.linspace(-re_max, re_max, nre)
    Is = np.geomspace(im_min, im_max, nim)
    W = (Rs[None, :] + 1j * Is[:, None]).ravel()
    Dv = fr.D(W, ky, kz)
    A = np.abs(Dv / (1j * W)).reshape(nim, nre)
    A = np.where(np.isfinite(A), A, np.inf)
    cands = []
    for i in range(nim):
        for j in range(nre):
            v = A[i, j]
            nb = A[max(i - 1, 0):i + 2, max(j - 1, 0):j + 2]
            if np.isfinite(v) and v <= nb.min():
                cands.append((v, complex(Rs[j], Is[i])))
    cands.sort(key=lambda c: c[0])
    found = []
    for v, w0 in cands[:12]:
        w, ok = newton_zero(fr, ky, kz, w0)
        if not ok or w.imag <= 1e-7:
            continue
        s7, s6 = fr.sigma7(np.array([w]), ky, kz)
        if s7[0] > 1e-9:
            continue
        if all(abs(w - f['w']) > 1e-6 for f in found):
            found.append(dict(w=w, s7=float(s7[0]), s6=float(s6[0])))
    return found


def dc_refined(fr, ky, kz, ws):
    """D_c/(i omega_c rho_1 U_1^2) with k_c Newton-refined on F_k = 0 along the critical branch."""
    wc, kc, br = ws["wc"], ws["kc"], ws["branch"]
    if kc is None or wc <= 0:
        return np.nan, np.nan
    k = float(kc)
    for _ in range(60):
        w = float(fr.branch_omega(np.array([k]), ky, kz, br)[0])
        co = fr.quartic(np.array([w + 0j]), ky, kz)[0].real[::-1]      # high -> low
        d1 = np.polyder(co); d2 = np.polyder(d1)
        dk = -np.polyval(d1, k) / np.polyval(d2, k)
        k += dk
        if abs(dk) < 1e-15 * (1 + abs(k)):
            break
    w = float(fr.branch_omega(np.array([k]), ky, kz, br)[0])
    co = fr.quartic(np.array([w + 0j]), ky, kz)[0]
    q, _ = np.polydiv(co[::-1], np.poly([k, k]))
    keep = [complex(k)]
    for kk in np.roots(q):
        if abs(kk.imag) < 1e-6 * max(1, abs(kk)):
            F, Fk, Fw = fr.F_and_derivs(w, kk.real, ky, kz)
            if -Fk / Fw > 0:
                keep.append(complex(kk.real))
        elif kk.imag > 0:
            keep.append(kk)
    if len(keep) != 3:
        return np.nan, w
    Dc = fr.D(np.array([w + 0j]), ky, kz, kms=np.array([keep]), ok=np.array([True]))[0]
    return float(np.real(Dc / (1j * w * fr.U1 ** 2))), w


# =====================================================================================================================
# Part 5. Rules of the paper: emission criterion, onset M_on of emission, strong-shock threshold beta_*
# =====================================================================================================================
G = 5.0 / 3.0
A_BS = 2.0 * (G * G + 1.0) / (G * (G - 1.0) ** 2)
B_BS = (2.0 / G) * np.sqrt((G + 1.0) / (G - 1.0))
PHI = np.arange(0.0, 181.0, 15.0)
GRID_SAMPLES = np.round(np.concatenate([np.arange(1.05, 5.0, 0.05), np.arange(5.0, 10.0, 0.1),
                                np.arange(10.0, 30.0 + 1e-9, 0.5)]), 4)
NBIS_SAMPLES = 8
GRID_FIG4A = np.round(np.concatenate([np.arange(1.05, 3.0, 0.05), np.arange(3.0, 6.0, 0.1), np.arange(6.0, 12.0, 0.25),
                                np.arange(12.0, 40.0 + 1e-9, 0.5)]), 4)
NBIS_FIG4A = 10


def beta_star(theta_deg):
    t = np.radians(theta_deg)
    return A_BS * np.sin(t) ** 2 + B_BS * np.sin(t) * np.cos(t)


def emits(th, beta, Mf):
    """sign criterion with the refined D_c on the 13 azimuths; None if the state cannot be built."""
    try:
        fr = Front(th, beta, float(Mf))
    except Exception:
        return None
    em = False
    for p in PHI:
        ky, kz = unitk(float(p))
        try:
            ws = fr.window_structure(ky, kz)
            if ws['kc'] is None or not ws['wc'] > 0:
                continue
            dc, _ = dc_refined(fr, ky, kz, ws)
            dinf = float(fr.Dn(np.array([ws['wc'] * 1001.0 + 0j]), ky, kz)[0].real)
        except Exception:
            continue
        if np.isfinite(dc) and dc < 0 and dinf > 0:
            em = True
            break
    return em


def direct(th, beta, Mf):
    """number of real zeros of D on the radiating range over the 13 azimuths (direct search)."""
    try:
        fr = Front(th, beta, float(Mf))
    except Exception:
        return None
    n = 0
    for p in PHI:
        ky, kz = unitk(float(p))
        try:
            rz = real_zeros(fr, ky, kz, n=160)
            n += len(rz['zeros']) + len(rz['inter_zeros'])
        except Exception:
            pass
    return n


def onset(theta_deg, beta, rule="fig4a"):
    """Onset M_on of spontaneous emission at (theta_Bn, beta): the smallest M_f at which emits() is true.
    Rule of the paper: scan the grid of M_f and bisect the first interval that starts to emit,
      rule="fig4a"    GRID_FIG4A, M_f = 1.05 to 40, and 10 bisections (Figure 4(a) of the paper)
      rule="samples"  GRID_SAMPLES, M_f = 1.05 to 30, and 8 bisections (the observed shocks)
    No onset is computed for beta >= beta_*(theta_Bn).  Returns dict(M_on, bracket, rule, note, nerr):
    M_on is the upper end of the final bracket, inf if no grid point emits, None if beta >= beta_*."""
    if rule not in ("fig4a", "samples"):
        raise ValueError('rule must be "fig4a" or "samples"')
    grid, nbis = (GRID_FIG4A, NBIS_FIG4A) if rule == "fig4a" else (GRID_SAMPLES, NBIS_SAMPLES)
    rec = dict(theta=theta_deg, beta=beta, beta_star=float(beta_star(theta_deg)), rule=rule)
    if beta >= rec["beta_star"]:
        rec.update(M_on=None, bracket=None, note="beta >= beta_*", nerr=0)
        return rec
    prev, hit, nerr = None, None, 0
    for M in grid:
        e = emits(theta_deg, beta, M)
        if e is None:
            nerr += 1
            continue
        if e:
            hit = float(M)
            break
        prev = float(M)
    if hit is None:
        rec.update(M_on=float("inf"), bracket=None, note="no onset up to M_f = %g" % grid[-1], nerr=nerr)
    elif prev is None:
        rec.update(M_on=hit, bracket=[None, hit], note="emits at the start of the scan", nerr=nerr)
    else:
        lo, hi = prev, hit
        for _ in range(nbis):
            mid = 0.5 * (lo + hi)
            e = emits(theta_deg, beta, mid)
            if e is None:
                break
            if e:
                hi = mid
            else:
                lo = mid
        rec.update(M_on=hi, bracket=[lo, hi], note="scan and bisection", nerr=nerr)
    return rec


# =====================================================================================================================
# Part 6. Convenience functions (angles in degrees)
# =====================================================================================================================
COS_TOL = 1e-5      # |k_hat.B_1| below this: A, S, E waves evaluated at the one-sided limit (production rule)
PAR_TOL = 1e-6      # rad from +-B_1: degenerate transverse polarization, response undefined (production rule)


def fast_mach(theta_deg, beta, MA, g=GAM):
    """Fast magnetosonic Mach number M_f = M_A v_A1/v_fn1 (v_fn1 the upstream fast speed along the normal)."""
    return MA / fast_normal_speed(beta, theta_deg, g)


def shock(theta_deg, beta, Mf=None, MA=None, g=GAM):
    """Shock of Part 2 from theta_Bn (deg), the upstream total beta and either M_f or M_A."""
    if (Mf is None) == (MA is None):
        raise ValueError("give exactly one of Mf and MA")
    if Mf is None:
        Mf = fast_mach(theta_deg, beta, MA, g)
    return Shock(theta_deg, beta, Mf, g)


def khat_deg(theta_k, phi):
    """Unit wavevectors (N,3) from theta_k (from +x) and phi (from +z toward +y), degrees; inputs broadcast, then flatten."""
    th, ph = np.broadcast_arrays(np.radians(np.asarray(theta_k, float)), np.radians(np.asarray(phi, float)))
    return khat_of(th.ravel(), ph.ravel())


def special_directions(sh, khat, family):
    """Directions where the solver's value is not the limit of its neighbours (rules of the production single-wave
    maps, with the degenerate magnetosonic family chosen by c_s1 against v_A1):
      code 2, within PAR_TOL of +-B_1: the polarization is undefined for Alfven waves and for the magnetosonic wave
              whose phase speed along B_1 is v_A1 (fast if v_A1 > c_s1, slow if c_s1 > v_A1), which is degenerate
              with the Alfven wave; the response depends on the direction of approach and is set to nan;
      code 1, |k_hat.B_1| < COS_TOL for Alfven, slow and entropy waves: there omega' = 0 and the downstream slow roots
              merge with the entropy root, so the elimination loses accuracy; the wave is evaluated at k_hat turned
              toward B_1 to k_hat.B_1 = +-COS_TOL (the side of its own sign, + on the circle), the one-sided limit.
    Returns (code (N,), k_hat with the code-1 rows turned)."""
    kh = np.array(khat, float)
    b1 = sh.W1[5:8] / np.linalg.norm(sh.W1[5:8])
    c = kh @ b1
    code = np.zeros(kh.shape[0], np.int8)
    degenerate = family == "A" or (family == "F" and sh.c1sq <= 1.0) or (family == "S" and sh.c1sq >= 1.0)
    if degenerate:
        code[np.abs(c) > np.cos(PAR_TOL)] = 2
    if family in ("A", "S", "E"):
        m = (np.abs(c) < COS_TOL) & (code == 0)
        if np.any(m):
            tgt = np.where(c[m] < 0, -COS_TOL, COS_TOL)
            k = kh[m]
            perp = b1[None, :] - c[m][:, None] * k
            pn = np.linalg.norm(perp, axis=1)
            d = np.arcsin(tgt) - np.arctan2(c[m], pn)
            kh[m] = np.cos(d)[:, None] * k + np.sin(d)[:, None] * perp / pn[:, None]
            code[m] = 1
    return code, kh


def _critical_pair(sh, phi_deg):
    """Omega_c(phi) and Omega_c(phi + 180 deg) for an array of azimuths (deg), computed once per distinct azimuth."""
    key = np.round(np.mod(phi_deg, 360.0), 9)
    uniq, inv = np.unique(key, return_inverse=True)
    wp = np.array([critical_speed(sh, np.radians(u))[0] for u in uniq])
    wm = np.array([critical_speed(sh, np.radians(u + 180.0))[0] for u in uniq])
    return wp[inv], wm[inv]


def wave_response(sh, family, theta_k, phi, norm="paper", sense=None, nu=0.0):
    """Response of the front to incident waves of one family ("F", "A", "S", "E") with wavevectors at theta_k and phi
    (degrees; scalars or arrays of any shape that broadcast).  nu > 0 damps the six downstream waves and the motion of
    the front at the common rate nu, in units of k_perp v_A1, with the incident wave undamped and the div B condition
    dropped (damped_response, prescription "complex", Paper I Appendix C).
    Returns a dict of arrays of the broadcast shape (length 1 for scalar input), per unit amplitude eps (see norm):
      omega       shock-frame frequency per unit |k|, units of v_A1
      Omega       along-front phase speed omega/k_perp, units of v_A1 (divide by sh.U1 for units of U_1)
      zeta_k      complex zeta |k|
      ripple      |zeta| |k|  (the quantity g that slope() of Part 3 returns)
      slope       s = k_perp |zeta| = ripple sin(theta_k), the tilt of the front
      phase       phase of zeta relative to the incident d rho at the front, deg (nan if d rho = 0).  For omega > 0,
                  +90 deg means that zeta lags d rho by a quarter period: the front velocity is in phase with d rho
                  (downstream, +x, while d rho > 0); -90 deg means antiphase
      Dcal, S     D at (Omega, phi) and k_perp = 1 (units rho_1 v_A1^3; Dcal/sh.U1**3 in the units of the paper) and
                  the forcing S, so that k_perp zeta = S/Dcal
      evanescent  -Omega_c(phi + 180 deg) < Omega < Omega_c(phi): the transmitted fast wave is evanescent (the range
                  between the critical angles)
      special     0 regular, 1 evaluated at the one-sided limit, 2 undefined (nan); see special_directions()
      bad         singular elimination or a wrong number of outgoing waves (values set to nan)"""
    th_in, ph_in = np.broadcast_arrays(np.asarray(theta_k, float), np.asarray(phi, float))
    shape = th_in.shape if th_in.ndim > 0 else (1,)
    kh0 = khat_deg(th_in, ph_in)
    if sense is not None:
        sv = np.broadcast_to(np.asarray(sense, float), shape).ravel()
        if not np.all(np.isin(sv, (-1.0, 1.0))):
            raise ValueError("sense must be +1 or -1 (or None for the default)")
        sense = sv
    if nu < 0:
        raise ValueError("nu must be >= 0")
    code, kh = special_directions(sh, kh0, family)
    kperp = np.hypot(kh[:, 1], kh[:, 2])
    with np.errstate(all="ignore"):                  # degenerate directions (code 2) divide by zero and are set to nan
        om, psi, wp, sg, X = incident(sh, kh, family, sense, norm)
        b = np.einsum("ab,nb->na", sh.Ax1, psi)
        if nu == 0.0:
            rr = front_response(sh, om.astype(complex), kh[:, 1], kh[:, 2])
            D = rr["D"]
            S = np.sum(rr["R"] * b, axis=1)
            bad = rr["sing"] | (np.abs(rr["nkeep"]) != 3)
        else:
            rr = damped_response(sh, om.astype(complex), kh[:, 1], kh[:, 2], nu * kperp, b, "complex")
            D, S, bad = rr["D"], rr["S"], rr["bad"]
        z = S / D
        drho = psi[:, 0]
        phase = np.where(np.abs(drho) > 1e-12 * np.max(np.abs(psi), axis=1),
                         np.degrees(np.angle(z / np.where(drho != 0, drho, 1.0))), np.nan)
        Om = om / kperp
        Dcal = D / kperp
        phi_pt = np.degrees(np.arctan2(kh0[:, 1], kh0[:, 2]))
        wcp, wcm = _critical_pair(sh, phi_pt)
        ev = (kperp > 0) & (Om > -wcm) & (Om < wcp)
    bad = bad | ~np.isfinite(z) | (code == 2)
    nanif = lambda a: np.where(bad, np.nan, a).reshape(shape)
    cnan = lambda a: np.where(bad, np.nan + 0j, a).reshape(shape)
    return dict(omega=om.reshape(shape), Omega=Om.reshape(shape), zeta_k=cnan(z), ripple=nanif(np.abs(z)),
                slope=nanif(np.abs(z) * kperp), phase=nanif(phase), Dcal=cnan(Dcal), S=cnan(S),
                evanescent=ev.reshape(shape), special=code.reshape(shape), bad=bad.reshape(shape),
                sense=sg.reshape(shape))


def critical_phase_speed(sh, phi):
    """Critical phase speed Omega_c(phi) (units of v_A1), phi in degrees: above it the transmitted fast wave
    propagates, at it its normal group velocity vanishes.  It can be negative behind shocks with M_f < 1.22."""
    return critical_speed(sh, np.radians(phi))[0]


def _Omega_incident(sh, family, theta_k, phi, sense=None):
    kh = khat_deg(theta_k, phi)
    om = incident(sh, kh, family, sense)[0]
    return om / np.hypot(kh[:, 1], kh[:, 2])


def critical_angles(sh, family, phi, n=3601, sense=None):
    """Angles of incidence theta_k (deg) at the azimuth phi (deg) at which the incident wave has the along-front phase
    speed Omega_c(phi) ("+") or -Omega_c(phi + 180 deg) ("-"): the critical angles, where the response has its
    square-root cusps.  Returns a sorted list of (theta_k, "+" or "-")."""
    wcp = critical_phase_speed(sh, phi)
    wcm = critical_phase_speed(sh, phi + 180.0)
    th = np.linspace(1e-4, 180.0 - 1e-4, n)
    with np.errstate(all="ignore"):
        Om = _Omega_incident(sh, family, th, np.full(n, float(phi)), sense)
    out = []
    for target, tag in ((wcp, "+"), (-wcm, "-")):
        f = Om - target
        for i in np.nonzero(np.sign(f[:-1]) * np.sign(f[1:]) < 0)[0]:
            g = lambda t: float(_Omega_incident(sh, family, t, phi, sense)[0] - target)
            t0 = brentq(g, th[i], th[i + 1], xtol=1e-13)
            if abs(g(t0)) < 1e-7 * (1.0 + abs(target)):           # a root, not a jump of the sense
                out.append((t0, tag))
    return sorted(out)


def D_front(sh, Omega, phi, nu=0.0):
    """D(Omega, phi) at k_perp = 1 (units rho_1 v_A1^3; divide by sh.U1**3 for the units of the paper); Omega (units of
    v_A1) real or complex, scalar or array.  nu > 0 gives the damped D(Omega + i nu) of damped_response (independent
    of the dropped condition, Paper I Appendix C).  At Omega = 0 with phi = 90 or 270 deg the downstream slow roots
    coincide and D is set to nan (its limit is finite)."""
    Om = np.atleast_1d(np.asarray(Omega, complex))
    ph = np.radians(phi)
    if nu == 0.0:
        D = Delta(sh, Om, ph)
    else:
        ky, kz = np.full(Om.shape, np.sin(ph)), np.full(Om.shape, np.cos(ph))
        D = damped_response(sh, Om, ky, kz, np.full(Om.shape, float(nu)), None, "complex")["D"]
    sing = (np.abs(Om) < 1e-10 * sh.U1) & (abs(np.cos(ph)) < 1e-10)
    return np.where(sing, np.nan + 0j, D)


def Dc_criterion(theta_deg, beta, Mf, phi, g=GAM, fr=None):
    """The emission criterion of the paper at one azimuth phi (deg): Dc = D_c/(i Omega_c rho_1 U_1^2) with the
    Newton-refined double root, Omega_c (units of v_A1), and Dinf = D/(i Omega rho_1 U_1^2) at 1001 Omega_c, which must
    be positive.  The front emits at phi if Dc < 0 and Dinf > 0 (emits() applies this at 13 azimuths).  Where Omega_c
    is not positive (M_f < 1.22 and k_perp close to -V_2perp) the criterion does not apply: Dc is nan and Omega_c is the
    (negative) critical phase speed of Part 2."""
    if fr is None:
        fr = Front(theta_deg, beta, float(Mf), g)
    ky, kz = unitk(float(phi))
    ws = fr.window_structure(ky, kz)
    if ws["kc"] is None or not ws["wc"] > 0:
        wc2 = critical_speed(Shock(theta_deg, beta, float(Mf), g), np.radians(phi))[0]
        return dict(Dc=np.nan, Omega_c=wc2, Dinf=np.nan, emits=False)
    dc, _ = dc_refined(fr, ky, kz, ws)
    dinf = float(fr.Dn(np.array([ws["wc"] * 1001.0 + 0j]), ky, kz)[0].real)
    return dict(Dc=dc, Omega_c=ws["wc"], Dinf=dinf, emits=bool(np.isfinite(dc) and dc < 0 and dinf > 0))


def emitting_azimuths(theta_deg, beta, Mf, phis=np.arange(0.0, 181.0, 1.0), g=GAM):
    """Azimuths (deg) among phis at which the criterion of Dc_criterion() says that the front emits."""
    fr = Front(theta_deg, beta, float(Mf), g)
    return [float(p) for p in phis if Dc_criterion(theta_deg, beta, Mf, p, g, fr)["emits"]]


def emission_phase_speed(sh, phi):
    """Real zeros of D above Omega_c(phi) (phi in deg) by the search of Part 2: returns (Omega_c, zeros), each zero a
    dict with s_e (= Omega_e, units of v_A1), offset (= Omega_e/Omega_c - 1), dDds and the group velocity of the
    emitted fast wave (vgx, vg_perp)."""
    return emission_zeros(sh, np.radians(phi))


def growing_modes(theta_deg, beta, Mf, phi, g=GAM):
    """Growing corrugations at azimuth phi (deg): zeros of D with Im Omega > 0, from the minima of |D/(i Omega)| on the
    grid of find_uhp_zeros (Part 4) and on a finer grid over |Re Omega| < 1.5 max(Omega_c(phi), Omega_c(phi + 180)),
    where the zeros of the instability bands lie, each refined by Newton.  Returns a list of dicts with w = Omega
    (units of v_A1 at k_perp = 1; the growth rate is k_perp v_A1 Im w) and the smallest singular values s7, s6 of the
    boundary matrix at the zero, largest growth first.  winding_count(Front(...), *unitk(phi))["count"] counts them."""
    fr = Front(theta_deg, beta, float(Mf), g)
    ky, kz = unitk(float(phi))
    found = list(find_uhp_zeros(fr, ky, kz))
    wc = [fr.window_structure(*unitk(float(p)))["wc"] for p in (phi, phi + 180.0)]
    wc = [abs(w) for w in wc if np.isfinite(w) and w > 0]
    re_max = 1.5 * max(wc) if wc else None
    for z in find_uhp_zeros(fr, ky, kz, re_max=re_max, im_min=2e-5, im_max=0.1, nre=301, nim=40):
        if all(abs(z["w"] - f["w"]) > 1e-6 for f in found):
            found.append(z)
    return sorted(found, key=lambda z: -z["w"].imag)


# =====================================================================================================================
# Part 7. Self-test
# =====================================================================================================================
def _largest_near_critical(sh, family, nu, phis=np.arange(0.0, 181.0, 15.0), half_width=3.0, n=60):
    """largest s/eps within half_width deg of the critical angles at the azimuths phis (damped response for nu > 0)."""
    best = np.nan
    for phi in phis:
        for tc, tag in critical_angles(sh, family, phi):
            off = np.geomspace(1e-5, half_width, n)
            th = np.concatenate([tc - off, [tc], tc + off])
            th = th[(th > 0) & (th < 180)]
            v = np.nanmax(wave_response(sh, family, th, phi, nu=nu)["slope"])
            best = v if not np.isfinite(best) else max(best, v)
    return best


def self_test():
    """Checks against the conservation laws, between the two formulations of D, and against numbers printed in the
    paper.  One line per check; returns True if all pass."""
    import time
    t0 = time.time()
    rows = []

    def row(name, value, expected, ok):
        rows.append(bool(ok))
        print("  %-68s %-10s %-24s %s" % (name, value, expected, "ok" if ok else "FAILED"))

    def safe(fn):
        try:
            return fn()
        except Exception:
            return np.nan

    print("linear_solver self-test")
    sh = shock(70.0, 0.1, Mf=1.8)
    res = float(np.max(np.abs(sh.rh_res) / (np.abs(Fv(sh.W1, 0)) + 1.0)))
    row("Rankine-Hugoniot residual (70 deg, beta 0.1, M_f 1.8)", "%.1e" % res, "< 1e-12", res < 1e-12)
    chk = check_incident(sh)
    v = max(c["bulk_rel"] for c in chk.values())
    row("incident waves solve the upstream equations (4 families)", "%.1e" % v, "< 1e-12", v < 1e-12)
    v = max(c["dependent_row"] for c in chk.values())
    row("div B row = combination of the induction rows (incident columns)", "%.1e" % v, "< 1e-12", v < 1e-12)
    rng = np.random.default_rng(1)
    kh = rng.normal(size=(200, 3)); kh /= np.linalg.norm(kh, axis=1)[:, None]
    v = 0.0
    for fam in ("F", "A", "S", "E"):
        psi = incident(sh, kh, fam)[1]
        size = np.abs(psi[:, 0]) if fam == "E" else np.linalg.norm(psi[:, 1:4], axis=1)
        v = max(v, float(np.max(np.abs(size - 1.0))))
    row("unit amplitude: |dV|/v_A1 = 1 (F, A, S), |d rho|/rho_1 = 1 (E)", "%.1e" % v, "< 1e-12", v < 1e-12)
    fr = Front(70.0, 0.1, 1.8)
    worst = 0.0
    for phi in (0.0, 60.0, 135.0, 180.0):
        wc = critical_phase_speed(sh, phi)
        for Om in (1.5 * wc, 4.0 * wc, 0.5 * wc + 0.05j, 2.0 * wc + 0.2j):
            d1 = D_front(sh, Om, phi)[0]
            d2 = fr.D(np.array([complex(Om)]), *unitk(phi))[0]
            worst = max(worst, abs(d1 - d2) / abs(d2))
    row("D of Part 2 against D of Part 4 (16 points)", "%.1e" % worst, "< 1e-8", worst < 1e-8)
    s5 = shock(70.0, 0.1, Mf=5.0)
    sc, zs = emission_phase_speed(s5, 0.0)
    row("Omega_c/v_A1, emitting front of Fig. 3(e) (70 deg, 0.1, 5, phi 0)", "%.4f" % sc, "paper 2.57", abs(sc - 2.57) < 0.005)
    v = zs[0]["offset"] if zs else np.nan
    row("Omega_e/Omega_c - 1, same front", "%.5f" % v, "paper 0.0116", abs(v - 0.0116) < 5e-5)
    o = onset(62.0, 1.4, rule="samples")
    v = 1.7 / o["M_on"] if o["M_on"] else np.nan
    row("M_f/M_on, median interplanetary shock (62 deg, 1.4, 1.7)", "%.3f" % v, "paper 0.94", abs(v - 0.94) < 0.005)
    sm = shock(62.0, 1.4, Mf=1.7)

    def outer():
        tc = [t for t, tag in critical_angles(sm, "F", 0.0) if tag == "-"][0]
        return float(np.max(wave_response(sm, "F", [tc - 1e-5, tc + 1e-5], 0.0)["slope"]))
    v = safe(outer)
    row("largest s/eps of fast waves there (phi 0, outer critical angle)", "%.2f" % v, "paper 7.2", abs(v - 7.2) < 0.05)
    v = safe(lambda: _largest_near_critical(sm, "F", 0.04))
    row("the same damped at nu = 0.04 k_perp v_A1 (phi 0, 15, ..., 180)", "%.2f" % v, "paper 1.9", abs(v - 1.9) < 0.05)

    def ref70():
        tc = [t for t, tag in critical_angles(sh, "F", 180.0) if tag == "+"][0]
        return float(np.max(wave_response(sh, "F", [tc - 1e-5, tc + 1e-5], 180.0)["slope"]))
    v = safe(ref70)
    row("largest s/eps of fast waves, 70 deg reference shock (phi 180)", "%.2f" % v, "4.19 (paper: 4.1 to 6.6)",
        abs(v - 4.19) < 0.005)
    r = wave_response(sh, "F", 70.0, 0.0)
    row("fast wave along B_1 at beta 0.1 (degenerate with Alfven): undefined", "special %d" % r["special"][0],
        "nan, special 2", bool(np.isnan(r["slope"][0]) and r["special"][0] == 2))
    r = wave_response(sm, "S", 90.0, 90.0)
    row("slow wave with k.B_1 = 0 at the median shock: one-sided limit", "special %d" % r["special"][0],
        "finite, special 1", bool(np.isfinite(r["slope"][0]) and r["special"][0] == 1))
    gz = safe(lambda: growing_modes(45.0, 0.1, 2.875, 180.0))
    v = gz[0]["w"].imag if isinstance(gz, list) and gz else np.nan
    row("growth rate/(k_perp v_A1), 45 deg, beta 0.1, M_f 2.875, phi 180", "%.4f" % v, "paper peak 0.007",
        abs(v - 0.007) < 0.0005)
    print("  %d of %d checks passed in %.0f s" % (sum(rows), len(rows), time.time() - t0))
    return all(rows)


if __name__ == "__main__":
    import sys
    sys.exit(0 if self_test() else 1)
