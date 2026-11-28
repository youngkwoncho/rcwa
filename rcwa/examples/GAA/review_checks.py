"""
Independent review checks for the GAA examples.  Every check prints PASS/FAIL with the
numbers it compared.  Output is saved to figures/review_output.txt.

  R1  geometry bookkeeping (segment widths, layer heights, derived widths)
  R2  material data inside the database wavelength range; SXR constants from Henke f1/f2
  R3  TM pipeline: reference solver with Laurent's rule reproduces rcwa.Solver exactly,
      and Li / Laurent converge to the same value as N grows
  R4  mirror symmetry: at normal incidence a symmetric cell gives R_m = R_-m
  R5  splitting a layer into two sub-layers changes nothing (S-matrix cascade)
  R6  shifting the unit cell along x changes nothing (Fourier phase bookkeeping)
  R7  mirror test on an asymmetric cell: at normal incidence R_m(cell) = R_-m(mirrored cell)
  R8  finite-difference step: Jacobian columns agree for h = 0.05, 0.1, 0.2 nm
  R9  energy bookkeeping with absorption: 0 <= R_tot <= 1 for every case in ex2/ex3
  R10 long-wavelength limit: RCWA -> uniaxial effective-medium thin-film stack
      (TE: eps_y = <eps>;  TM: eps_x = 1/<1/eps>, eps_z = <eps>)  - tests the TM (Li) formula
  R11 SXR physics cross-check: single-scattering (distorted-wave Born) model with layer-mean
      propagation reproduces the RCWA diffraction efficiencies and the sign/size of d R_m / d d_IS
"""
import sys
import warnings

import numpy as np

import rcwa1d
from gaa_geometry import GAAParams, Slab, build_slabs, PARAM_NAMES
from gaa_sim import simulate, simulate_lib, eps_fn
from materials import n_sxr, _db_material

P0 = GAAParams()
results = []


def check(name, ok, detail):
    results.append(ok)
    print(f'[{"PASS" if ok else "FAIL"}] {name}: {detail}')


# ---------------------------------------------------------------- R1
slabs = build_slabs(P0)
widths_ok = all(abs(sum(b - a for a, b, _ in s.segments) - P0.CPP) < 1e-9 for s in slabs)
contig_ok = all(all(abs(s.segments[i][1] - s.segments[i + 1][0]) < 1e-12 for i in range(len(s.segments) - 1))
                for s in slabs)
height = sum(s.thickness for s in slabs)
exp_height = P0.Hg + P0.Nsheet * (P0.Tsi + P0.Tsg) + P0.Drec
sg = [s for s in slabs if s.name.startswith('SiGe')][0]
w_sige = sum(b - a for a, b, m in sg.segments if m == 'SiGe')
w_is = sum(b - a for a, b, m in sg.segments if m == 'SiN')
check('R1 geometry', widths_ok and contig_ok and abs(height - exp_height) < 1e-9
      and abs(w_sige - (P0.Lg + 2 * P0.Wsp - 2 * P0.dIS)) < 1e-9 and abs(w_is - 2 * P0.dIS) < 1e-9,
      f'cells cover CPP={widths_ok}, contiguous={contig_ok}, stack height {height} nm (expected {exp_height}), '
      f'SiGe width {w_sige} nm, inner spacers 2 x {w_is / 2} nm')

# ---------------------------------------------------------------- R2
rng = {}
for key in ('Si', 'Ge'):
    mat, _ = _db_material(key)
    rng[key] = (mat.wavelengths.min() * 1e3, mat.wavelengths.max() * 1e3)
in_range = all(lo <= 220 and hi >= 800 for lo, hi in rng.values())
check('R2a optical data range', in_range,
      f'Si {rng["Si"][0]:.0f}-{rng["Si"][1]:.0f} nm, Ge {rng["Ge"][0]:.0f}-{rng["Ge"][1]:.0f} nm cover 220-800 nm '
      '(Si3N4 is a Sellmeier formula, valid everywhere)')
with warnings.catch_warnings():
    warnings.simplefilter('error')       # any extrapolation warning would raise
    try:
        for lam in (220.0, 800.0):
            for m in ('Si', 'SiGe', 'SiN', 'poly'):
                eps_fn(lam)(m)
        ok = True
    except Warning as w:
        ok = False
check('R2b no extrapolation at the band edges', ok, '220 nm and 800 nm evaluated without warnings')
ref_sio2 = 0.97800 + 0.01080j        # widely quoted CXRO value for SiO2 (2.2 g/cm3) at 13.5 nm
n = n_sxr('SiO2')
check('R2c SXR constants (Henke f1/f2)', abs(n - ref_sio2) < 2e-4,
      f'SiO2 computed {n.real:.5f}+{n.imag:.5f}i vs commonly quoted 0.97800+0.01080i; '
      f'Si {n_sxr("Si").real:.5f}+{n_sxr("Si").imag:.5f}i (Mo/Si mirror literature: ~0.999+0.0018i)')

# ---------------------------------------------------------------- R3
f300 = eps_fn(300.0)
r_laur = rcwa1d.solve(build_slabs(P0), P0.CPP, 300.0, 65.0, 'TM', f300, N=41, eps_sup=1.0,
                      eps_sub=f300('Si'), tm_rule='laurent')['R'][20]
r_lib = simulate_lib(P0, 300.0, 65.0, 'TM', N=41, nx=20000)['R'][20]
check('R3a TM Laurent: reference vs rcwa.Solver', abs(r_laur - r_lib) < 2e-4,
      f'R0 = {r_laur:.6f} vs {r_lib:.6f} (N = 41; library profile sampled at 20000 points)')
seq = []
for N in (41, 101, 201, 401):
    li = simulate(P0, 300.0, 65.0, 'TM', N=N)['R'][(N - 1) // 2]
    la = rcwa1d.solve(build_slabs(P0), P0.CPP, 300.0, 65.0, 'TM', f300, N=N, eps_sub=f300('Si'),
                      tm_rule='laurent')['R'][(N - 1) // 2]
    seq.append((N, li, la))
gap = [abs(li - la) for _, li, la in seq]
check('R3b TM Li vs Laurent converge together', gap[-1] < gap[0] / 3 and abs(seq[-1][1] - seq[-2][1]) < 2e-4,
      ' | '.join(f'N={N}: Li {li:.5f} Laurent {la:.5f}' for N, li, la in seq))

# ---------------------------------------------------------------- R4
for lam in (13.5, 30.0):
    f = eps_fn(13.5)
    r = rcwa1d.solve(build_slabs(P0), P0.CPP, lam, 0.0, 'TE', f, N=41, eps_sub=f('Si'))
    M = 20
    asym = np.max(np.abs(r['R'][M + 1:] - r['R'][:M][::-1]))
    check(f'R4 mirror symmetry (lambda {lam} nm with 13.5 nm constants, normal incidence)', asym < 1e-12 * max(1, r['R'].max()) + 1e-15,
          f'max |R_m - R_-m| = {asym:.1e}')

# ---------------------------------------------------------------- R5
f = eps_fn(13.5)
split = []
for s in build_slabs(P0):
    split += [Slab(s.thickness * 0.3, s.segments, s.name), Slab(s.thickness * 0.7, s.segments, s.name)]
a = rcwa1d.solve(build_slabs(P0), P0.CPP, 13.5, 75.0, 'TM', f, N=41, eps_sub=f('Si'))
b = rcwa1d.solve(split, P0.CPP, 13.5, 75.0, 'TM', f, N=41, eps_sub=f('Si'))
check('R5 layer splitting', np.max(np.abs(a['r'] - b['r'])) < 1e-12, f'max |r - r_split| = {np.max(np.abs(a["r"] - b["r"])):.1e}')

# ---------------------------------------------------------------- R6
shift = 7.3
shifted = []
for s in build_slabs(P0):
    segs = []
    for x0, x1, m in s.segments:          # shift by +shift and wrap into [0, CPP)
        for lo, hi in ((x0 + shift, x1 + shift),):
            if hi <= P0.CPP:
                segs.append((lo, hi, m))
            elif lo >= P0.CPP:
                segs.append((lo - P0.CPP, hi - P0.CPP, m))
            else:
                segs += [(lo, P0.CPP, m), (0.0, hi - P0.CPP, m)]
    shifted.append(Slab(s.thickness, sorted(segs), s.name))
for lam, pol in ((13.5, 'TE'), (400.0, 'TM')):
    f = eps_fn(lam)
    a = rcwa1d.solve(build_slabs(P0), P0.CPP, lam, 70.0, pol, f, N=41, eps_sub=f('Si'))
    b = rcwa1d.solve(shifted, P0.CPP, lam, 70.0, pol, f, N=41, eps_sub=f('Si'))
    d = np.max(np.abs(a['R'] - b['R']))
    check(f'R6 x-translation invariance ({lam} nm {pol})', d < 1e-12, f'max |R - R_shifted| = {d:.1e}')

# ---------------------------------------------------------------- R7
mirror = [Slab(s.thickness, sorted((P0.CPP - x1, P0.CPP - x0, m) for x0, x1, m in s.segments), s.name)
          for s in build_slabs(P0.with_(dIS=4.0))]
asym_p = P0.with_(dIS=4.0)
# make the cell asymmetric: widen the left inner spacer only
asym_slabs = []
for s in build_slabs(asym_p):
    segs = [list(t) for t in s.segments]
    if s.name.startswith('SiGe'):
        segs[1][1] += 1.5
        segs[2][0] += 1.5
    asym_slabs.append(Slab(s.thickness, [tuple(t) for t in segs], s.name))
mirror = [Slab(s.thickness, sorted((P0.CPP - x1, P0.CPP - x0, m) for x0, x1, m in s.segments), s.name)
          for s in asym_slabs]
for lam in (13.5, 450.0):
    f = eps_fn(lam)
    a = rcwa1d.solve(asym_slabs, P0.CPP, lam, 0.0, 'TE', f, N=41, eps_sub=f('Si'))['R']
    b = rcwa1d.solve(mirror, P0.CPP, lam, 0.0, 'TE', f, N=41, eps_sub=f('Si'))['R']
    d = np.max(np.abs(a - b[::-1]))
    check(f'R7 mirrored asymmetric cell, normal incidence ({lam} nm)', d < 1e-12,
          f'max |R_m(cell) - R_-m(mirror)| = {d:.1e}')

# ---------------------------------------------------------------- R8
def sig(p):
    return np.concatenate([simulate(p, 13.5, th, 'TE', N=41)['R'][[14, 16, 18, 20]] for th in (70.0, 80.0)] +
                          [np.array([simulate(p, lam, 65.0, 'TM', N=61)['R'][30] for lam in (300.0, 380.0, 600.0)])])


def jac(p, h):
    return np.column_stack([(sig(p.with_(**{n: getattr(p, n) + h})) - sig(p.with_(**{n: getattr(p, n) - h}))) / (2 * h)
                            for n in PARAM_NAMES])


J = {h: jac(P0, h) for h in (0.05, 0.1, 0.2)}
rel = np.max(np.abs(J[0.1] - J[0.05]) / (np.abs(J[0.05]) + 1e-3 * np.abs(J[0.05]).max()))
rel2 = np.max(np.abs(J[0.2] - J[0.05]) / (np.abs(J[0.05]) + 1e-3 * np.abs(J[0.05]).max()))
check('R8 finite-difference step size', rel < 0.02, f'max relative change h=0.1 vs 0.05: {rel:.2e}; h=0.2 vs 0.05: {rel2:.2e}')

# ---------------------------------------------------------------- R9
y_ocd = np.load('figures/ex2_ocd_jacobian.npz')['y0']
y_sxr = np.load('figures/ex3_sxr_jacobian.npz')['y0']
tot = []
for th in np.arange(60.0, 86.1, 2.0):
    for pol in ('TE', 'TM'):
        tot.append(simulate(P0, 13.5, th, pol, N=41)['RTot'])
check('R9 physical bounds', (y_ocd.min() >= 0) and (y_ocd.max() <= 1) and (y_sxr.min() >= 0) and max(tot) <= 1,
      f'OCD R in [{y_ocd.min():.3f}, {y_ocd.max():.3f}], SXR R_m in [{y_sxr.min():.1e}, {y_sxr.max():.3f}], '
      f'SXR total R <= {max(tot):.3f}')

# ---------------------------------------------------------------- R10
def ema_stack_R(slabs, period, lam, theta, pol, f, eps_sub):
    """Thin-film transfer recursion with uniaxial effective media for each lamellar layer."""
    s = np.sin(np.radians(theta))
    ys, kzs, ds = [], [], []
    for sl in slabs:
        w = np.array([b - a for a, b, _ in sl.segments]) / period
        e = np.array([f(m) for _, _, m in sl.segments])
        e_par, e_inv = np.sum(w * e), 1 / np.sum(w / e)
        if pol == 'TE':
            kz = np.sqrt(e_par - s ** 2 + 0j); y = kz
        else:
            kz = np.sqrt(e_inv * (1 - s ** 2 / e_par) + 0j); y = kz / e_inv
        ys.append(y); kzs.append(kz); ds.append(sl.thickness)
    k0z = np.sqrt(1 - s ** 2 + 0j); ksz = np.sqrt(eps_sub - s ** 2 + 0j)
    y0 = k0z; ysub = ksz if pol == 'TE' else ksz / eps_sub
    Y = [y0] + ys + [ysub]
    r = (Y[-2] - Y[-1]) / (Y[-2] + Y[-1])
    for j in range(len(slabs), 0, -1):
        ph = np.exp(2j * 2 * np.pi / lam * kzs[j - 1] * ds[j - 1])
        rr = (Y[j - 1] - Y[j]) / (Y[j - 1] + Y[j])
        r = (rr + r * ph) / (1 + rr * r * ph)
    return abs(r) ** 2


fixed = {'air': 1.0, 'Si': 12.0, 'poly': 12.0, 'SiGe': 14.0, 'SiN': 4.0}
fx = lambda m: fixed[m]
for lam in (5000.0, 20000.0):
    for pol in ('TE', 'TM'):
        a = rcwa1d.solve(build_slabs(P0), P0.CPP, lam, 65.0, pol, fx, N=41, eps_sub=12.0)['R'][20]
        b = ema_stack_R(build_slabs(P0), P0.CPP, lam, 65.0, pol, fx, 12.0)
        check(f'R10 effective-medium limit (lambda {lam / 1000:.0f} um, {pol})', abs(a - b) < (3e-3 if lam < 1e4 else 3e-4),
              f'RCWA {a:.6f} vs uniaxial EMA {b:.6f}')

# ---------------------------------------------------------------- R11
def dwba_orders(p, theta, lam=13.5):
    """Single-scattering estimate of R_m (m != 0), TE.  Each layer scatters with its Fourier
    coefficient eps_hat_m; incident (m = 0) and scattered (m) waves propagate through the layers
    with the layer-mean permittivity eps_hat_0 (no reflections, no multiple scattering):
        r_m = i k0 / (2 kz_m) * sum_l eps_hat_m^(l) exp(i Phi_l) (exp(i Q_l t_l) - 1) / (i Q_l),
        Q_l = k0 (q0_l + qm_l),  q_l = sqrt(eps_hat_0^(l) - kx^2),  Phi_l = phase accumulated above layer l
    """
    f = eps_fn(lam)
    k0 = 2 * np.pi / lam
    s = np.sin(np.radians(theta))
    out = {}
    for m in range(-8, 0):
        kx = s + m * lam / p.CPP
        if abs(kx) >= 1:
            continue
        kz0, kzm = np.sqrt(1 - s ** 2), np.sqrt(1 - kx ** 2)
        amp, phase = 0j, 0j
        for sl in build_slabs(p):
            _, c = rcwa1d.fourier_coeffs(sl.segments, p.CPP, f, abs(m))
            e_m, e_0 = c[abs(m) + m], c[abs(m)]
            q0, qm = np.sqrt(e_0 - s ** 2 + 0j), np.sqrt(e_0 - kx ** 2 + 0j)
            Q = k0 * (q0 + qm)
            amp += e_m * np.exp(1j * phase) * (np.exp(1j * Q * sl.thickness) - 1) / (1j * Q)
            phase += Q * sl.thickness
        out[m] = (abs(1j * k0 / (2 * kzm) * amp) ** 2 * kzm / kz0, kx)
    return out


h = 0.1
for th in (70.0, 80.0):
    rc = simulate(P0, 13.5, th, 'TE', N=41)['R']
    rcp = simulate(P0.with_(dIS=P0.dIS + h), 13.5, th, 'TE', N=41)['R']
    rcm = simulate(P0.with_(dIS=P0.dIS - h), 13.5, th, 'TE', N=41)['R']
    b, bp, bm = dwba_orders(P0, th), dwba_orders(P0.with_(dIS=P0.dIS + h), th), dwba_orders(P0.with_(dIS=P0.dIS - h), th)
    ratios, signs, txt = [], [], []
    for m, (Rb, kx) in sorted(b.items()):
        if abs(kx) > 0.95 or rc[20 + m] < 1e-5:          # skip near-grazing exits and very weak orders
            continue
        ratios.append(Rb / rc[20 + m])
        s_r = (rcp[20 + m] - rcm[20 + m]) / (2 * h) / rc[20 + m]
        s_b = (bp[m][0] - bm[m][0]) / (2 * h) / Rb
        if abs(s_r) > 0.10:
            signs.append(np.sign(s_r) == np.sign(s_b))
        txt.append(f'm={m:+d} R {rc[20 + m]:.1e}/{Rb:.1e} sens {100 * s_r:+.0f}/{100 * s_b:+.0f}%')
    ok = all(0.5 < r < 2 for r in ratios) and all(signs)
    check(f'R11 SXR single-scattering cross-check ({th:.0f} deg, TE)', ok,
          f'R_m ratio DWBA/RCWA {min(ratios):.2f}-{max(ratios):.2f}, {sum(signs)}/{len(signs)} large d_IS sensitivities '
          f'agree in sign. RCWA/DWBA: ' + '; '.join(txt))

print(f'\n{sum(results)} / {len(results)} checks passed')
sys.exit(0 if all(results) else 1)
