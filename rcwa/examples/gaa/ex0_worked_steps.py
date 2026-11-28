"""
Example 0 - the RCWA calculation for the GAA target, step by step, with every
intermediate quantity printed.  The numbers are quoted in README.md section 5.

Case: lambda = 13.5 nm, theta = 70 deg, s-polarisation (TE), N = 11 harmonics
(small N so the matrices can be printed; ex1 shows N = 41 is converged).
"""
import numpy as np

import rcwa1d
from gaa_geometry import GAAParams, build_slabs
from gaa_sim import eps_fn

np.set_printoptions(precision=4, suppress=False, linewidth=110)
P = GAAParams()
LAM, TH, POL, N = 13.5, 70.0, 'TE', 11
M = (N - 1) // 2
f = eps_fn(LAM)

print('STEP 1  geometry -> layers (top to bottom)')
slabs = build_slabs(P)
for s in slabs:
    segs = ', '.join(f'[{a:5.1f},{b:5.1f}) {m}' for a, b, m in s.segments)
    print(f'   {s.name:18s} t = {s.thickness:5.1f} nm : {segs}')

print('\nSTEP 2  permittivities at 13.5 nm  (eps = n^2,  n = 1 - delta + i beta)')
for m in ('air', 'Si', 'SiGe', 'SiN', 'poly'):
    e = f(m)
    n = np.sqrt(e)
    print(f'   {m:5s} n = {n.real:.5f} + {n.imag:.5f}i   eps = {e.real:.5f} + {e.imag:.5f}i')

print('\nSTEP 3  in-plane wave vectors  kx_m = sin(theta) + m lambda/Lambda')
m = np.arange(-M, M + 1)
kx = np.sin(np.radians(TH)) + m * LAM / P.CPP
kz = rcwa1d._branch(1.0 - kx ** 2 + 0j)
print(f'   lambda/Lambda = {LAM / P.CPP:.5f},  sin(theta) = {np.sin(np.radians(TH)):.5f}')
for mi, a, b in zip(m, kx, kz):
    tag = 'propagating' if abs(b.imag) < 1e-12 else 'evanescent'
    ang = f'{np.degrees(np.arcsin(a)):6.2f} deg' if abs(a) <= 1 else ''
    print(f'   m = {mi:+d}: kx = {a:+.5f}  kz(air) = {b.real:.5f}{b.imag:+.5f}i  {tag:11s} {ang}')

print('\nSTEP 4  Fourier coefficients of eps(x) in the SiGe / inner-spacer layer')
sg = [s for s in slabs if s.name.startswith('SiGe')][0]
h, c = rcwa1d.fourier_coeffs(sg.segments, P.CPP, f, 4)
for hi, ci in zip(h, c):
    print(f'   eps_hat[{hi:+d}] = {ci.real:+.6f} {ci.imag:+.6f}i')
print('   check: eps_hat[0] = area-weighted mean =',
      f'{sum((b - a) * f(mm) for a, b, mm in sg.segments) / P.CPP:.6f}')

print('\nSTEP 5  Toeplitz (convolution) matrix  E[m,p] = eps_hat[m-p]  (centre 5 x 5 block)')
E = rcwa1d.toeplitz_matrix(sg.segments, P.CPP, f, N)
print(E[M - 2:M + 3, M - 2:M + 3])

print('\nSTEP 6  layer eigen-problem (TE):  Omega^2 = E - Kx^2,  q = sqrt(eig), Im q > 0')
Kx = np.diag(kx.astype(complex))
W, V, q = rcwa1d.layer_modes(sg.segments, P.CPP, f, Kx, 'TE')
order = np.argsort(-q.real)
print('   q (sorted by Re q):')
for qi in q[order]:
    print(f'      {qi.real:+.5f} {qi.imag:+.5f}i')
print('   compare effective-medium estimate for the m = 0 mode:  sqrt(eps_hat[0] - kx_0^2) =',
      np.round(np.sqrt(c[4] - kx[M] ** 2), 5))

print('\nSTEP 7  S-matrix cascade  S = S_int(air|L1) * P1 * S_int(L1|L2) * P2 * ... * S_int(L_last|Si)')
res = rcwa1d.solve(slabs, P.CPP, LAM, TH, POL, f, N=N, eps_sup=f('air'), eps_sub=f('Si'))
print('   reflected amplitudes r_m and efficiencies R_m = |r_m|^2 Re(kz_m)/Re(kz_0):')
for mi, r, R, pr in zip(res['m'], res['r'], res['R'], res['propagating']):
    if pr:
        print(f'      m = {mi:+d}: r = {r.real:+.5f}{r.imag:+.5f}i   R = {R:.4e}')
print(f'   total reflected R = {res["RTot"]:.5f}')
print('   note: with N = 11 the order m = -6 (kx = -0.748, propagating) lies outside the truncation;')
print('   N must always include every propagating order (ex1-ex4 use N = 41).')

print('\nSTEP 8  sensitivity by central difference  dR_m/d(d_IS) = [R(d_IS+h) - R(d_IS-h)] / 2h, h = 0.1 nm')
h = 0.1
rp = rcwa1d.solve(build_slabs(P.with_(dIS=P.dIS + h)), P.CPP, LAM, TH, POL, f, N=N, eps_sub=f('Si'))
rm = rcwa1d.solve(build_slabs(P.with_(dIS=P.dIS - h)), P.CPP, LAM, TH, POL, f, N=N, eps_sub=f('Si'))
for mi, a, b, R, pr in zip(res['m'], rp['R'], rm['R'], res['R'], res['propagating']):
    if pr:
        d = (a - b) / (2 * h)
        print(f'      m = {mi:+d}: dR/dd_IS = {d:+.3e} /nm   relative {100 * d / R:+6.1f} %/nm')
