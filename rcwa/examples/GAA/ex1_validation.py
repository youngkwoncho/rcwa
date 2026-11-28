"""
Example 1 - validation and convergence.

1. Uniform absorbing slab: reference RCWA and rcwa.Solver against the analytic Airy formula.
2. Lossless GAA-like grating: energy conservation R + T = 1.
3. GAA target: reference RCWA vs rcwa.Solver (optical and SXR).
4. Convergence of the specular / diffracted efficiencies with the number of harmonics N.
5. Figure: cross-section of the target + convergence curves.

Run from this folder:  python ex1_validation.py
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import rcwa1d
from gaa_geometry import GAAParams, Slab, build_slabs, plot_cross_section
from gaa_sim import simulate, simulate_lib

P0 = GAAParams()


def airy(eps_layer, d, lam, theta, pol, eps0=1.0, eps2=2.25):
    s = np.sqrt(eps0).real * np.sin(np.radians(theta))
    kz = lambda e: rcwa1d._branch(np.array([e - s ** 2]))[0]
    k0z, k1z, k2z = kz(eps0), kz(eps_layer), kz(eps2)
    a = (lambda k, e: k) if pol == 'TE' else (lambda k, e: k / e)
    y0, y1, y2 = a(k0z, eps0), a(k1z, eps_layer), a(k2z, eps2)
    r01, r12 = (y0 - y1) / (y0 + y1), (y1 - y2) / (y1 + y2)
    ph = np.exp(2j * 2 * np.pi / lam * k1z * d)
    r = (r01 + r12 * ph) / (1 + r01 * r12 * ph)
    return abs(r) ** 2


def check_uniform_slab():
    print('1) Uniform absorbing slab (n = 2 + 0.5i, d = 20 nm, lambda = 400 nm, theta = 30 deg)')
    e = (2 + 0.5j) ** 2
    slab = [Slab(20.0, [(0.0, 48.0, 'L')])]
    f = lambda m: e
    for pol in ('TE', 'TM'):
        ref = rcwa1d.solve(slab, 48.0, 400.0, 30.0, pol, f, N=11, eps_sub=2.25)['RTot']
        # library: periodic layer with conj(eps)  (see gaa_sim.py note 2)
        from rcwa import Source, Layer, LayerStack, Crystal, Solver
        lay = Layer(crystal=Crystal([48.0, 0], er=np.full(64, np.conj(e)), ur=np.ones(64)), thickness=20.0)
        src = Source(wavelength=400.0, theta=np.radians(30), phi=0, pTEM=[1, 0] if pol == 'TE' else [0, 1],
                     layer=Layer(n=1))
        lib = Solver(LayerStack(lay, incident_layer=Layer(n=1), transmission_layer=Layer(n=1.5)), src, 11).solve()['RTot']
        print(f'   {pol}: Airy {airy(e, 20, 400, 30, pol):.6f}   reference {ref:.6f}   rcwa.Solver {float(np.real(lib)):.6f}')


def check_energy():
    print('2) Energy conservation, lossless grating (all eps real), N = 41')
    f = lambda m: {'air': 1.0, 'Si': 12.0, 'poly': 12.0, 'SiGe': 16.0, 'SiN': 4.0}[m]
    for lam in (250.0, 600.0, 13.5):
        for pol in ('TE', 'TM'):
            r = rcwa1d.solve(build_slabs(P0), P0.CPP, lam, 65.0, pol, f, N=41, eps_sub=12.0)
            print(f'   lambda {lam:6.1f} nm {pol}: R + T = {r["RTot"] + r["TTot"]:.10f}')


def compare_with_library():
    print('3) GAA target: reference RCWA vs rcwa.Solver')
    print('   (TE: both use Laurent\'s rule -> identical.  TM: reference uses Li\'s inverse rule,')
    print('    rcwa.Solver uses Laurent\'s rule and converges slowly towards the same value.)')
    for lam, th in ((300.0, 65.0), (600.0, 65.0)):
        for pol in ('TE', 'TM'):
            row = []
            for N in (41, 81, 161):
                M = (N - 1) // 2
                row.append(f'N={N}: {simulate(P0, lam, th, pol, N=N)["R"][M]:.5f} / '
                           f'{simulate_lib(P0, lam, th, pol, N=N)["R"][M]:.5f}')
            print(f'   {lam:5.1f} nm {pol}  R0 reference / library   ' + '   '.join(row))
    for pol in ('TE', 'TM'):
        for N in (41, 81):
            a = simulate(P0, 13.5, 70.0, pol, N=N)
            b = simulate_lib(P0, 13.5, 70.0, pol, N=N)
            prop = a['propagating']
            rel = np.max(np.abs(a['R'][prop] - b['R'][prop]) / a['R'][prop])
            print(f'   SXR 13.5 nm {pol} N={N}: orders m = {[int(v) for v in a["m"][prop]]}, '
                  f'max relative difference {rel:.2e}')


def convergence(ax):
    Ns = [11, 21, 31, 41, 61, 81, 101, 121]
    print('4) Convergence of R0 with N (reference RCWA)')
    for lam, ls in ((250.0, '-'), (600.0, '--')):
        for pol, c in (('TE', 'C0'), ('TM', 'C3')):
            vals = np.array([simulate(P0, lam, 65.0, pol, N=n)['R'][(n - 1) // 2] for n in Ns])
            err = np.abs(vals - vals[-1]) / vals[-1]
            ax.semilogy(Ns[:-1], err[:-1], ls, color=c, marker='o', ms=3, label=f'{lam:.0f} nm {pol}')
            print(f'   {lam:.0f} nm {pol}: R0(N) =', ' '.join(f'{v:.5f}' for v in vals))
    vals = np.array([simulate(P0, 13.5, 70.0, 'TE', N=n)['R'] for n in Ns], dtype=object)
    r_m3 = np.array([v[(len(v) - 1) // 2 - 3] for v in vals])
    err = np.abs(r_m3 - r_m3[-1]) / r_m3[-1]
    ax.semilogy(Ns[:-1], err[:-1], ':', color='C2', marker='s', ms=3, label='13.5 nm TE, order m = -3')
    print('   13.5 nm TE order -3:', ' '.join(f'{v:.3e}' for v in r_m3))
    ax.set_xlabel('number of harmonics N')
    ax.set_ylabel('|R(N) - R(121)| / R(121)')
    ax.set_title('Convergence (theta = 65 deg optical, 70 deg SXR)')
    ax.grid(alpha=.3)
    ax.legend(fontsize=7)


if __name__ == '__main__':
    check_uniform_slab()
    check_energy()
    compare_with_library()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw=dict(width_ratios=[1.1, 1]))
    plot_cross_section(P0, a1)
    a1.set_title('GAA target after inner-spacer formation (2 x CPP)')
    convergence(a2)
    fig.tight_layout()
    fig.savefig('figures/ex1_structure_convergence.png', dpi=160)
    print('saved figures/ex1_structure_convergence.png')
