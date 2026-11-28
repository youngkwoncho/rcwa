"""
Example 2 - optical OCD: spectroscopic reflectance of the GAA target and its sensitivity
to each geometry parameter.

Measurement model: unpolarised broadband source, 65 deg incidence, s (TE) and p (TM)
reflectance R_s(lambda), R_p(lambda), 220-800 nm.  The pitch (48 nm) is far below lambda,
so only the specular order m = 0 propagates (zero-order / "sub-wavelength" grating).

Outputs
  figures/ex2_ocd_spectra.png     nominal spectra + dR/dp for every parameter
  figures/ex2_ocd_jacobian.npz    data vector y0, Jacobian J, noise sigma (used by ex4)
"""
import time

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from gaa_geometry import GAAParams, PARAM_NAMES, PARAM_LABELS
from gaa_sim import simulate, jacobian

P0 = GAAParams()
WL = np.arange(220.0, 800.1, 4.0)
THETA = 65.0
N = 61


def signal_ocd(p):
    """y = [R_s(lambda_1..K), R_p(lambda_1..K)]"""
    out = []
    for pol in ('TE', 'TM'):
        for lam in WL:
            out.append(simulate(p, lam, THETA, pol, N=N)['R'][(N - 1) // 2])
    return np.array(out)


def noise_ocd(y):
    """Reflectometer noise: 0.1 % relative + 1e-4 absolute (1 sigma), added in quadrature."""
    return np.sqrt((1e-3 * y) ** 2 + 1e-4 ** 2)


if __name__ == '__main__':
    t = time.time()
    y0, J = jacobian(signal_ocd, P0, h=0.1)
    print(f'Jacobian: {J.shape[0]} data points x {J.shape[1]} parameters in {time.time() - t:.1f} s')
    sig = noise_ocd(y0)
    np.savez('figures/ex2_ocd_jacobian.npz', y0=y0, J=J, sigma=sig, wl=WL, names=PARAM_NAMES)

    K = WL.size
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    ax[0].plot(WL, y0[:K], label='R_s (TE)')
    ax[0].plot(WL, y0[K:], label='R_p (TM)')
    ax[0].set_title('Nominal reflectance, 65 deg')
    ax[0].set_xlabel('wavelength (nm)')
    ax[0].set_ylabel('R')
    ax[0].legend()
    for j, n in enumerate(PARAM_NAMES):
        ax[1].plot(WL, J[:K, j], label=PARAM_LABELS[n])
        ax[2].plot(WL, J[K:, j], label=PARAM_LABELS[n])
    for a, title in ((ax[1], 'dR_s / dp  (per nm)'), (ax[2], 'dR_p / dp  (per nm)')):
        a.axhline(0, color='k', lw=.5)
        a.set_title(title)
        a.set_xlabel('wavelength (nm)')
    ax[2].legend(fontsize=7)
    for a in ax:
        a.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig('figures/ex2_ocd_spectra.png', dpi=160)

    rms = np.sqrt(np.mean((J / sig[:, None]) ** 2, axis=0))
    print('RMS noise-normalised sensitivity  sqrt(mean((dR/dp / sigma)^2))  per nm:')
    for n, v in zip(PARAM_NAMES, rms):
        print(f'   {PARAM_LABELS[n]:32s} {v:8.2f}')
    # Where does the information come from?  Compare with the optical penetration depth of Si.
    from materials import eps_optical
    print('\nSi penetration depth lambda/(4 pi k):')
    for lam in (250, 300, 340, 370, 400, 450, 500, 600, 800):
        k = np.sqrt(eps_optical('Si', lam)).imag
        print(f'   {lam:4d} nm: {lam / (4 * np.pi * k):8.1f} nm')
    print('Share of each parameter\'s Fisher information (sum over s and p) by wavelength:')
    w2 = (J / sig[:, None]) ** 2
    for j, n in enumerate(PARAM_NAMES):
        w = w2[:K, j] + w2[K:, j]
        c = np.cumsum(w) / w.sum()
        tm = w2[K:, j].sum() / w2[:, j].sum()
        print(f'   {PARAM_LABELS[n]:32s} median {WL[np.searchsorted(c, .5)]:.0f} nm, '
              f'below 350 nm {100 * w[WL < 350].sum() / w.sum():5.1f} %, from p (TM) {100 * tm:5.1f} %')
    print('saved figures/ex2_ocd_spectra.png, figures/ex2_ocd_jacobian.npz')
