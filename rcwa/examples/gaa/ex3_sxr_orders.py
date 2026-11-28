"""
Example 3 - soft X-ray (13.5 nm) reflection scatterometry of the same GAA target.

With lambda = 13.5 nm and Lambda = CPP = 48 nm, lambda/Lambda = 0.281, so several reflected
orders propagate.  Order m propagates when |sin(theta) + m lambda/Lambda| < 1.
The data vector is the set of diffraction efficiencies R_m(theta) for s and p polarisation
over an angle scan (theta from the surface normal).

Outputs
  figures/ex3_sxr_orders.png       order map, d_IS sensitivity map, order spectrum at 80 deg
  figures/ex3_sxr_jacobian.npz     y0, J, sigma (used by ex4)
"""
import time

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, TwoSlopeNorm

from gaa_geometry import GAAParams, PARAM_NAMES, PARAM_LABELS
from gaa_sim import simulate, jacobian

P0 = GAAParams()
LAM = 13.5
THETAS = np.arange(60.0, 86.1, 2.0)
ORDERS = np.arange(-8, 1)              # m = -8 .. 0
N = 41
PHOTONS = 1e9                          # incident photons per angle and polarisation
BACKGROUND = 3.0                       # detector background, counts (1 sigma)


def orders_at(p, theta, pol):
    r = simulate(p, LAM, theta, pol, N=N)
    M = (N - 1) // 2
    R = r['R'][M + ORDERS].copy()
    R[~r['propagating'][M + ORDERS]] = 0.0
    return R


def signal_sxr(p):
    return np.concatenate([orders_at(p, th, pol) for pol in ('TE', 'TM') for th in THETAS])


def noise_sxr(y):
    """Poisson photon noise + background:  sigma_R = sqrt(N0 R + b^2) / N0."""
    return np.sqrt(PHOTONS * y + BACKGROUND ** 2) / PHOTONS


if __name__ == '__main__':
    t = time.time()
    y0, J = jacobian(signal_sxr, P0, h=0.1)
    valid = y0 > 0
    print(f'Jacobian: {valid.sum()} propagating-order data points x {J.shape[1]} parameters '
          f'in {time.time() - t:.1f} s')
    sig = noise_sxr(y0)
    np.savez('figures/ex3_sxr_jacobian.npz', y0=y0[valid], J=J[valid], sigma=sig[valid],
             names=PARAM_NAMES, thetas=THETAS, orders=ORDERS)

    nT, nO = THETAS.size, ORDERS.size
    Rte = y0[:nT * nO].reshape(nT, nO)
    j_is = PARAM_NAMES.index('dIS')
    rel = np.where(y0 > 0, J[:, j_is] / np.where(y0 > 0, y0, 1), np.nan)[:nT * nO].reshape(nT, nO)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    im = ax[0].imshow(np.where(Rte > 0, Rte, np.nan).T, origin='lower', aspect='auto', norm=LogNorm(1e-6, 1),
                      extent=[THETAS[0] - 1, THETAS[-1] + 1, ORDERS[0] - .5, ORDERS[-1] + .5], cmap='viridis')
    fig.colorbar(im, ax=ax[0], label='R_m (TE)')
    ax[0].set_title('Diffraction efficiency, s-pol, 13.5 nm')
    ax[0].set_xlabel('incidence angle from normal (deg)')
    ax[0].set_ylabel('order m')
    im = ax[1].imshow(100 * rel.T, origin='lower', aspect='auto', cmap='RdBu_r', norm=TwoSlopeNorm(0, -60, 60),
                      extent=[THETAS[0] - 1, THETAS[-1] + 1, ORDERS[0] - .5, ORDERS[-1] + .5])
    fig.colorbar(im, ax=ax[1], label='(1/R_m) dR_m/d d_IS  (% per nm)')
    ax[1].set_title('Relative sensitivity to inner-spacer depth d_IS')
    ax[1].set_xlabel('incidence angle from normal (deg)')
    ax[1].set_ylabel('order m')

    th = 80.0
    for d, c in ((4.0, 'C0'), (5.0, 'k'), (6.0, 'C3')):
        R = orders_at(P0.with_(dIS=d), th, 'TE')
        ax[2].semilogy(ORDERS[R > 0], R[R > 0], 'o-', color=c, label=f'd_IS = {d:.0f} nm')
    ax[2].set_title(f'Order spectrum at {th:.0f} deg (s-pol)')
    ax[2].set_xlabel('order m')
    ax[2].set_ylabel('R_m')
    ax[2].grid(alpha=.3)
    ax[2].legend()
    fig.tight_layout()
    fig.savefig('figures/ex3_sxr_orders.png', dpi=160)

    rms = np.sqrt(np.mean((J[valid] / sig[valid, None]) ** 2, axis=0))
    print('RMS noise-normalised sensitivity per nm:')
    for n, v in zip(PARAM_NAMES, rms):
        print(f'   {PARAM_LABELS[n]:32s} {v:8.2f}')
    print('saved figures/ex3_sxr_orders.png, figures/ex3_sxr_jacobian.npz')
