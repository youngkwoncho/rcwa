"""
Example 4 - measurement capability: Fisher information / Cramer-Rao bound for
optical OCD (ex2), SXR scatterometry (ex3) and the hybrid of both.

    F    = J^T Sigma^-1 J          (Sigma = diag(sigma_i^2), independent Gaussian noise)
    Cov  = F^-1                    (best achievable covariance of an unbiased estimator)
    sd_j = sqrt(Cov_jj),  rho_jk = Cov_jk / (sd_j sd_k)

Scenario A: all seven parameters float.
Scenario B: feed-forward - L_g, W_sp, H_g are known from an earlier step (fixed),
            only d_IS, T_Si, T_SiGe, D_rec float.

Run ex2_ocd_spectra.py and ex3_sxr_orders.py first (they write the Jacobians).
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from gaa_geometry import PARAM_NAMES, PARAM_LABELS
from gaa_sim import fisher_summary

ocd = np.load('figures/ex2_ocd_jacobian.npz')
sxr = np.load('figures/ex3_sxr_jacobian.npz')
techs = {
    'OCD (220-800 nm, s+p)': (ocd['J'], ocd['sigma']),
    'SXR (13.5 nm, 14 angles x orders)': (sxr['J'], sxr['sigma']),
    'Hybrid OCD + SXR': (np.vstack([ocd['J'], sxr['J']]), np.concatenate([ocd['sigma'], sxr['sigma']])),
}

scenarios = {'A: all 7 float': PARAM_NAMES,
             'B: Lg, Wsp, Hg fed forward': ['dIS', 'Tsi', 'Tsg', 'Drec']}

results = {}
for sname, free in scenarios.items():
    idx = [PARAM_NAMES.index(n) for n in free]
    print(f'\n=== Scenario {sname} ===')
    print(f'{"parameter":34s}' + ''.join(f'{t.split(" (")[0]:>12s}' for t in techs))
    res = {t: fisher_summary(J[:, idx], s, free) for t, (J, s) in techs.items()}
    results[sname] = res
    for n in free:
        print(f'{PARAM_LABELS[n]:34s}' + ''.join(f'{res[t]["sigma"][n] * 1000:10.1f} pm' for t in techs))
    print(f'{"condition number of F":34s}' + ''.join(f'{res[t]["cond"]:12.1e}' for t in techs))

# ---- correlation of d_IS with the other parameters (scenario A)
resA = results['A: all 7 float']
k = PARAM_NAMES.index('dIS')
print('\nCorrelation of d_IS with other parameters (scenario A):')
print(f'{"":34s}' + ''.join(f'{t.split(" (")[0]:>12s}' for t in techs))
for j, n in enumerate(PARAM_NAMES):
    if j == k:
        continue
    print(f'{PARAM_LABELS[n]:34s}' + ''.join(f'{resA[t]["corr"][k, j]:12.3f}' for t in techs))

# ---- why the correlations arise: alignment of the noise-weighted Jacobian columns
# For two parameters alone, rho = -cos(angle between their noise-weighted sensitivity vectors):
# same-direction effects (cos > 0) can cancel when one goes up and the other goes down (rho < 0).
print('\nNoise-weighted cosine between Jacobian columns (two-parameter correlation would be -cos):')
for t, (J, s) in list(techs.items())[:2]:
    Jw = J / s[:, None]
    nrm = np.linalg.norm(Jw, axis=0)
    C = Jw.T @ Jw / np.outer(nrm, nrm)
    pairs = [('dIS', 'Drec'), ('Lg', 'Wsp'), ('Tsi', 'Tsg'), ('Tsi', 'Hg')]
    print(f'  {t.split(" (")[0]:4s}: ' + '   '.join(
        f'{a}-{b} {C[PARAM_NAMES.index(a), PARAM_NAMES.index(b)]:+.3f}' for a, b in pairs))

# ---- how much the correlations cost: full bound / bound if all other parameters were known
print('\nInflation of the 1-sigma bound by correlations (scenario A sigma / single-parameter sigma):')
for t, (J, s) in list(techs.items())[:2]:
    single = 1 / np.linalg.norm(J / s[:, None], axis=0)
    full = np.array([resA[t]['sigma'][n] for n in PARAM_NAMES])
    print(f'  {t.split(" (")[0]:4s}: ' + '  '.join(f'{n} {f / s1:4.1f}x' for n, f, s1 in zip(PARAM_NAMES, full, single)))

# ---- figure
fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
w = 0.27
x = np.arange(len(PARAM_NAMES))
for i, t in enumerate(techs):
    ax[0].bar(x + (i - 1) * w, [resA[t]['sigma'][n] * 1000 for n in PARAM_NAMES], w, label=t.split(' (')[0])
ax[0].set_yscale('log')
ax[0].set_xticks(x, PARAM_NAMES)
ax[0].set_ylabel('1-sigma Cramer-Rao bound (pm)')
ax[0].set_title('Scenario A: all parameters float')
ax[0].legend()
ax[0].grid(axis='y', alpha=.3)
for a, t in zip(ax[1:], list(techs)[:2]):
    im = a.imshow(resA[t]['corr'], cmap='RdBu_r', vmin=-1, vmax=1)
    a.set_xticks(x, PARAM_NAMES, rotation=45)
    a.set_yticks(x, PARAM_NAMES)
    for (i, j), v in np.ndenumerate(resA[t]['corr']):
        a.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=6.5, color='w' if abs(v) > .6 else 'k')
    a.set_title(f'Parameter correlation: {t.split(" (")[0]}')
fig.colorbar(im, ax=ax[1:], shrink=.8)
fig.savefig('figures/ex4_fisher.png', dpi=160, bbox_inches='tight')
print('\nsaved figures/ex4_fisher.png')
