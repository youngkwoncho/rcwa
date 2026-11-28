"""
Optical constants for the GAA examples.

Convention used everywhere in examples/GAA:  n = n' + i k  (k >= 0 is loss),
time dependence exp(-i w t), permittivity eps = n**2.

Two wavelength regimes are supported:

* Optical / UV (OCD, 210-830 nm): n,k come from the rcwa package database
  (refractiveindex.info data shipped in rcwa/nkData).
* Soft X-ray (SXR, 13.5 nm): computed from Henke atomic scattering factors f1, f2
  (CXRO tables) and bulk densities, see n_sxr().
"""
import warnings
from functools import lru_cache

import numpy as np

from rcwa import Material, Source

# ---------------------------------------------------------------- optical
_DB_NAME = {
    'Si': 'Si',        # crystalline Si sheets, sub-fin, substrate
    'poly': 'Si',      # dummy poly-Si gate: approximated by c-Si optics
    'Ge': 'Ge',
    'SiN': 'Si3N4',    # outer and inner spacer (SiN / SiOCN approximated as Si3N4)
    'SiO2': 'SiO2',
}
GE_FRACTION = 0.30     # Si(1-x)Ge(x) sacrificial layers


@lru_cache(maxsize=None)
def _db_material(db_name):
    src = Source(wavelength=0.5)
    return Material(db_name, source=src), src


def _db_n(db_name, wavelength_nm):
    mat, src = _db_material(db_name)
    src.wavelength = wavelength_nm * 1e-3          # database works in micrometres
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        n = complex(mat.n)
    return complex(n.real, abs(n.imag))             # force the n + ik convention


def eps_optical(name, wavelength_nm):
    """Relative permittivity of material `name` at `wavelength_nm` (n + ik convention)."""
    if name == 'air':
        return 1.0 + 0j
    if name == 'SiGe':
        # Linear interpolation of permittivity (virtual-crystal approximation).
        # Real SiGe has shifted E1/E2 critical points; good enough for a demo.
        x = GE_FRACTION
        return (1 - x) * _db_n('Si', wavelength_nm) ** 2 + x * _db_n('Ge', wavelength_nm) ** 2
    return _db_n(_DB_NAME[name], wavelength_nm) ** 2


# ---------------------------------------------------------------- soft X-ray
# n = 1 - delta + i beta from atomic scattering factors (Henke tables, CXRO):
#     delta = r_e lambda^2 / (2 pi) * sum_a n_a f1_a ,   beta = r_e lambda^2 / (2 pi) * sum_a n_a f2_a
# f1, f2 are linearly interpolated to 91.84 eV (13.5 nm) between the table rows
# 91.5391/91.5395 eV and 93.0197/93.0201 eV of henke.lbl.gov/optical_constants/sf/{si,ge,n,o}.nff.
# Note: Si f1 changes from 0.307 to 0.002 over those 1.5 eV (approach to the Si L2,3 edge at
# 99.8 eV), so delta_Si depends strongly on the exact photon energy.
R_E = 2.8179403262e-15          # classical electron radius, m
N_A = 6.02214076e23
_T = (91.84 - 91.5391) / (93.0197 - 91.5391)
_F = {  # element: (f1, f2) at 91.84 eV
    'Si': (0.307208 + _T * (0.00186679 - 0.307208), 0.444918 + _T * (0.456520 - 0.444918)),
    'Ge': (1.46219 + _T * (1.54154 - 1.46219), 8.85976 + _T * (9.02599 - 8.85976)),
    'N': (5.37913 + _T * (5.38740 - 5.37913), 1.60031 + _T * (1.57190 - 1.60031)),
    'O': (5.96588 + _T * (5.99646 - 5.96588), 2.77184 + _T * (2.73911 - 2.77184)),
}
# composition (atoms per formula unit), density g/cm^3, molar mass g/mol per formula unit
_SXR_COMPOUNDS = {
    'Si': ({'Si': 1}, 2.33, 28.0855),
    'poly': ({'Si': 1}, 2.33, 28.0855),
    'Ge': ({'Ge': 1}, 5.323, 72.630),
    'SiN': ({'Si': 3, 'N': 4}, 3.17, 140.28),       # LPCVD-like Si3N4; SiOCN spacers are lighter
    'SiO2': ({'Si': 1, 'O': 2}, 2.20, 60.084),
}
SXR_ENERGY_EV = 91.84


def n_sxr(name, wavelength_nm=13.5):
    if abs(wavelength_nm - 13.5) > 1e-6:
        raise ValueError('Only 13.5 nm (91.84 eV) scattering factors are included in this example.')
    if name == 'air':
        return 1.0 + 0j
    lam = wavelength_nm * 1e-9
    pref = R_E * lam ** 2 / (2 * np.pi)
    if name == 'SiGe':
        # Si(1-x)Ge(x): atom density by linear (Vegard-like) interpolation of the end members
        x = GE_FRACTION
        n_at = ((1 - x) * 2.33 / 28.0855 + x * 5.323 / 72.630) * N_A * 1e6      # atoms / m^3
        f1 = (1 - x) * _F['Si'][0] + x * _F['Ge'][0]
        f2 = (1 - x) * _F['Si'][1] + x * _F['Ge'][1]
        return 1 - pref * n_at * f1 + 1j * pref * n_at * f2
    comp, rho, M = _SXR_COMPOUNDS[name]
    n_fu = rho / M * N_A * 1e6                                                  # formula units / m^3
    f1 = sum(c * _F[el][0] for el, c in comp.items())
    f2 = sum(c * _F[el][1] for el, c in comp.items())
    return 1 - pref * n_fu * f1 + 1j * pref * n_fu * f2


def eps_sxr(name, wavelength_nm=13.5):
    return n_sxr(name, wavelength_nm) ** 2


def eps(name, wavelength_nm):
    """Dispatch on wavelength: < 100 nm uses the SXR table, otherwise the optical database."""
    return eps_sxr(name, wavelength_nm) if wavelength_nm < 100 else eps_optical(name, wavelength_nm)
