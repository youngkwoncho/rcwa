"""
Glue between the GAA geometry, the materials and the two solvers:

* `simulate(...)`      -> compact reference RCWA (rcwa1d.py, Li's rule for TM)
* `simulate_lib(...)`  -> the rcwa package Solver (Laurent's rule), used as a cross-check

Notes on the rcwa package (found while building these examples):
1. 1D gratings: the grating vector in kx_matrix was not divided by k0 (the 2D path was).
   Fixed in rcwa/harmonics.py; without it the diffraction orders are wrong unless lambda = 2*pi.
2. When the stack contains a periodic layer (RCWA mode), the package expects the n - ik loss
   convention for every layer *and* for the substrate, while a purely homogeneous stack (TMM
   mode) expects n + ik.  We therefore pass conj(eps) everywhere in simulate_lib();
   ex1_validation.py checks this against the analytic Airy / transfer-matrix result.
"""
import warnings

import numpy as np

import rcwa1d
from gaa_geometry import GAAParams, build_slabs, SUBSTRATE, SUPERSTRATE, PARAM_NAMES
from materials import eps as eps_mat


def eps_fn(wavelength):
    cache = {}

    def f(name):
        if name not in cache:
            cache[name] = eps_mat(name, wavelength)
        return cache[name]
    return f


def simulate(p: GAAParams, wavelength, theta_deg, pol, N=41):
    f = eps_fn(wavelength)
    return rcwa1d.solve(build_slabs(p), p.CPP, wavelength, theta_deg, pol, f, N=N,
                        eps_sup=f(SUPERSTRATE), eps_sub=f(SUBSTRATE))


def sample_profile(segments, period, f, nx):
    x = (np.arange(nx) + 0.5) / nx * period
    er = np.empty(nx, complex)
    for x0, x1, mat in segments:
        er[(x >= x0) & (x < x1)] = f(mat)
    return er


def simulate_lib(p: GAAParams, wavelength, theta_deg, pol, N=41, nx=2400):
    """Same structure through rcwa.Solver.  Returns R indexed by *our* order m (kx = s + m lam/L)."""
    from rcwa import Source, Layer, LayerStack, Crystal, Solver
    f = eps_fn(wavelength)
    layers = []
    for s in build_slabs(p):
        er = np.conj(sample_profile(s.segments, p.CPP, f, nx))        # library periodic-layer convention
        layers.append(Layer(crystal=Crystal([p.CPP, 0], er=er, ur=np.ones(nx)), thickness=s.thickness))
    inc = Layer(er=f(SUPERSTRATE))
    sub = Layer(er=np.conj(f(SUBSTRATE)))                              # same convention in periodic mode
    src = Source(wavelength=wavelength, theta=np.radians(theta_deg), phi=0,
                 pTEM=[1, 0] if pol == 'TE' else [0, 1], layer=inc)
    stack = LayerStack(*layers, incident_layer=inc, transmission_layer=sub)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        res = Solver(stack, src, N).solve()
    R_lib = np.array(res['R']).ravel()
    M = (N - 1) // 2
    m = np.arange(-M, M + 1)
    return dict(m=m, R=R_lib[::-1].real, RTot=float(np.real(res['RTot'])))  # library kx = s - m lam/L


def perturbed(p: GAAParams, name, delta):
    return p.with_(**{name: getattr(p, name) + delta})


def jacobian(signal_fn, p: GAAParams, names=PARAM_NAMES, h=0.1):
    """Central differences  J[:, j] = (y(p + h e_j) - y(p - h e_j)) / 2h  (h in nm)."""
    y0 = signal_fn(p)
    J = np.empty((y0.size, len(names)))
    for j, n in enumerate(names):
        J[:, j] = (signal_fn(perturbed(p, n, h)) - signal_fn(perturbed(p, n, -h))) / (2 * h)
    return y0, J


def fisher_summary(J, sigma, names=PARAM_NAMES):
    """Cramer-Rao bound for white Gaussian noise:  F = J^T diag(1/sigma^2) J,  Cov = F^-1."""
    Jw = J / sigma[:, None]
    F = Jw.T @ Jw
    cov = np.linalg.pinv(F)
    sd = np.sqrt(np.diag(cov))
    corr = cov / np.outer(sd, sd)
    return dict(F=F, cov=cov, sigma=dict(zip(names, sd)), corr=corr, cond=np.linalg.cond(F))
