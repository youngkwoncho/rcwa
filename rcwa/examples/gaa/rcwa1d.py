"""
Compact reference RCWA for 1D lamellar gratings (planar incidence, phi = 0).

It implements, line by line, the equations written out in examples/gaa/README.md,
so the calculation can be followed and checked.  The rcwa package Solver is used
as an independent cross-check (see ex1_validation.py).

Conventions
-----------
* time dependence exp(-i w t); permittivity eps = (n + i k)^2, k >= 0 is loss
* z points into the structure (downward), z' = k0 z, x' = k0 x
* Fourier basis: F(x) = sum_m F_m exp(i k0 kx_m x),  kx_m = n_I sin(theta) + m lambda / Lambda
* TE: F = E_y ;  TM: F = H_y (normalised, H~ = Z0 H)
* TM uses Li's inverse rule:  Omega^2 = [[1/eps]]^-1 (I - Kx [[eps]]^-1 Kx)
"""
import numpy as np

from gaa_geometry import Slab


def fourier_coeffs(segments, period, eps_of, n_max, inverse=False):
    """Exact Fourier coefficients c_h, h = -n_max..n_max, of eps(x) (or 1/eps) for a
    piecewise-constant profile:  c_h = (1/L) sum_s v_s * int_{x0}^{x1} exp(-i 2 pi h x / L) dx."""
    h = np.arange(-n_max, n_max + 1)
    c = np.zeros(h.size, complex)
    for x0, x1, mat in segments:
        v = eps_of(mat)
        if inverse:
            v = 1.0 / v
        with np.errstate(divide='ignore', invalid='ignore'):
            g = 2j * np.pi * h / period
            term = (np.exp(-g * x1) - np.exp(-g * x0)) / (-g * period)
        term[h == 0] = (x1 - x0) / period
        c += v * term
    return h, c


def toeplitz_matrix(segments, period, eps_of, N, inverse=False):
    """Convolution matrix  C[m, p] = c_{m-p},  m, p = -M..M,  N = 2M + 1."""
    M = (N - 1) // 2
    h, c = fourier_coeffs(segments, period, eps_of, 2 * M, inverse)
    idx = np.arange(-M, M + 1)
    return c[(idx[:, None] - idx[None, :]) + 2 * M]


def _branch(q2):
    """q = sqrt(q^2) on the physical branch for propagation along +z:
    Im q > 0 (decaying), and for (numerically) lossless propagating modes Re q > 0.
    A relative tolerance keeps round-off (e.g. Im q = -1e-17 on a propagating mode) from
    flipping a forward wave into a backward one."""
    q = np.sqrt(np.asarray(q2, dtype=complex))
    tol = 1e-10 * np.maximum(1.0, np.abs(q))
    lossless = np.abs(q.imag) <= tol
    flip = np.where(lossless, q.real < 0, q.imag < 0)
    q = np.where(flip, -q, q)
    q = np.where(lossless, q.real + 0j, q)        # drop round-off imaginary part
    return q


def layer_modes(segments, period, eps_of, Kx, pol, tm_rule='li'):
    """Eigen-modes of one periodic layer.  Returns W (field profile), V (tangential partner), q.
    tm_rule = 'li' (inverse rule, default) or 'laurent' (direct rule, as in rcwa.Solver)."""
    N = Kx.shape[0]
    E = toeplitz_matrix(segments, period, eps_of, N)
    if pol == 'TE':
        omega2 = E - Kx @ Kx
        lam, W = np.linalg.eig(omega2)
        q = _branch(lam)
        V = W * q[None, :]                                  # V = W Q
    elif tm_rule == 'laurent':
        omega2 = E @ (np.eye(N) - Kx @ np.linalg.solve(E, Kx))
        lam, W = np.linalg.eig(omega2)
        q = _branch(lam)
        V = np.linalg.solve(E, W) * q[None, :]              # V = [[eps]]^-1 W Q
    else:
        A = toeplitz_matrix(segments, period, eps_of, N, inverse=True)   # [[1/eps]]
        omega2 = np.linalg.solve(A, np.eye(N) - Kx @ np.linalg.solve(E, Kx))
        lam, W = np.linalg.eig(omega2)
        q = _branch(lam)
        V = A @ W * q[None, :]                               # V = [[1/eps]] W Q
    return W, V, q


def region_modes(eps_r, Kx, pol):
    """Homogeneous half-space: W = I, V = diag(kz) (TE) or diag(kz/eps) (TM)."""
    kz = _branch(eps_r - np.diag(Kx) ** 2)
    W = np.eye(Kx.shape[0], dtype=complex)
    V = np.diag(kz if pol == 'TE' else kz / eps_r)
    return W, V, kz


def interface_S(Wa, Va, Wb, Vb):
    """Interface a|b.  Continuity of F and G:  Wa(a+ + a-) = Wb(b+ + b-),  Va(a+ - a-) = Vb(b+ - b-).
    Returns S = [[S11, S12], [S21, S22]] mapping (a+, b-) -> (a-, b+)."""
    n = Wa.shape[0]
    M = np.block([[Wa, -Wb], [-Va, -Vb]])
    Nm = np.block([[-Wa, Wb], [-Va, -Vb]])
    S = np.linalg.solve(M, Nm)
    return S[:n, :n], S[:n, n:], S[n:, :n], S[n:, n:]


def propagation_S(q, k0d):
    P = np.diag(np.exp(1j * q * k0d))
    Z = np.zeros_like(P)
    return Z, P, P, Z


def redheffer(SA, SB):
    """Redheffer star product  SA * SB."""
    A11, A12, A21, A22 = SA
    B11, B12, B21, B22 = SB
    I = np.eye(A11.shape[0])
    D = np.linalg.inv(I - B11 @ A22)
    F = np.linalg.inv(I - A22 @ B11)
    return (A11 + A12 @ D @ B11 @ A21, A12 @ D @ B12,
            B21 @ F @ A21, B22 + B21 @ F @ A22 @ B12)


def solve(slabs, period, wavelength, theta_deg, pol, eps_of, N=41,
          eps_sup=1.0, eps_sub=None, tm_rule='li'):
    """Diffraction efficiencies of a stack of lamellar slabs.

    slabs   : list of Slab (top -> bottom)
    eps_of  : callable(material_name) -> complex permittivity at this wavelength
    Returns dict with orders m, kx, R[m], T[m], r[m], t[m], RTot, TTot.
    """
    if eps_sub is None:
        raise ValueError('eps_sub required')
    k0 = 2 * np.pi / wavelength
    M = (N - 1) // 2
    m = np.arange(-M, M + 1)
    n_sup = np.sqrt(eps_sup)
    kx = n_sup.real * np.sin(np.radians(theta_deg)) + m * wavelength / period
    Kx = np.diag(kx.astype(complex))

    W0, V0, kz0 = region_modes(eps_sup, Kx, pol)
    Ws, Vs, kzs = region_modes(eps_sub, Kx, pol)

    cache = {}
    S = None
    Wl, Vl = W0, V0
    for s in slabs:
        key = s.key()
        if key not in cache:
            cache[key] = layer_modes(s.segments, period, eps_of, Kx, pol, tm_rule)
        Wi, Vi, qi = cache[key]
        Sint = interface_S(Wl, Vl, Wi, Vi)
        S = Sint if S is None else redheffer(S, Sint)
        S = redheffer(S, propagation_S(qi, k0 * s.thickness))
        Wl, Vl = Wi, Vi
    Sint = interface_S(Wl, Vl, Ws, Vs)
    S = Sint if S is None else redheffer(S, Sint)

    inc = np.zeros(N, complex)
    inc[M] = 1.0
    r = S[0] @ inc
    t = S[2] @ inc
    if pol == 'TE':
        R = np.abs(r) ** 2 * kz0.real / kz0[M].real
        T = np.abs(t) ** 2 * kzs.real / kz0[M].real
    else:
        R = np.abs(r) ** 2 * (kz0 / eps_sup).real / (kz0[M] / eps_sup).real
        T = np.abs(t) ** 2 * (kzs / eps_sub).real / (kz0[M] / eps_sup).real
    out = dict(m=m, kx=kx, kz_sup=kz0, R=R, T=T, r=r, t=t, RTot=R.sum(), TTot=T.sum(),
               propagating=np.abs(kz0.imag) < 1e-12)
    return out

