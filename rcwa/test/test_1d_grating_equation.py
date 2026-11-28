"""
Regression tests for 1D gratings at a wavelength different from 2*pi.

Before the fix in harmonics._k_matrix_1D the grating vector was not normalised by k0,
so kx_m = sin(theta) - m * 2*pi/period instead of sin(theta) - m * lambda/period.
"""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from rcwa import Source, Layer, LayerStack, Solver, Crystal, RectangularGrating
from rcwa.harmonics import kx_matrix


def test_kx_matrix_1d_follows_grating_equation():
    wavelength, period, theta, N = 0.5, 2.0, np.radians(30), 7
    source = Source(wavelength=wavelength, theta=theta, phi=0, layer=Layer(n=1))
    crystal = Crystal([period, 0], er=np.ones(10), ur=np.ones(10))
    kx = np.diag(kx_matrix(source, crystal, N)).real
    m = np.arange(-(N // 2), N // 2 + 1)
    assert_allclose(kx, np.sin(theta) - m * wavelength / period, atol=1e-12)


@pytest.mark.parametrize('wavelength', [0.45, 3.0])
def test_number_of_propagating_orders(wavelength):
    period = 2.0
    source = Source(wavelength=wavelength, theta=0, phi=0, pTEM=[1, 0], layer=Layer(n=1))
    grating = RectangularGrating(period=period, thickness=0.5, n=2, n_void=1, nx=200)
    results = Solver(LayerStack(grating, incident_layer=Layer(n=1), transmission_layer=Layer(n=1)),
                     source, 21).solve()
    n_reflected = np.count_nonzero(np.array(results['R']).ravel() > 1e-12)
    # |m| lambda / period < 1  ->  0.45: m = -4..4 (9 orders);  3.0: only m = 0
    # (0.5 would put m = +-4 exactly at grazing, a Rayleigh anomaly where the method is singular)
    assert n_reflected == (9 if wavelength == 0.45 else 1)
    assert_allclose(results['RTot'] + results['TTot'], 1, atol=1e-10)


def test_te_efficiencies_match_independent_reference():
    """Reference values from an independent lamellar-grating RCWA with exact Fourier
    coefficients (examples/GAA/rcwa1d.py), N = 11, TE, theta = 60 deg."""
    source = Source(wavelength=0.5, theta=np.radians(60), phi=0, pTEM=[1, 0], layer=Layer(n=1))
    grating = RectangularGrating(period=2, thickness=0.5, n=4, n_void=1, nx=4000)
    results = Solver(LayerStack(grating, incident_layer=Layer(n=1), transmission_layer=Layer(er=9)),
                     source, 11).solve()
    R = np.array(results['R']).ravel()[::-1]          # library order index runs opposite to m
    R_reference = np.array([0.001372, 0.002497, 0.004517, 0.005122, 0.004271, 0.503974, 0, 0, 0, 0, 0])
    assert_allclose(R, R_reference, atol=1e-5)
