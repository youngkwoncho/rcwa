import pytest
import numpy as np
from rcwa import Results
from numpy.testing import assert_allclose, assert_equal
from rcwa.examples.bragg_mirror import solve_system as solve_bragg
from rcwa.examples.diffraction_grating_1D import solve_system as solve_rectangular_1d
from rcwa.examples.diffraction_grating_triangular_1D import solve_system as solve_triangular_1d
from rcwa.examples.si_dispersive import solve_system as solve_si_dispersive
from rcwa.examples.SiO2_dispersive import solve_system as solve_siO2_dispersive
from rcwa.examples.si_ellipsometry import solve_system as solve_si_ellipsometry
from rcwa.examples.thin_film_dispersive import solve_system as solve_thin_film_dispersive
from rcwa.examples.triangular_photonic_crystal_2D import solve_system as solve_triangular_photonic_crystal
from rcwa.examples.grating_sweep import solve_system as solve_grating_sweep
from rcwa.examples.wavelength_angle_sweep import solve_system as wavelength_angle_sweep


@pytest.mark.example
def test_bragg_mirror():
    results = solve_bragg()
    assert isinstance(results, Results)
    assert 'wavelength' in results.keys()
    assert 'RTot' in results.keys()
    assert 'TTot' in results.keys()
    assert len(results['wavelength']) == 321
    RTot_desired_subset = np.array([
        0.3196300529185759, 0.2914974105926992, 0.22330554235257308,
        0.13178599256399812, 0.054328653032396854, 0.03580068889990351])
    RTot_actual_subset = results['RTot'][0:len(RTot_desired_subset)]
    assert_allclose(RTot_actual_subset, RTot_desired_subset, atol=1e-7)


@pytest.mark.example
def test_rectangular_1d():
    results = solve_rectangular_1d()
    assert 'rx' in results.keys()
    rx_actual =  results['rx']
    # Regenerated after normalising the 1D grating vector by k0 (harmonics._k_matrix_1D);
    # the previous values were produced with kx_m = sin(theta) - m * 2*pi/period.
    rx_desired = np.array([-0.02239428-0.00420408j, -0.04144167+0.00170105j,
       -0.03525675+0.04259306j, -0.00038315+0.05943404j,
        0.04831287+0.04024981j,  0.00445759-0.09605691j,
        0.02906651-0.00953808j,  0.01218353-0.01596831j,
        0.00086513-0.00908458j,  0.00429559+0.00189919j,
        0.01984278+0.0006243j ])
    assert_allclose(rx_actual, rx_desired, atol=1e-7)


@pytest.mark.example
def test_triangular_1d():
    results = solve_triangular_1d()
    assert 'rx' in results.keys()
    rx_actual = results['rx']
    # Regenerated after the 1D k0-normalisation fix (see test_rectangular_1d).
    rx_desired = np.array([
        -0.00268827+0.00410866j, -0.00058428+0.00539325j,  0.00290652+0.00880478j,
         0.00901383+0.01587285j,  0.01676314+0.02147623j, -0.01840037-0.01054236j,
        -0.09748871-0.06243857j,  0.08565939-0.02159362j,  0.02062021-0.06137545j,
        -0.00076038-0.00919826j, -0.00115329+0.00784054j])
    assert_allclose(rx_actual, rx_desired, atol=1e-7)


@pytest.mark.example
def test_solve_si_dispersive():
    results = solve_si_dispersive()
    assert 'wavelength' in results.keys()

    wavelengths_subset_desired = np.array([0.25 , 0.251, 0.252, 0.253, 0.254, 0.255, 0.256, 0.257, 0.258])
    wavelengths_subset_actual = results['wavelength'][0:len(wavelengths_subset_desired)]
    assert_equal(wavelengths_subset_actual, wavelengths_subset_desired)


@pytest.mark.example
def test_solve_si_ellipsometry():
    with pytest.warns(Warning):
        fig, ax = solve_si_ellipsometry()
        assert fig is not None
        assert ax is not None


@pytest.mark.example
def test_solve_siO2_dispersive():
    results = solve_siO2_dispersive()
    assert 'wavelength' in results.keys()

    wavelengths_subset_desired = np.array([0.25 , 0.251, 0.252, 0.253, 0.254, 0.255, 0.256, 0.257, 0.258])
    wavelengths_subset_actual = results['wavelength'][0:len(wavelengths_subset_desired)]
    assert_equal(wavelengths_subset_actual, wavelengths_subset_desired)


@pytest.mark.example
def test_solve_thin_film_dispersive():
    with pytest.warns(Warning):
        results = solve_thin_film_dispersive()
        assert 'wavelength' in results.keys()

        wavelengths_subset_desired = np.array([0.25 , 0.251, 0.252, 0.253, 0.254, 0.255, 0.256, 0.257, 0.258])
        wavelengths_subset_actual = results['wavelength'][0:len(wavelengths_subset_desired)]
        assert_equal(wavelengths_subset_actual, wavelengths_subset_desired)


@pytest.mark.example
def test_solve_triangular_pc():
    results = solve_triangular_photonic_crystal()
    for x in ['conservation', 'rx', 'RTot']:
        assert x in results.keys()
    rx_desired = np.array([ 0.0194899 +0.01175673j, -0.05570714+0.03010019j,
       -0.03797483-0.03124727j, -0.03920141+0.01425774j,
        0.20357306-0.00134404j, -0.01196725-0.02682893j,
       -0.00221492-0.00226153j, -0.0298306 -0.00790429j,
        0.0283686 +0.01849218j])

    assert_allclose(results['conservation'], 1)
    assert_allclose(results['RTot'], 0.15593548090823117)
    assert_allclose(results['TTot'], 0.844064519091769)
    assert_allclose(results['rx'], rx_desired, atol=1e-8, rtol=1e-5)


@pytest.mark.example
def test_grating_sweep():
    results = solve_grating_sweep()
    assert 'thickness' in results.keys()
    assert len(np.unique(results['RTot'])) == len(results['thickness'])


@pytest.mark.example
def test_wavelength_angle():
    results = wavelength_angle_sweep()
    assert 'theta' in results.keys()
    assert 'wavelength' in results.keys()
    assert len(np.unique(results['RTot'])) == len(results['theta'])

