import numpy as np
from negf.chain import Device1D
from negf.constants import KT300, fermi
from negf.devices import rtd
from negf.transport import density, electron_density, sqrt_grid


def exact_uniform_density(t, a, mu, kT):
    k = np.linspace(-np.pi / a, np.pi / a, 200001)
    return np.trapezoid(fermi(2 * t * (1 - np.cos(k * a)), mu, kT), k) / np.pi


def test_uniform_chain_density_exact_with_sqrt_grid():
    d = Device1D(np.zeros(20), 0.067, 0.25)
    E, w = sqrt_grid(0, 0.05 + 25 * KT300, 200)
    f = fermi(E, 0.05, KT300)
    n = electron_density(d, E, f, f, w)
    assert np.allclose(n, exact_uniform_density(d.t, d.a, 0.05, KT300), rtol=1e-8)


def test_density_helper_equilibrium_matches():
    d = Device1D(np.zeros(20), 0.067, 0.25)
    n = density(d, 0.05, 0.05, KT300, n=200)
    assert np.allclose(n, exact_uniform_density(d.t, d.a, 0.05, KT300), rtol=1e-8)


def test_bond_current_conserved_and_equals_landauer():
    d = rtd(0.12)
    for e in (0.01, 0.03, 0.2):
        j = d.bond_current(e, 1.0, 0.3)
        T = d.transmission(e)[0]
        assert np.allclose(j, T * 0.7, rtol=1e-9, atol=1e-14)


def test_no_current_in_equilibrium():
    d = rtd(0.0)
    for e in (0.05, 0.0885):          # 공명에서도 반올림 오차 수준
        assert np.abs(d.bond_current(e, 0.4, 0.4)).max() < 1e-11
