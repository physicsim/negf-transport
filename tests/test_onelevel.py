import numpy as np
from negf import onelevel as ol
from negf.constants import Q2_H, KT300


def test_transmission_bounded_and_unity_when_symmetric():
    E = np.linspace(-1, 1, 2001)
    assert ol.transmission(E, 0.0, 0.01, 0.01).max() <= 1 + 1e-12
    assert abs(ol.transmission(0.0, 0.0, 0.01, 0.01) - 1) < 1e-12
    # 비대칭이면 최대 4γ1γ2/γ²
    assert abs(ol.transmission(0.0, 0.0, 0.04, 0.01) - 4 * 0.04 * 0.01 / 0.05 ** 2) < 1e-12


def test_broadened_current_saturates_at_quantum_limit():
    V = 0.5
    lim = Q2_H * V
    I = [ol.current_broadened(0.0, g / 2, g / 2, V / 2, -V / 2, KT300) for g in (0.01, 0.1, 1.0, 10.0)]
    assert all(i <= lim * 1.0001 for i in I)
    assert I[-1] > 0.95 * lim
    # 넓어짐 없는 식은 γ 에 비례해 한계를 넘어감
    assert ol.current_sharp(0.0, 5.0, 5.0, V / 2, -V / 2, KT300) > 10 * lim


def test_sharp_and_broadened_agree_for_narrow_level():
    a = ol.current_sharp(0.0, 1e-4, 1e-4, 0.25, -0.25, KT300)
    b = ol.current_broadened(0.0, 1e-4, 1e-4, 0.25, -0.25, KT300, E=np.linspace(-0.05, 0.05, 400001))
    assert abs(a / b - 1) < 2e-3


def test_occupation_equilibrium_is_fermi_for_narrow_level():
    N = ol.occupation(0.05, 1e-4, 1e-4, 0.0, 0.0, KT300, E=np.linspace(-0.1, 0.2, 600001))
    assert abs(N - 1 / (1 + np.exp(0.05 / KT300))) < 2e-3


def test_scf_without_charging_matches_direct():
    I, eps, it = ol.scf_iv(0.6, 0.2, 0.005, 0.005, 0.0, KT300, U0=0.0)
    assert abs(eps - (0.2 - 0.3)) < 1e-12
    assert abs(I - ol.current_broadened(-0.1, 0.005, 0.005, 0.0, -0.6, KT300)) < 1e-15
