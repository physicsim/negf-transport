import numpy as np
from negf.chain import Device1D, lead_self_energy, ka_of
from negf.constants import HBAR_EVS


def test_self_energy_is_minus_t_exp_ika_inside_band():
    t = 1.0
    E = np.linspace(0.01, 3.99, 50)
    ka = ka_of(E, 0.0, t)
    assert np.allclose(lead_self_energy(E, 0.0, t), -t * np.exp(1j * ka), atol=1e-12)


def test_self_energy_decays_outside_band():
    s = lead_self_energy(np.array([-0.5, 4.5]), 0.0, 1.0)
    assert np.all(np.abs(s.imag) < 1e-15) and np.all(np.abs(s) < 1.0)


def test_broadening_equals_hbar_v_over_a():
    m, a = 0.067, 0.2
    d = Device1D(np.zeros(5), m, a)
    E = np.linspace(0.01, 0.5, 20)
    ka = ka_of(E, 0.0, d.t)
    v = 2 * d.t * a * np.sin(ka) / HBAR_EVS      # dE/ħdk [nm/s]
    Gam = -2 * lead_self_energy(E, 0.0, d.t).imag
    assert np.allclose(Gam, HBAR_EVS * v / a, rtol=1e-12)


def test_perfect_chain_transmits_fully_inside_band_only():
    d = Device1D(np.zeros(40), 0.067, 0.2)
    E_in = np.linspace(0.001, 4 * d.t - 0.001, 30)
    assert np.allclose(d.transmission(E_in), 1.0, atol=1e-10)
    assert np.allclose(d.transmission(np.array([-0.05, 4 * d.t + 0.05])), 0.0, atol=1e-12)


def test_unitarity_random_potential():
    rng = np.random.default_rng(0)
    d = Device1D(np.r_[0, rng.uniform(0, 0.3, 60), 0], 0.067, 0.2)
    E = np.linspace(0.01, 0.6, 40)
    assert np.allclose(d.transmission(E) + d.reflection(E), 1.0, atol=1e-10)


def test_banded_columns_match_dense_inverse():
    rng = np.random.default_rng(1)
    d = Device1D(rng.uniform(0, 0.2, 25), 0.067, 0.25)
    e = 0.13
    s1, s2 = d.sigmas(e)
    M = (e * np.eye(d.N) - d.hamiltonian()).astype(complex)
    M[0, 0] -= s1
    M[-1, -1] -= s2
    G = np.linalg.inv(M)
    g1, gN, _, _ = d.columns(e)
    assert np.allclose(g1, G[:, 0]) and np.allclose(gN, G[:, -1])
    A = 1j * (G - G.conj().T)
    A1, A2, _ = d.spectral(e)
    assert np.allclose(np.diag(A).real, A1 + A2, atol=1e-12)
