import numpy as np
import pytest

from negf.constants import HB2M0
from negf.mosfet import DGMOSFET, load_si_masses, si_valleys
from negf.rgf import Strip2D, lead_sigma_modes, rgf, rgf_general
from negf.sp3s import LATTICE_NM, VOGL, complex_kz, gamma_gap, hamiltonian, kappa_gap
from negf.tfet import TFET1D
from negf.twoband import TwoBand1D, kane_T_uniform, kappa_kane


def test_sp3s_gaas_gap_and_hermitian():
    P = VOGL["GaAs"]
    H = hamiltonian([0.1, 0.2, 0.3], P)
    assert np.allclose(H, H.conj().T)
    ev, ec = gamma_gap(P)
    assert abs((ec - ev) - 1.55) < 0.01


def test_complex_kz_contains_real_band_k():
    P = VOGL["GaAs"]
    w = np.linalg.eigvalsh(hamiltonian([0, 0, 0.2], P))
    k = complex_kz(w[4], P)
    real = k[np.abs(k.imag) < 1e-6].real
    assert np.min(np.abs(np.abs(real) - 0.2)) < 1e-6


def test_tb_kappa_close_to_two_band():
    P, a = VOGL["GaAs"], LATTICE_NM["GaAs"]
    ev, ec = gamma_gap(P)
    E = np.linspace(ev + 0.2, ec - 0.2, 7)
    kap = kappa_gap(E, P, a)
    m = 4 * HB2M0 * kap.max() ** 2 / (ec - ev)
    assert np.allclose(kap, kappa_kane(E, ec, ev, m), rtol=0.1)


def test_two_band_mass():
    d = TwoBand1D(np.zeros(3), 1.0, 0.05, 0.1)
    k, a = 0.05, 0.1
    H = np.diag([0.5 + 2 * d.w * (1 - np.cos(k * a)), -0.5 - 2 * d.w * (1 - np.cos(k * a))]).astype(complex)
    H[0, 1] = 2j * d.beta * np.sin(k * a); H[1, 0] = -H[0, 1]
    assert abs(HB2M0 * k * k / (np.linalg.eigvalsh(H)[1] - 0.5) / 0.05 - 1) < 0.01


def _uniform_field_T(f):
    m, Eg, a, Dl, F = 0.05, 1.0, 0.2, 1.2, 0.1
    Ld = (Eg + Dl) / F
    x = np.arange(int(round((20 + Ld) / a)) + 1) * a
    U = -F * np.clip(x - 10, 0, Ld)
    T = TwoBand1D(U, Eg, m, a, f_wilson=f).transmission(-Eg / 2 - Dl / 2)[0]
    return T / kane_T_uniform(F, Eg, m)


def test_btbt_matches_kane_with_wilson_term():
    assert 0.8 < _uniform_field_T(0.05) < 1.2


def test_fermion_doubling_without_wilson_term():
    assert 1.6 < _uniform_field_T(0.0) < 2.4


def test_rgf_general_reduces_to_scalar_coupling():
    rng = np.random.default_rng(5)
    s = Strip2D(rng.uniform(0, 0.1, (8, 4)), 0.067, 0.5)
    e = s.mode_energies()[0] + 0.3
    Hd = [s.slice_H(i) for i in range(s.N)]
    sL, sR = lead_sigma_modes(e, Hd[0], s.t), lead_sigma_modes(e, Hd[-1], s.t)
    a = rgf(e, Hd, s.t, sL, sR, True)
    b = rgf_general(e, Hd, -s.t * np.eye(4), sL, sR, True)
    assert abs(a[0] - b[0]) < 1e-12 and np.allclose(a[1], b[1]) and np.allclose(a[2], b[2])


def test_two_band_current_conserved():
    t = TFET1D(0.74, 0.041, L_g=8.0, L_sd=3.0)
    dev = TwoBand1D(t.profile(0.5, 0.3), 0.74, 0.041, 0.2)
    j = dev.bond_current(-0.1, 1.0, 0.0)
    assert (j.max() - j.min()) / abs(j).max() < 1e-10
    assert abs(j[0] - dev.transmission(-0.1)[0]) < 1e-10


def test_tfet_beats_60mv_per_decade():
    t = TFET1D(1.55, 0.0996)
    I = np.array([t.current(vg, 0.3, nE=300)[0] for vg in (0.15, 0.2, 0.25)])
    ss = 0.05 / np.log10(I[1:] / I[:-1]) * 1e3
    assert ss.min() < 59.5


def test_masses_fallback_and_valley_list():
    M = load_si_masses("/nonexistent.json")
    assert M["m_l"] == 0.916 and len(si_valleys()) == 3


def test_six_valleys_thin_body_close_to_two():
    kw = dict(L_g=10.0, L_sd=8.0, dx=0.5, dy=0.25, n_energy=150)
    d2 = DGMOSFET(**kw); i2 = d2.current(d2.solve(0.5, 0.5)["phi"], 0.5)
    d6 = DGMOSFET(valleys=si_valleys(), **kw); i6 = d6.current(d6.solve(0.5, 0.5)["phi"], 0.5)
    assert abs(i6 / i2 - 1) < 0.03
