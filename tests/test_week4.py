import numpy as np

from negf.buttiker import ProbeChain
from negf.constants import HBAR_EVS
from negf.devices import rtd
from negf.surrogate import PCARBF, make_dataset, sample


def test_spectral_batch_matches_single():
    d = rtd(0.12)
    E = np.linspace(0.005, 0.4, 40)
    A1, A2, T = d.spectral_batch(E)
    for i, e in enumerate(E):
        a1, a2, t = d.spectral(e)
        assert np.allclose(A1[i], a1, rtol=1e-8, atol=1e-14) and np.allclose(A2[i], a2, rtol=1e-8, atol=1e-14)
    assert np.allclose(T, d.transmission(E), rtol=1e-8, atol=1e-15)


def test_buttiker_probe_mean_free_path():
    m, a, g, E = 0.19, 0.25, 0.01, 0.05
    Ls = np.array([10.0, 20.0, 40.0])
    inv = []
    for L in Ls:
        c = ProbeChain(np.zeros(int(L / a) + 1), m, a, g)
        TL, TR, _ = c.T_eff(E)
        assert abs(TL - TR) < 1e-12              # 전류 보존
        inv.append(1 / TL)
    p = np.polyfit(Ls, inv, 1)
    k = np.arccos(1 - E / (2 * c.t)) / a
    v = 2 * c.t * a * np.sin(k * a) / HBAR_EVS
    assert abs((1 / p[0]) * g / (HBAR_EVS * v) - 2) < 0.01
    assert abs(p[1] - 1) < 0.01


def test_probes_off_gives_ballistic():
    c = ProbeChain(np.r_[np.zeros(10), np.full(8, 0.1), np.zeros(10)], 0.19, 0.25, 0.0)
    assert abs(c.T_eff(0.15)[0] - c.transmission(0.15)[0]) < 1e-12


def test_surrogate_reproduces_training_and_warm_start_same_answer():
    from negf.mosfet import DGMOSFET
    kw = dict(L_g=10.0, L_sd=8.0, dx=0.5, dy=0.25, n_energy=150)
    rng = np.random.default_rng(0)
    P = sample(12, rng)
    phis, its, _, conv = make_dataset(P, workers=1, **kw)
    assert conv.all()
    s = PCARBF(n_modes=8).fit(P, phis)
    assert np.abs(s.predict(P[:3]) - phis[:3]).max() < 1e-3          # 학습점: 주성분을 잘라서 정확히 0 은 아님 (1 mV 안)
    p = sample(1, rng)[0]
    dev = DGMOSFET(N_sd=p[2], **kw)
    ref = dev.solve(p[0], p[1], tol=1e-6)
    warm = dev.solve(p[0], p[1], phi0=s.predict(p)[0], tol=1e-6)
    assert np.abs(ref["phi"] - warm["phi"]).max() < 1e-4
