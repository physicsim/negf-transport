import numpy as np
from negf.mixing import AndersonMixer
from negf.scf1d import Wire1D

W = Wire1D(L_s=6.0, L_ch=8.0, L_d=6.0, a=0.25, n_energy=300)


def test_neutral_contact_potential():
    assert abs(W._n1d_uniform(-W.phi_S) / (W.ND[0] * W.area) - 1) < 1e-6


def test_equilibrium_converges_fast_with_fermi_predictor():
    r = W.solve(VD=0.0)
    assert r["converged"] and r["iterations"] <= 10
    assert W.current(r["phi"], 0.0) == 0.0
    # 양 끝 전기장 0 (노이만) 이고 게이트가 없으면 가우스 법칙: 소자 전체 전하 = 0
    w = np.ones(W.N); w[0] = w[-1] = 0.5
    q = (w * (W.ND - r["n"])).sum()
    assert abs(q) < 1e-3 * (w * W.ND).sum()


def test_boltzmann_predictor_is_slower():
    a = W.solve(VD=0.0, predictor="fermi")["iterations"]
    b = W.solve(VD=0.0, predictor="boltzmann", max_iter=60)["iterations"]
    assert b > 4 * a


def test_poisson_residual_zero_at_solution():
    r = W.solve(VD=0.2, mixer=AndersonMixer(1.0, 5, restart=1.5), tol=1e-7)
    assert r["converged"]
    phi, n = r["phi"], r["n"]
    lap = (phi[2:] - 2 * phi[1:-1] + phi[:-2]) / W.a ** 2
    res = lap + 18.0951 / W.eps * (W.ND[1:-1] - n[1:-1])
    assert np.abs(res).max() < 1e-3 * np.abs(lap).max()
