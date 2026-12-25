import numpy as np
from negf.chain import Device1D
from negf.modes import mode_space_T, qpc_potential, subbands_1d, infinite_well
from negf.rgf import Strip2D, lead_sigma_modes, sancho_rubio

m, a = 0.067, 0.5
rng = np.random.default_rng(3)


def test_rgf_matches_dense():
    s = Strip2D(rng.uniform(0, 0.1, (10, 6)), m, a)
    e0 = s.mode_energies()[0]
    for e in (e0 + 0.05, e0 + 0.5):
        assert abs(s.transmission(e)[0] - s.dense_transmission(e)) < 1e-10


def test_single_row_strip_equals_1d():
    U = rng.uniform(0, 0.1, 25)
    s = Strip2D(U[:, None], m, a)
    d = Device1D(U + 2 * s.t, m, a)
    for e in 2 * s.t + np.array([0.02, 0.2]):
        assert abs(s.transmission(e)[0] - d.transmission(e)[0]) < 1e-10


def test_uniform_strip_counts_modes():
    s = Strip2D(np.zeros((20, 39)), m, a)
    Em = s.mode_energies()
    E = np.linspace(0.001, 0.3, 25)
    assert np.allclose(s.transmission(E), (Em[None, :] < E[:, None]).sum(1), atol=1e-9)


def test_sancho_rubio_matches_mode_decomposition():
    s = Strip2D(rng.uniform(0, 0.1, (4, 5)), m, a)
    H00 = s.slice_H(0)
    e = s.mode_energies()[0] + 0.3
    assert np.abs(s.t ** 2 * sancho_rubio(e, H00, -s.t * np.eye(5)) - lead_sigma_modes(e, H00, s.t)).max() < 1e-6


def test_density_sum_rule_rgf():
    """A1 + A2 대각 = 직접 역행렬의 i(G - G†) 대각."""
    s = Strip2D(rng.uniform(0, 0.1, (6, 4)), m, a)
    e = s.mode_energies()[0] + 0.2
    T, A1, A2 = s.solve(e, need_density=True)
    N, M, t = s.N, s.M, s.t
    H = np.zeros((N * M, N * M))
    for i in range(N):
        H[i*M:(i+1)*M, i*M:(i+1)*M] = s.slice_H(i)
        if i < N - 1:
            H[i*M:(i+1)*M, (i+1)*M:(i+2)*M] = H[(i+1)*M:(i+2)*M, i*M:(i+1)*M] = -t * np.eye(M)
    S = np.zeros((N * M, N * M), complex)
    S[:M, :M] = lead_sigma_modes(e, s.slice_H(0), t)
    S[-M:, -M:] = lead_sigma_modes(e, s.slice_H(N - 1), t)
    G = np.linalg.inv(e * np.eye(N * M) - H - S)
    A = np.diag(1j * (G - G.conj().T)).real.reshape(N, M)
    assert np.allclose(A1 + A2, A, atol=1e-10)


def test_subbands_hard_wall():
    E, p = subbands_1d(np.zeros(199), 0.916, 0.025, 2)
    assert np.allclose(E, infinite_well([1, 2], 5.0, 0.916), rtol=1e-3)
    assert np.allclose(p.sum(1), 1)


def test_mode_space_ok_for_smooth_qpc():
    U, x, y = qpc_potential(W0=20.0, W_min=8.0, length=50.0, ell=10.0, a=1.0)
    E = np.linspace(0.01, 0.2, 12)
    Tm = mode_space_T(U, 0.067, 1.0, E, 4)[0]
    Tr = Strip2D(U, 0.067, 1.0).transmission(E)
    assert np.abs(Tm - Tr).max() < 0.12
