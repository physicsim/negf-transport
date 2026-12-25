import numpy as np
from negf.fermi import fd_m12, fd_m12_fast, fd_m12_inv, fd_m32_fast
from negf.mixing import AndersonMixer, SimpleMixer


def test_fd_limits():
    assert abs(fd_m12(np.array([-15.0]))[0] / np.exp(-15) - 1) < 1e-4          # 볼츠만
    big = 200.0
    assert abs(fd_m12(np.array([big]))[0] / (2 * np.sqrt(big / np.pi)) - 1) < 1e-3   # 축퇴


def test_fd_inverse_and_derivative():
    eta = np.array([-20, -3, 0, 2, 15, 50.0])
    assert np.allclose(fd_m12_inv(fd_m12(eta)), eta, atol=1e-6)
    assert np.allclose(fd_m12_fast(eta), fd_m12(eta), rtol=1e-8)
    h = 1e-3
    assert np.allclose(fd_m32_fast(eta), (fd_m12(eta + h) - fd_m12(eta - h)) / (2 * h), rtol=1e-4)


def test_anderson_solves_linear_fixed_point_fast():
    rng = np.random.default_rng(0)
    n = 30
    A = rng.normal(size=(n, n)) / np.sqrt(n) * 0.95       # 스펙트럼 반지름 ~0.95: 단순 반복은 느림
    b = rng.normal(size=n)
    G = lambda x: A @ x + b
    exact = np.linalg.solve(np.eye(n) - A, b)
    def run(mixer, it=200):
        x = np.zeros(n)
        for k in range(it):
            if np.abs(G(x) - x).max() < 1e-10:
                return k
            x = mixer(x, G(x))
        return it
    k_and = run(AndersonMixer(1.0, memory=n, restart=None))
    k_simple = run(SimpleMixer(0.5))
    assert k_and <= n + 2 and k_simple > 3 * k_and
