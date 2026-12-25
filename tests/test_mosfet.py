import numpy as np
import pytest
from negf.mosfet import DGMOSFET


@pytest.fixture(scope="module")
def dev():
    return DGMOSFET(L_g=10.0, L_sd=8.0, dx=0.5, dy=0.25, n_energy=150)


def test_poisson_operator_layered_dielectric_exact(dev):
    """x 에 무관하고 dφ/dy = 1/ε (변위 D 일정) 인 φ 는 안쪽 모든 노드에서 Lap φ = 0 (경계 위아래 제외)."""
    y = dev.y
    yc = 0.5 * (y[:-1] + y[1:])
    eps_c = np.where((yc > dev.t_ox) & (yc < dev.t_ox + dev.T_si), dev.eps_si, dev.eps_ox)
    phi_y = np.concatenate([[0], np.cumsum(np.diff(y) / eps_c)])
    phi = np.repeat(phi_y[None, :], dev.Nx, 0).ravel()
    r = (dev.Lap @ phi).reshape(dev.Nx, dev.Ny)
    assert np.abs(r[:, 1:-1]).max() < 1e-12


def test_equilibrium(dev):
    r = dev.solve(0.2, 0.0)
    assert r["converged"] and r["iterations"] < 20
    assert dev.current(r["phi"], 0.0) == 0.0
    n = dev.charge(r["phi"], 0.0)
    assert abs(n[2, dev.jsi].mean() / 0.1 - 1) < 0.01


def test_gate_turns_device_on(dev):
    I = [dev.current(dev.solve(vg, 0.3)["phi"], 0.3) for vg in (0.0, 0.5)]
    assert I[1] > 1e3 * I[0] > 0
