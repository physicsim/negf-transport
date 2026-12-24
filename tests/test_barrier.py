import numpy as np
from negf.analytic import rect_barrier_T, transfer_T
from negf.devices import rect_barrier

V0, L, m = 0.3, 3.0, 0.067
E = np.array([0.05, 0.1, 0.2, 0.35])


def test_transfer_matrix_matches_textbook_formula():
    assert np.allclose(transfer_T(E, [5, 8], [0, V0, 0], m), rect_barrier_T(E, V0, L, m), rtol=1e-10)


def test_negf_converges_second_order_to_continuum():
    exact = rect_barrier_T(E, V0, L, m)
    err = [np.abs(rect_barrier(V0, L, m, a).transmission(E) / exact - 1).max() for a in (0.25, 0.125)]
    assert 3.5 < err[0] / err[1] < 4.5      # 2 차
    assert err[1] < 2e-3


def test_point_sampling_is_first_order_and_much_worse():
    from negf.chain import Device1D
    a = 0.125
    x = np.arange(int(13 / a) + 1) * a
    pt = Device1D(np.where((x > 5) & (x < 8), V0, 0.0), m, a).transmission(E)
    cell = rect_barrier(V0, L, m, a).transmission(E)
    exact = rect_barrier_T(E, V0, L, m)
    assert np.abs(pt / exact - 1).max() > 50 * np.abs(cell / exact - 1).max()
