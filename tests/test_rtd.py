import numpy as np
from negf.analytic import double_barrier, transfer_T
from negf.constants import KT300
from negf.devices import rtd
from negf.transport import adaptive_grid, tsu_esaki_J


def test_resonance_peak_unity_and_breit_wigner_width():
    d = rtd(0.0)
    Er, G = d.quasi_bound_states(0.088)
    E = np.linspace(Er - 5 * G, Er + 5 * G, 4001)
    T = d.transmission(E)
    assert T.max() > 0.9999
    half = E[T > 0.5]
    assert abs((half.max() - half.min()) / G - 1) < 0.02


def test_lattice_resonance_converges_to_continuum():
    edges, U, _ = double_barrier(0.3, 3.0, 5.0)
    E = np.linspace(0.0855, 0.0915, 6001)
    pc = E[transfer_T(E, edges, U, 0.067).argmax()]
    shift = [abs(E[rtd(0.0, a=a).transmission(E).argmax()] - pc) for a in (0.2, 0.1)]
    assert shift[1] < 5e-5 and shift[0] > 2.5 * shift[1]


def test_adaptive_grid_finds_narrow_peak():
    d = rtd(0.0, Lb=5.0)
    E, T = adaptive_grid(d.transmission, 1e-4, 0.29, n0=51)
    assert T.max() > 0.99 and len(E) < 3000


def test_negative_differential_resistance():
    J = {}
    for V in (0.12, 0.22):
        d = rtd(V)
        E, T = adaptive_grid(d.transmission, 1e-5, 0.55)
        J[V] = tsu_esaki_J(E, T, 0.05, 0.05 - V, KT300, 0.067)
    assert J[0.12] > 3 * J[0.22] > 0
