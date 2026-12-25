"""가둠과 부대역, 모드 공간.

가로 방향(y)으로 갇힌 전자는 y 운동이 양자화돼 부대역 E_n 이 생기고, 각 부대역이 x 방향의
1D 채널 하나가 돼요. 단면이 x 에 따라 바뀌면 E_n(x) 가 x 방향 퍼텐셜 역할 (단열 근사).
"""
import numpy as np

from .chain import Device1D
from .constants import HB2M0


def subbands_1d(U_y, m_y, dy, n_bands=4):
    """딱딱한 벽 사이 (양 끝 너머 ψ = 0) 의 1D 고유값 문제. U_y: 안쪽 격자점의 퍼텐셜.
    반환: E (n_bands), psi2 (n_bands, len(U_y)) — Σ_j psi2 = 1."""
    t = HB2M0 / (m_y * dy ** 2)
    M = len(U_y)
    H = np.diag(2 * t + np.asarray(U_y, float)) - t * (np.eye(M, k=1) + np.eye(M, k=-1))
    w, v = np.linalg.eigh(H)
    return w[:n_bands], (v[:, :n_bands] ** 2).T


def infinite_well(n, W, m):
    """무한 우물 E_n = ħ²π²n² / (2 m W²)."""
    return HB2M0 / m * (np.pi * np.asarray(n) / W) ** 2


def qpc_potential(W0=30.0, W_min=12.0, length=80.0, ell=10.0, a=1.0, V_wall=1.0):
    """양자 점 접촉 (QPC): 폭 W0 띠가 가운데서 W_min 으로 좁아짐.
    폭 w(x) = W0 - (W0 - W_min) exp(-((x - L/2)/ell)²). 바깥은 V_wall (거의 딱딱한 벽).
    반환 U (Nx, M), x, y."""
    x = np.arange(int(round(length / a)) + 1) * a
    y = np.arange(1, int(round(W0 / a))) * a
    w = W0 - (W0 - W_min) * np.exp(-(((x - length / 2) / ell) ** 2))
    U = np.where(np.abs(y[None, :] - W0 / 2) < w[:, None] / 2, 0.0, V_wall)
    return U, x, y


def mode_space_T(U2d, m, a, E, n_modes=6):
    """모드 공간 투과율: 조각마다 가로 고유값 E_n(x) 를 구해 부대역별 1D 투과율의 합.
    부대역 사이 결합(섞임) 은 무시. 반환: (전체 T, 모드별 T (n_modes, len(E)), E_n(x))."""
    from .constants import hopping
    t = hopping(m, a)
    N, M = U2d.shape
    En = np.empty((N, n_modes))
    for i in range(N):
        H = np.diag(2 * t + U2d[i]) - t * (np.eye(M, k=1) + np.eye(M, k=-1))
        En[i] = np.linalg.eigvalsh(H)[:n_modes]
    Tn = np.array([Device1D(En[:, k], m, a).transmission(E) for k in range(n_modes)])
    return Tn.sum(0), Tn, En
