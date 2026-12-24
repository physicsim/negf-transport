"""연속 공간(격자 없음)의 정확한 투과율: NEGF 검증용.

유효질량이 어디서나 같은 1D 슈뢰딩거 방정식, 조각마다 일정한 퍼텐셜.
영역 j 에서 ψ = A_j e^{i k_j x} + B_j e^{-i k_j x},  k_j = sqrt(2 m (E - U_j)) / ħ  (복소수 허용)
경계에서 ψ, ψ' 연속 → 2×2 전달 행렬.
"""
import numpy as np

from .constants import HB2M0


def _k(E, U, m):
    return np.sqrt((E - U + 0j) * m / HB2M0)


def transfer_T(E, edges, U, m):
    """조각별 일정 퍼텐셜의 투과율.

    edges : 경계 위치 [nm], 길이 n-1 (오름차순)
    U     : 영역별 퍼텐셜 [eV], 길이 n (첫 값 = 왼쪽 접촉, 끝 값 = 오른쪽 접촉)
    T = (k_R / k_L) |1/M_11|²  (왼쪽에서 들어와 오른쪽으로 나감; 양쪽 접촉 모두 E > U 라야 의미)
    """
    E = np.atleast_1d(np.asarray(E, float))
    out = np.empty(len(E))
    for n, e in enumerate(E):
        ks = [_k(e, u, m) for u in U]
        M = np.eye(2, dtype=complex)
        for j, x in enumerate(edges):
            k1, k2 = ks[j], ks[j + 1]
            # [A1,B1] 을 경계 x 에서 [A2,B2] 로: P2(x)^{-1} P1(x)
            P1 = np.array([[np.exp(1j * k1 * x), np.exp(-1j * k1 * x)],
                           [1j * k1 * np.exp(1j * k1 * x), -1j * k1 * np.exp(-1j * k1 * x)]])
            P2 = np.array([[np.exp(1j * k2 * x), np.exp(-1j * k2 * x)],
                           [1j * k2 * np.exp(1j * k2 * x), -1j * k2 * np.exp(-1j * k2 * x)]])
            M = np.linalg.solve(P2, P1) @ M
        # 오른쪽에서 B_R = 0: [A_R, 0] = M [A_L, B_L] → A_R / A_L = det(M) / M_22
        kL, kR = ks[0], ks[-1]
        if kL.real <= 0 or kR.real <= 0:
            out[n] = 0.0
            continue
        tr = np.linalg.det(M) / M[1, 1]
        out[n] = (kR.real / kL.real) * abs(tr) ** 2
    return out


def rect_barrier_T(E, V0, L, m):
    """사각 장벽 (높이 V0, 폭 L) 의 교과서 공식.
    E < V0: T = [1 + V0² sinh²(κL) / (4E(V0 - E))]^{-1}
    E > V0: sinh → sin, κ → k'."""
    E = np.asarray(E, float)
    kap = np.sqrt(np.abs(V0 - E) * m / HB2M0)
    s2 = np.where(E < V0, np.sinh(kap * L) ** 2, np.sin(kap * L) ** 2)
    den = 4 * E * np.abs(V0 - E)
    with np.errstate(divide="ignore", invalid="ignore"):
        T = 1.0 / (1.0 + V0 ** 2 * s2 / den)
    return np.where(np.isclose(E, V0), 1.0 / (1.0 + m * V0 * L ** 2 / (4 * HB2M0)), T)


def double_barrier(V0, Lb, Lw, spacer=5.0):
    """이중 장벽 RTD 의 (edges, U). 바이어스 없음."""
    x = spacer
    edges = [x, x + Lb, x + Lb + Lw, x + 2 * Lb + Lw]
    return edges, [0.0, V0, 0.0, V0, 0.0], x + 2 * Lb + Lw + spacer


def infinite_well_levels(Lw, m, n=3):
    """무한 우물 준위 (상한 추정용): E_n = ħ² π² n² / (2 m Lw²)."""
    return np.array([HB2M0 / m * (np.pi * k / Lw) ** 2 for k in range(1, n + 1)])
