"""Büttiker 탐침: 산란을 흉내 내는 가장 간단한 방법 (Datta 9 장).

격자점마다 가상의 '탐침 접촉' 을 붙여요. 결합 γ (eV) → 자기에너지 Σ_p = -iγ/2.
탐침은 전자를 받았다가 같은 에너지로 아무 방향으로나 다시 내보내요 (탄성, 위상·운동량을 섞음).
조건: 탐침마다 에너지별 알짜 전류 0  →  탐침의 점유 f_p(E) 를 정하는 1 차 연립방정식.

다단자 Landauer-Büttiker (에너지마다):
  T_ij = Γ_i Γ_j |G_ij|²        (단자 i, j 는 각각 격자점 하나에 붙음)
  탐침 p:  Σ_j T_pj (f_p - f_j) = 0
  f_L = 1, f_R = 0 으로 두고 풀면 실효 투과율  T_eff = T_LR + Σ_p T_Lp (1 - f_p)
  방정식이 f 에 선형이라 임의의 f_L, f_R 에서 전류 = (q/h) ∫ T_eff (f_L - f_R) dE.

기대: 균일한 와이어에서 1/T_eff = 1 + L/λ  (탄도 → 확산, λ = 평균 자유 행로)
"""
import numpy as np

from .chain import Device1D


class ProbeChain(Device1D):
    """gamma: 숫자 (안쪽 모든 격자점) 또는 길이 N 배열 (0 인 곳은 탐침 없음, 예: 채널에만 산란)."""

    def __init__(self, U, m, a, gamma, **kw):
        super().__init__(U, m, a, **kw)
        g = np.zeros(self.N)
        g[1:-1] = gamma if np.isscalar(gamma) else np.asarray(gamma, float)[1:-1]
        self.g = g
        self.P = np.where(g > 0)[0]

    def T_eff(self, E):
        """탐침이 있을 때 실효 투과율, 오른쪽 기준 투과율 (전류 보존 확인용), 탄도 투과율."""
        N, t, gv = self.N, self.t, self.g
        s1, s2 = self.sigmas(E)
        H = self.hamiltonian()
        S = -0.5j * gv.astype(complex)
        S[0] += s1
        S[-1] += s2
        G = np.linalg.inv(E * np.eye(N) - H - np.diag(S))
        G1, G2 = -2 * s1.imag, -2 * s2.imag
        P = self.P
        A = np.abs(G) ** 2
        TLR = G1 * G2 * A[0, -1]
        if len(P) == 0:
            return TLR, TLR, np.array([])
        g = gv[P]
        TLp = G1 * g * A[0, P]
        TRp = G2 * g * A[-1, P]
        Tpq = g[:, None] * g[None, :] * A[np.ix_(P, P)]
        np.fill_diagonal(Tpq, 0.0)
        M = np.diag(TLp + TRp + Tpq.sum(1)) - Tpq
        fp = np.linalg.solve(M, TLp)
        TL = TLR + (TLp * (1 - fp)).sum()
        TR = TLR + (TRp * fp).sum()
        return TL, TR, fp

    def T_eff_batch(self, E):
        return np.array([self.T_eff(e)[0] for e in np.atleast_1d(E)])
