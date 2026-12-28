"""두 밴드 (전도대 c + 가전자대 v) 1D 강결합 모델: 대역간 터널링 (BTBT).

자리마다 (c, v) 두 상태. 이웃 결합 H_{i,i+1} = [[-w, β], [-β, w]],
자리 에너지 diag(E_c,i + 2w, E_v,i - 2w).
균일하면 H(k) = [[E_c + 2w(1 - cos ka), 2iβ sin ka], [-2iβ sin ka, E_v - 2w(1 - cos ka)]]
  작은 k: E_c(k) ≈ E_c + (w a² + 4β²a²/E_g) k²  → ħ²/2m* = w a² + 4β²a²/E_g
  w (띠 안 결합, 'Wilson 항') 가 없으면 sin ka 가 ka = π 에서도 0 이라 갭 최소점이 하나 더 생겨요
  (격자 페르미온 두 배 문제). 그러면 접촉마다 터널링 통로가 2 개 → 투과율이 Kane 의 약 2 배.
  w 를 질량의 작은 몫 f 로 넣으면 (ħ²/2m* 의 f 만큼) ka = π 골짜기가 4w = 4f·HB2M0/(m a²) 만큼 올라가 사라져요.
  갭 안 (k = iκ): 4β² sinh²(κa) = (E_g/2)² - (E - mid)²  → a → 0 이면 Kane 2 밴드
     κ² = (2m*/ħ²)(E_c - E)(E - E_v)/E_g          (전도대·가전자대 질량이 같은 k·p 2 밴드)
균일 전기장 F [eV/nm] 에서 WKB:  T = exp(-π sqrt(m*) E_g^{3/2} / (4 F sqrt(HB2M0)))   (Kane 1961)
"""
import numpy as np

from .constants import HB2M0
from .rgf import lead_sigmas_general, rgf_general


def beta_for(m_eff, Eg, a, f_wilson=0.05):
    """(β, w): ħ²/2m* 중 (1 - f) 는 띠 사이 결합 β, f 는 띠 안 결합 w 로."""
    beta = np.sqrt((1 - f_wilson) * HB2M0 * Eg / m_eff) / (2 * a)
    w = f_wilson * HB2M0 / (m_eff * a * a)
    return beta, w


def kappa_kane(E, Ec, Ev, m_eff):
    """2 밴드 Kane 감쇠 상수 [1/nm] (갭 안)."""
    Eg = Ec - Ev
    v = np.clip((Ec - E) * (E - Ev), 0, None)
    return np.sqrt(m_eff * v / (HB2M0 * Eg))


def kane_T_uniform(F, Eg, m_eff):
    """균일 전기장 F [eV/nm] 의 Kane 터널링 확률 (WKB, 앞 계수 1)."""
    return np.exp(-np.pi * np.sqrt(m_eff) * Eg ** 1.5 / (4 * F * np.sqrt(HB2M0)))


class TwoBand1D:
    """U: 자리별 '밴드 가운데' 에너지 (전기적 퍼텐셜 에너지) [eV]. E_c = U + E_g/2, E_v = U - E_g/2."""

    def __init__(self, U, Eg, m_eff, a, f_wilson=0.05):
        self.U = np.asarray(U, float)
        self.N = len(self.U)
        self.Eg, self.m, self.a = Eg, m_eff, a
        self.beta, self.w = beta_for(m_eff, Eg, a, f_wilson)
        self.H01 = np.array([[-self.w, self.beta], [-self.beta, self.w]])

    def onsite(self, i):
        return np.diag([self.U[i] + self.Eg / 2 + 2 * self.w, self.U[i] - self.Eg / 2 - 2 * self.w])

    def solve(self, E, need_density=False):
        Hd = [self.onsite(i) for i in range(self.N)]
        sL, sR = lead_sigmas_general(E, Hd[0], Hd[-1], self.H01)
        return rgf_general(E, Hd, self.H01, sL, sR, need_density)

    def transmission(self, E):
        return np.array([self.solve(e)[0] for e in np.atleast_1d(E)])

    def bond_current(self, E, f1, f2):
        """결합 전류 (전류 보존 확인용), 단위 q/h. 조밀 역행렬 (작은 소자용)."""
        N, M = self.N, 2
        H = np.zeros((N * M, N * M))
        for i in range(N):
            H[2*i:2*i+2, 2*i:2*i+2] = self.onsite(i)
            if i < N - 1:
                H[2*i:2*i+2, 2*i+2:2*i+4] = self.H01
                H[2*i+2:2*i+4, 2*i:2*i+2] = self.H01.T
        sL, sR = lead_sigmas_general(E, self.onsite(0), self.onsite(N - 1), self.H01)
        S = np.zeros((N * M, N * M), complex)
        S[:2, :2], S[-2:, -2:] = sL, sR
        G = np.linalg.inv(E * np.eye(N * M) - H - S)
        GL, GR = 1j * (sL - sL.conj().T), 1j * (sR - sR.conj().T)
        Sin = np.zeros_like(S)
        Sin[:2, :2], Sin[-2:, -2:] = GL * f1, GR * f2
        Gn = G @ Sin @ G.conj().T
        j = []
        for i in range(N - 1):
            Hij = H[2*i:2*i+2, 2*i+2:2*i+4]
            Gji = Gn[2*i+2:2*i+4, 2*i:2*i+2]
            j.append((1j * np.trace(Hij @ Gji - Hij.T @ Gji.conj().T)).real)
        return np.array(j)
