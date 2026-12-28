"""1D 유효질량 강결합 소자와 NEGF.

이산화: x_i = i a (i = 0..N-1), 결합 -t, 자리 에너지 2t + U_i,  t = ħ²/(2 m* a²).
  (H ψ)_i = (2t + U_i) ψ_i - t ψ_{i-1} - t ψ_{i+1}  ≈ -ħ²/2m ψ'' + U ψ
균일한 사슬의 분산:  E = U + 2t (1 - cos ka)

접촉은 양쪽으로 무한히 이어진 같은 사슬 (퍼텐셜 U_L, U_R 로 일정).
반무한 사슬을 지우고 남는 효과가 자기에너지:
  Σ(E) = -t e^{ika}   (밴드 안,  E - U_L = 2t(1 - cos ka), 0 < ka < π)
  Γ = i(Σ - Σ†) = 2t sin ka = ħ v / a      (v = 군속도)
밴드 밖에서는 Σ 가 실수 (감쇠하는 해), Γ = 0.

자기에너지가 양 끝 자리에만 있어서 필요한 그린 함수 열은 첫 열과 끝 열뿐:
  T = Γ1 Γ2 |G_{N1}|²,  Gⁿ_ii = |G_i1|² Γ1 f1 + |G_iN|² Γ2 f2
→ 삼중대각 선형계 두 개만 풀면 돼요 (O(N)).
"""
import numpy as np
from scipy.linalg import solve_banded

from .constants import hopping


def lead_self_energy(E, U_lead, t):
    """반무한 사슬 (자리 에너지 2t + U_lead, 결합 -t) 의 지연 자기에너지.

    x = (E - U_lead - 2t)/(2t) = -cos ka.
    밴드 안 (|x| < 1): Σ = t(x - i sqrt(1 - x²)) = -t e^{ika}
    밴드 밖: Σ = t(x - sign(x) sqrt(x² - 1))  (|Σ| < t: 접촉 안으로 감쇠)
    """
    E = np.asarray(E, float)
    x = (E - U_lead - 2 * t) / (2 * t)
    inside = np.abs(x) < 1
    s_in = t * (x - 1j * np.sqrt(np.clip(1 - x * x, 0, None)))
    s_out = t * (x - np.sign(x) * np.sqrt(np.clip(x * x - 1, 0, None)))
    return np.where(inside, s_in, s_out + 0j)


def ka_of(E, U_lead, t):
    """밴드 안에서 ka ∈ (0, π). 밴드 밖은 nan."""
    x = (np.asarray(E, float) - U_lead - 2 * t) / (2 * t)
    return np.where(np.abs(x) < 1, np.arccos(np.clip(-x, -1, 1)), np.nan)


def cell_average(func, x, a, n_sub=64):
    """퍼텐셜을 자리 중심이 아니라 칸 [x - a/2, x + a/2] 평균으로 샘플링.
    계단 퍼텐셜(장벽)의 경계가 자리 사이에 걸려도 2 차 정확도를 지켜요
    (P2 의 pn 접합 도핑에서 배운 것과 같은 이유)."""
    s = (np.arange(n_sub) + 0.5) / n_sub - 0.5
    return func(x[:, None] + a * s[None, :]).mean(axis=1)


class Device1D:
    """1D 소자.

    U   : 자리마다 퍼텐셜 에너지 [eV] (전도대 바닥). 길이 N.
    m   : 유효질량 [m0] (소자 전체에서 같다고 가정)
    a   : 격자 간격 [nm]
    U_L, U_R : 왼쪽·오른쪽 접촉의 퍼텐셜. 기본은 U 의 첫 값과 끝 값.
    """

    def __init__(self, U, m, a, U_L=None, U_R=None):
        self.U = np.asarray(U, float)
        self.N = len(self.U)
        self.m, self.a = m, a
        self.t = hopping(m, a)
        self.U_L = self.U[0] if U_L is None else U_L
        self.U_R = self.U[-1] if U_R is None else U_R
        self.x = np.arange(self.N) * a

    @classmethod
    def from_profile(cls, func, length, m, a, **kw):
        """연속 퍼텐셜 func(x) [eV] 를 0..length 구간에서 칸 평균으로 이산화."""
        N = int(round(length / a)) + 1
        x = np.arange(N) * a
        return cls(cell_average(func, x, a), m, a, **kw)

    def hamiltonian(self):
        """조밀 행렬 H (작은 N 의 검증·고유값용)."""
        H = np.diag(2 * self.t + self.U)
        H -= self.t * (np.eye(self.N, k=1) + np.eye(self.N, k=-1))
        return H

    def sigmas(self, E):
        return lead_self_energy(E, self.U_L, self.t), lead_self_energy(E, self.U_R, self.t)

    def columns(self, E):
        """G 의 첫 열과 끝 열 (E 하나). 반환: g1 (길이 N), gN, Σ1, Σ2."""
        s1, s2 = self.sigmas(E)
        N, t = self.N, self.t
        ab = np.zeros((3, N), complex)
        ab[0, 1:] = t           # 위 대각: -(-t)
        ab[2, :-1] = t          # 아래 대각
        ab[1] = E - 2 * t - self.U
        ab[1, 0] -= s1
        ab[1, -1] -= s2
        rhs = np.zeros((N, 2), complex)
        rhs[0, 0] = 1
        rhs[-1, 1] = 1
        try:
            G = solve_banded((1, 1), ab, rhs)
        except np.linalg.LinAlgError:
            # 완전한 사슬의 밴드 끝 (E = U, U + 4t) 은 G 가 발산하는 점: 아주 조금 비켜서 계산
            return self.columns(E + 1e-9 * self.t)
        return G[:, 0], G[:, 1], s1, s2

    def transmission(self, E):
        """T(E) = Γ1 Γ2 |G_N1|²."""
        E = np.atleast_1d(E)
        out = np.empty(len(E))
        for k, e in enumerate(E):
            g1, gN, s1, s2 = self.columns(e)
            out[k] = (-2 * s1.imag) * (-2 * s2.imag) * abs(g1[-1]) ** 2
        return out

    def reflection(self, E):
        """R(E) = |1 - iΓ1 G_11|²  (Fisher-Lee 관계, 1D)."""
        E = np.atleast_1d(E)
        out = np.empty(len(E))
        for k, e in enumerate(E):
            g1, gN, s1, s2 = self.columns(e)
            G1 = -2 * s1.imag
            out[k] = abs(1 - 1j * G1 * g1[0]) ** 2 if G1 > 0 else np.nan
        return out

    def spectral(self, E):
        """에너지 하나에서 접촉별 국소 상태밀도 대각 (A1_ii, A2_ii) 와 T.
        A = GΓ1G† + GΓ2G† 이므로 A_ii = |G_i1|² Γ1 + |G_iN|² Γ2."""
        g1, gN, s1, s2 = self.columns(E)
        G1, G2 = -2 * s1.imag, -2 * s2.imag
        return np.abs(g1) ** 2 * G1, np.abs(gN) ** 2 * G2, G1 * G2 * abs(g1[-1]) ** 2

    def spectral_batch(self, E):
        """spectral() 을 에너지 여러 개에 한 번에 (벡터화된 스칼라 RGF 재귀).
        에너지마다 scipy 를 부르는 대신, 격자점 N 번의 반복 각각을 에너지 배열 전체에 대해 계산.
          gR_{N-1} = 1/d_{N-1},  gR_i = 1/(d_i - t² gR_{i+1})      (d_i = E - 2t - U_i - Σ)
          G_{00} = gR_0,  G_{i+1,0} = -gR_{i+1} · t · G_{i0}       (M 의 비대각 = +t)
          왼쪽에서도 같은 방법으로 G_{i,N-1}.
        반환: A1 (nE, N), A2 (nE, N), T (nE)"""
        E = np.atleast_1d(np.asarray(E, float))
        s1, s2 = self.sigmas(E)
        t, N = self.t, self.N
        d = E[:, None] - 2 * t - self.U[None, :] + 0j
        d[:, 0] -= s1
        d[:, -1] -= s2
        gR = np.empty_like(d)
        gR[:, -1] = 1 / d[:, -1]
        for i in range(N - 2, -1, -1):
            gR[:, i] = 1 / (d[:, i] - t * t * gR[:, i + 1])
        G0 = np.empty_like(d)
        G0[:, 0] = gR[:, 0]
        for i in range(N - 1):
            G0[:, i + 1] = -gR[:, i + 1] * t * G0[:, i]
        gL = np.empty_like(d)
        gL[:, 0] = 1 / d[:, 0]
        for i in range(1, N):
            gL[:, i] = 1 / (d[:, i] - t * t * gL[:, i - 1])
        GN = np.empty_like(d)
        GN[:, -1] = gL[:, -1]
        for i in range(N - 1, 0, -1):
            GN[:, i - 1] = -gL[:, i - 1] * t * GN[:, i]
        G1, G2 = -2 * s1.imag, -2 * s2.imag
        A1 = np.abs(G0) ** 2 * G1[:, None]
        A2 = np.abs(GN) ** 2 * G2[:, None]
        T = G1 * G2 * np.abs(G0[:, -1]) ** 2
        return A1, A2, T

    def bond_current(self, E, f1, f2):
        """에너지 E 에서 결합 (i → i+1) 을 지나는 전류 밀도 (단위 q/h, 스핀 하나).

        j_{i→i+1} = i [H_{i,i+1} Gⁿ_{i+1,i} - H_{i+1,i} Gⁿ_{i,i+1}]
        Gⁿ = G Σⁱⁿ G†,  Σⁱⁿ = Γ1 f1 (첫 자리) + Γ2 f2 (끝 자리)
        Gⁿ 의 첫·끝 열만으로 계산돼요.
        정상 상태면 모든 결합에서 같고 T(E)(f1 - f2) 와 같아야 해요 (전류 보존).
        f1, f2 는 이 에너지에서의 페르미 함수 값.
        """
        g1, gN, s1, s2 = self.columns(E)
        G1, G2 = -2 * s1.imag, -2 * s2.imag
        Gn_next_i = G1 * f1 * g1[1:] * np.conj(g1[:-1]) + G2 * f2 * gN[1:] * np.conj(gN[:-1])
        H_i_next = -self.t
        return (1j * (H_i_next * Gn_next_i - H_i_next * np.conj(Gn_next_i))).real

    def quasi_bound_states(self, E_guess, n_iter=30):
        """준속박 상태: H + Σ1(E) + Σ2(E) 의 복소 고유값 E_r - iΓ/2.
        Σ 가 E 에 따라 변하니 E 를 고유값의 실수부로 바꾸며 반복.
        반환: (E_r, Γ). Γ 는 공명 투과 피크의 반치폭과 같아야 해요 (Breit-Wigner)."""
        H = self.hamiltonian().astype(complex)
        E = E_guess
        for _ in range(n_iter):
            s1, s2 = self.sigmas(E)
            Heff = H.copy()
            Heff[0, 0] += s1
            Heff[-1, -1] += s2
            lam = np.linalg.eigvals(Heff)
            lam = lam[np.argmin(np.abs(lam - E))]
            if abs(lam.real - E) < 1e-13:
                break
            E = lam.real
        return lam.real, -2 * lam.imag
