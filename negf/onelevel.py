"""Datta 1장: 두 접촉 사이의 준위 하나.

준위 ε 가 왼쪽 접촉(전기화학 퍼텐셜 μ1)과 γ1, 오른쪽(μ2)과 γ2 로 결합.
γ 는 에너지 단위: 전자가 접촉으로 빠져나가는 비율이 γ/ħ.

넓어짐 없음:  I = (q/ħ) γ1γ2/(γ1+γ2) [f1(ε) - f2(ε)]
넓어짐 있음:  준위가 로렌츠 분포 D(E) = (γ/2π) / ((E-ε)² + (γ/2)²), γ = γ1 + γ2
             I = (q/h) ∫ T(E) [f1 - f2] dE,  T(E) = γ1γ2 / ((E-ε)² + (γ/2)²)
             (q/ħ)·(γ1γ2/γ)·D(E) = (q/h)·T(E) 이라 두 식은 같은 꼴.
전류는 스핀 하나 기준.
"""
import numpy as np

from .constants import Q2_H, HBAR_EVS, fermi


def transmission(E, eps, g1, g2):
    """넓어진 한 준위의 투과율 T(E). T ≤ 1 이고 γ1 = γ2, E = ε 에서 1."""
    g = g1 + g2
    return g1 * g2 / ((np.asarray(E) - eps) ** 2 + (g / 2) ** 2)


def lorentzian(E, eps, g):
    return (g / (2 * np.pi)) / ((np.asarray(E) - eps) ** 2 + (g / 2) ** 2)


def current_sharp(eps, g1, g2, mu1, mu2, kT):
    """넓어짐을 무시한 전류 [A]. γ 에 비례해 끝없이 커질 수 있음 (틀린 결론)."""
    rate = g1 * g2 / (g1 + g2) / HBAR_EVS            # [1/s]
    from .constants import Q
    return Q * rate * (fermi(eps, mu1, kT) - fermi(eps, mu2, kT))


def energy_grid(eps, g, mu1, mu2, kT, n=20001):
    """로렌츠 꼬리와 페르미 창을 모두 덮는 격자 + 준위 근처 (±50γ) 를 촘촘하게.
    γ 가 격자 간격보다 좁으면 사다리꼴 적분이 피크를 놓쳐요."""
    lo = min(mu1, mu2, eps) - 30 * kT - 50 * g
    hi = max(mu1, mu2, eps) + 30 * kT + 50 * g
    near = eps + g * np.tan(np.linspace(-1, 1, 4001) * np.arctan(50.0))   # 로렌츠에 맞춘 간격
    return np.unique(np.concatenate([np.linspace(lo, hi, n), near]))


def current_broadened(eps, g1, g2, mu1, mu2, kT, E=None):
    """넓어짐을 넣은 전류 [A]. 아무리 결합이 세도 (q²/h)·(μ1-μ2) 를 넘지 못함."""
    if E is None:
        E = energy_grid(eps, g1 + g2, mu1, mu2, kT)
    T = transmission(E, eps, g1, g2)
    return Q2_H * np.trapezoid(T * (fermi(E, mu1, kT) - fermi(E, mu2, kT)), E)


def occupation(eps, g1, g2, mu1, mu2, kT, E=None):
    """준위의 전자 수 (스핀 하나): N = ∫ D(E) (γ1 f1 + γ2 f2)/γ dE."""
    g = g1 + g2
    if E is None:
        E = energy_grid(eps, g, mu1, mu2, kT)
    D = lorentzian(E, eps, g)
    return np.trapezoid(D * (g1 * fermi(E, mu1, kT) + g2 * fermi(E, mu2, kT)) / g, E)


def scf_iv(V, eps0, g1, g2, mu, kT, U0, eta=0.5, N0=None, tol=1e-9, max_iter=500, mix=0.3):
    """자기일관 한 준위 모형 (Datta 1.4 절의 구조).

    준위가 전하와 바이어스에 따라 움직임:  ε = ε0 + U_L + U0 (N - N0)
      U_L = -η qV : 바이어스의 일부가 준위를 끌어내림 (η = 0.5 면 대칭 소자)
      U0 : 전자 하나가 들어올 때 준위가 올라가는 양 (충전 에너지)
    μ1 = mu, μ2 = mu - V.  반복: N → ε → N, 단순 혼합.
    포아송-NEGF 자기일관 반복의 가장 작은 모형이에요.
    반환: (전류 [A], 수렴한 ε, 반복 수)
    """
    mu1, mu2 = mu, mu - V
    if N0 is None:
        N0 = occupation(eps0, g1, g2, mu, mu, kT)
    UL = -eta * V
    U = 0.0
    for it in range(1, max_iter + 1):
        eps = eps0 + UL + U
        N = occupation(eps, g1, g2, mu1, mu2, kT)
        U_new = U0 * (N - N0)
        if abs(U_new - U) < tol:
            break
        U = U + mix * (U_new - U)
    eps = eps0 + UL + U
    return current_broadened(eps, g1, g2, mu1, mu2, kT), eps, it
