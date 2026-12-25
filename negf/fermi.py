"""페르미-디랙 적분과 가로 방향 운동량 적분.

수송 방향(x) 에너지 E 만 NEGF 로 다루고, 가로 방향(z, 폭 방향)은 자유 전자라
해석적으로 적분해요. 가로 질량 m_z, 폭 1 nm 당:

  N_z(μ - E) = ∫ dk_z/2π · f(E + ħ²k_z²/2m_z)
             = sqrt(m_z kT / 2πħ²) · F_{-1/2}((μ - E)/kT)        [1/nm]

  F_{-1/2}(η) = (1/√π) ∫_0^∞ x^{-1/2} / (1 + e^{x-η}) dx      (정규화된 페르미-디랙 적분)
              → e^η (η ≪ 0, 볼츠만),  → 2√(η/π) (η ≫ 0)

1D 에서 페르미 함수 f 가 하던 역할을 2D(x-z) 소자에서는 N_z 가 해요.
"""
import numpy as np

from .constants import HB2M0

_T = None


def fd_m12(eta):
    """F_{-1/2}(η). x = t² 로 바꾸면 (2/√π) ∫_0^∞ dt / (1 + e^{t² - η}) 로 특이점이 없어요."""
    eta = np.asarray(eta, float)
    tmax = np.sqrt(np.maximum(eta, 0) + 40.0).max()
    t = np.linspace(0, tmax, 1201)
    x = np.clip(t[None, :] ** 2 - eta.reshape(-1, 1), -700, 700)
    val = 2 / np.sqrt(np.pi) * np.trapezoid(1.0 / (1.0 + np.exp(x)), t, axis=1)
    return val.reshape(eta.shape)


def transverse_factor(m_z, kT):
    """sqrt(m_z kT / 2πħ²) [1/nm].  ħ²/m0 = 2·HB2M0."""
    return np.sqrt(m_z * kT / (2 * np.pi * 2 * HB2M0))


def n_transverse(mu, E, m_z, kT):
    """N_z(μ - E) [1/nm]: 가로 방향으로 적분한 '페르미 함수' (스핀 미포함)."""
    return transverse_factor(m_z, kT) * fd_m12((mu - np.asarray(E, float)) / kT)


_TABLE = None


def _table():
    global _TABLE
    if _TABLE is None:
        eta = np.linspace(-60, 80, 7001)
        val = np.concatenate([fd_m12(c) for c in np.array_split(eta, 20)])
        _TABLE = (eta, np.log(val))
    return _TABLE


def fd_m12_inv(F):
    """F_{-1/2}(η) = F 를 만족하는 η (표 보간, 로그 공간)."""
    eta, logv = _table()
    lf = np.log(np.maximum(np.asarray(F, float), 1e-300))
    out = np.interp(lf, logv, eta)
    return np.where(lf < logv[0], lf, out)      # 아주 비축퇴면 F ≈ e^η


def fd_m12_fast(eta):
    """표 보간으로 빠른 F_{-1/2} (자기일관 뉴턴 안에서 반복 호출용)."""
    e, logv = _table()
    eta = np.asarray(eta, float)
    return np.where(eta < e[0], np.exp(eta), np.exp(np.interp(eta, e, logv)))


def fd_m32_fast(eta, h=1e-4):
    """F_{-3/2}(η) = dF_{-1/2}/dη."""
    return (fd_m12_fast(eta + h) - fd_m12_fast(eta - h)) / (2 * h)
