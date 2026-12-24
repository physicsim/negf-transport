"""물리 상수. 단위: 에너지 eV, 길이 nm, 질량 m0 (전자 질량) 단위.

전류 공식에 쓰는 묶음:
  I = (q/h) ∫ T(E) (f1 - f2) dE    (스핀 하나)
  E 를 eV 로 적분하면 I[A] = (q^2/h) ∫ T dE[eV] = Q2_H * ∫ T dE[eV]
"""
import numpy as np

HB2M0 = 0.0380998212      # ħ²/(2 m0)  [eV nm²]
Q = 1.602176634e-19       # 전하 [C]
H_PLANCK = 6.62607015e-34 # [J s]
HBAR = H_PLANCK / (2 * np.pi)
HBAR_EVS = 6.582119569e-16  # ħ [eV s]
KB_EV = 8.617333262e-5    # 볼츠만 상수 [eV/K]
KT300 = KB_EV * 300.0     # 0.02585 eV
Q2_H = Q ** 2 / H_PLANCK  # q²/h = 3.874e-5 S (스핀 하나)
G0 = 2 * Q2_H             # 2q²/h = 7.748e-5 S (스핀 포함 양자 전도도)
RICHARDSON = 1.20173e6    # q m0 kB² / (2π² ħ³) [A m^-2 K^-2]


def fermi(E, mu, kT):
    """페르미 함수. kT = 0 이면 계단 함수 (E = mu 에서 1/2)."""
    E = np.asarray(E, float)
    if kT == 0:
        return np.where(E < mu, 1.0, np.where(E > mu, 0.0, 0.5))
    x = np.clip((E - mu) / kT, -700, 700)
    return 1.0 / (1.0 + np.exp(x))


def hopping(m_eff, a):
    """유효질량 m_eff, 격자 간격 a [nm] 의 강결합 결합 에너지 t = ħ²/(2 m* a²) [eV]."""
    return HB2M0 / (m_eff * a * a)
