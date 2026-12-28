"""터널 FET (n 형): p+ 소스 / 도핑 없는 채널 / n+ 드레인, 두 밴드 NEGF.

전정기 근사 (자기일관 아님):
  - 소스·드레인은 강하게 도핑돼 밴드가 고정: 소스 E_v = μ_S + δ (축퇴 p+), 드레인 E_c = μ_D - δ (축퇴 n+)
  - 채널은 자연 길이 λ 모형  U'' = (U - U_G)/λ²,  U_G = U_G0 - V_G  (U = 밴드 가운데 에너지)
    양 끝 (게이트 가장자리) 에서 소스·드레인 값에 이어짐 → 해석해
       U(x) = U_G + [(U_S - U_G) sinh((L - x)/λ) + (U_D - U_G) sinh(x/λ)] / sinh(L/λ)
  - 채널의 이동 전하는 무시 (문턱 아래·켜짐 초입에서 맞음. 켜짐이 깊으면 전류 과대평가)
켜지는 원리: 게이트가 채널 전도대를 소스 가전자대 꼭대기 아래로 내리면, 그 사이 에너지 창에서
  소스 가전자대 전자가 채널 전도대로 터널링. 창 밖의 뜨거운 전자(페르미 꼬리)는 갭에 막혀요
  → 문턱 아래 기울기가 (kT/q) ln 10 = 60 mV/dec 보다 작아질 수 있음.
"""
import numpy as np

from .constants import G0, KT300, fermi
from .twoband import TwoBand1D

MATERIALS = {
    # Eg [eV], 2 밴드 유효질량 [m0], 출처
    "InAs": dict(Eg=0.354, m=0.023, src="문헌 (Γ 전자 질량)"),
    "GaAs (P1 강결합)": dict(Eg=1.55, m=0.0996, src="P1 Vogl sp3s* 복소 밴드에 맞춤"),
}


class TFET1D:
    def __init__(self, Eg, m, L_g=20.0, L_sd=10.0, lam=2.12, delta=0.05, onset=0.25, a=0.2, kT=KT300):
        self.Eg, self.m, self.L_g, self.L_sd, self.lam, self.delta, self.a, self.kT = Eg, m, L_g, L_sd, lam, delta, a, kT
        self.x = np.arange(int(round((2 * L_sd + L_g) / a)) + 1) * a
        self.UG0 = delta - Eg / 2 + onset          # V_G = onset 쯤에서 채널 E_c 가 소스 E_v 와 맞음

    def profile(self, VG, VD):
        Eg, d, lam, L = self.Eg, self.delta, self.lam, self.L_g
        US = Eg / 2 + d                            # 소스: E_v = U - Eg/2 = δ  (μ_S = 0)
        UD = -VD - Eg / 2 - d                      # 드레인: E_c = U + Eg/2 = μ_D - δ
        UG = self.UG0 - VG
        xc = np.clip(self.x - self.L_sd, 0, L)
        Uch = UG + ((US - UG) * np.sinh((L - xc) / lam) + (UD - UG) * np.sinh(xc / lam)) / np.sinh(L / lam)
        return np.where(self.x < self.L_sd, US, np.where(self.x > self.L_sd + L, UD, Uch))

    def current(self, VG, VD, nE=500):
        """전류 [μA] (와이어 한 모드, 스핀 포함)."""
        U = self.profile(VG, VD)
        dev = TwoBand1D(U, self.Eg, self.m, self.a)
        lo, hi = -VD - 12 * self.kT - 0.05, 12 * self.kT + 0.05
        E = np.linspace(lo, hi, nE)
        T = dev.transmission(E)
        return G0 * np.trapezoid(T * (fermi(E, 0.0, self.kT) - fermi(E, -VD, self.kT)), E) * 1e6, E, T
