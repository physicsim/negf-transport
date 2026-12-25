"""1D 자기일관 포아송-NEGF: n+ / 채널 / n+ 나노와이어 (선택: 게이트).

전위 φ(x) [V], 전자 퍼텐셜 에너지 U = -φ [eV] (전도대 바닥, 소스 페르미 준위 = 0 기준).

포아송 (단면적 A 의 와이어, 1D 로 근사):
  φ'' - g(x) (φ - φ_G) / λ² = -(K/ε_r) [N_D(x) - n(x)],   K = q/ε0 = 18.095 V·nm
  n = n_1D / A [1/nm³],  n_1D = NEGF 전자 밀도 (스핀 포함, 1/nm)
  g(x) = 1 인 곳(채널) 에서만 게이트가 붙음. λ = 자연 길이 (2중 게이트면
  λ = sqrt(ε_si t_si t_ox / 2ε_ox)): 2D 정전기를 1D 로 줄인 근사 (Yan 1992).
경계 (bc):
  "neumann" (기본): 양 끝에서 전기장 0. 끝의 전위는 전하 중성이 되도록 스스로 정해져요.
     탄도 소자의 소스에는 드레인에서 오는 전자가 없어 (평형 대비) 전자가 모자라는데,
     전위가 떠 있으면 전도대가 조금 내려가 중성을 맞춰요 (nanoMOS 방식).
  "dirichlet": 소스 φ_S (평형 중성값), 드레인 φ_S + V_D 로 고정. 바이어스에서 소스가
     중성을 못 맞춰 비물리적인 전위 우물이 생겨요 (day07 노트). 선형 포아송은 이쪽만 가능
     (노이만 + 고정 전하는 해가 하나로 정해지지 않음).

자기일관 반복 (x = φ):
  1. U = -φ 로 NEGF → n
  2. 포아송으로 새 φ:
     - 선형: n 을 고정하고 풀기. 전하가 전위에 지수적으로 민감한 걸 모르니 과하게 움직임.
     - 비선형 (예측자-수정자, Trellakis 1997): NEGF 전하가 '국소 평형' 이라고 보고
       n(φ) ≈ N_1D F_{-1/2}(η0 + (φ - φ_old)/V_T),  η0 = NEGF 전하에 맞춘 국소 페르미 준위
       로 두고 뉴턴. 전위가 오르면 전자가 늘어 다시 끌어내린다는 '되먹임' 을 포아송 안에 넣음.
       (볼츠만 n0·exp(Δφ/V_T) 를 쓰면 축퇴된 n+ 영역에서 dn/dφ 를 수십 배 과대평가해
        수렴이 아주 느려져요: day07 노트)
  3. 혼합 (단순 / Anderson) → 1 로
"""
import numpy as np
from scipy.linalg import solve_banded

from .chain import Device1D, cell_average
from .constants import KT300, G0, fermi
from .transport import density

K_Q = 18.0951  # q/ε0 [V nm]


class Wire1D:
    def __init__(self, L_s=10.0, L_ch=20.0, L_d=10.0, a=0.2, m=0.19, area=9.0,
                 N_sd=0.1, N_ch=0.0, eps=11.7, lam=None, phi_ms=0.0, kT=KT300, n_energy=600, bc="neumann"):
        self.bc = bc
        self.a, self.m, self.area, self.eps, self.kT = a, m, area, eps, kT
        self.L = L_s + L_ch + L_d
        self.x = np.arange(int(round(self.L / a)) + 1) * a
        self.N = len(self.x)
        step = lambda x: np.where((x > L_s) & (x < L_s + L_ch), N_ch, N_sd)
        self.ND = cell_average(step, self.x, a)            # [1/nm³]
        self.gate = cell_average(lambda x: ((x > L_s) & (x < L_s + L_ch)).astype(float), self.x, a)
        self.lam, self.phi_ms = lam, phi_ms
        self.n_energy = n_energy
        self.phi_S = self._neutral_phi(N_sd)

    # ---- 전하 중성 전위 ----
    def _n1d_uniform(self, U):
        """균일한 와이어 (U 일정) 의 평형 밀도 [1/nm], 정확한 격자 적분."""
        from .chain import Device1D as D
        dev = D(np.full(5, U), self.m, self.a)
        return density(dev, 0.0, 0.0, self.kT, n=400)[2]

    def _neutral_phi(self, Nd):
        lo, hi = -1.0, 1.5        # φ 범위 [V]: U = -φ
        target = Nd * self.area
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if self._n1d_uniform(-mid) < target:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    # ---- NEGF ----
    def device(self, phi):
        return Device1D(-phi, self.m, self.a)

    def electron_density(self, phi, VD):
        """n [1/nm³]."""
        return density(self.device(phi), 0.0, -VD, self.kT, n=self.n_energy) / self.area

    def current(self, phi, VD, nE=3000):
        """와이어 전류 [A] (스핀 포함, 탄도)."""
        dev = self.device(phi)
        lo = min(dev.U_L, dev.U_R) + 1e-6
        E = np.linspace(lo, 25 * self.kT, nE)
        T = dev.transmission(E)
        return G0 * np.trapezoid(T * (fermi(E, 0.0, self.kT) - fermi(E, -VD, self.kT)), E)

    # ---- 포아송 ----
    def _phi_gate(self, VG):
        return VG - self.phi_ms

    def poisson(self, n0, phi0, VD, VG=0.0, nonlinear=True, predictor="fermi", tol=1e-10, max_iter=50):
        """전하 n0 (전위 phi0 에서 계산된) 로 포아송을 풀어 새 φ.
        nonlinear: 예측자 "fermi" (F_{-1/2}) 또는 "boltzmann" (n0 e^{Δφ/V_T}) 로 n(φ) 를 두고 뉴턴."""
        from .fermi import fd_m12_fast, fd_m12_inv, fd_m32_fast, transverse_factor
        Nc = 2 * transverse_factor(self.m, self.kT) / self.area      # 1D 유효 상태밀도 [1/nm³]
        eta0 = fd_m12_inv(np.maximum(n0, 1e-30) / Nc)
        a2, N = self.a ** 2, self.N
        c = K_Q / self.eps
        g = self.gate / self.lam ** 2 if self.lam else np.zeros(N)
        pg = self._phi_gate(VG)
        phi = phi0.copy()
        dirichlet = self.bc == "dirichlet" or not nonlinear
        if dirichlet:
            phi[0], phi[-1] = self.phi_S, self.phi_S + VD
        VT = self.kT
        for it in range(max_iter):
            if not nonlinear:
                n, dn = n0, np.zeros(N)
            elif predictor == "boltzmann":
                n = n0 * np.exp(np.clip((phi - phi0) / VT, -60, 60))
                dn = n / VT
            else:
                eta = eta0 + (phi - phi0) / VT
                n, dn = Nc * fd_m12_fast(eta), Nc * fd_m32_fast(eta) / VT
            pad = np.concatenate([[phi[1]], phi, [phi[-2]]])          # 노이만: 거울 대칭 유령점
            F = (pad[2:] - 2 * phi + pad[:-2]) / a2 - g * (phi - pg) + c * (self.ND - n)
            ab = np.zeros((3, N))
            ab[1] = -2 / a2 - g - c * dn
            ab[0, 1:] = 1 / a2           # 위 대각 (i, i+1)
            ab[2, :-1] = 1 / a2          # 아래 대각 (i+1, i)
            ab[0, 1] = 2 / a2            # 첫 행: 유령점 φ_{-1} = φ_1
            ab[2, -2] = 2 / a2           # 끝 행
            if dirichlet:
                F[0] = F[-1] = 0.0
                ab[1, 0] = ab[1, -1] = 1.0
                ab[0, 1] = 0.0
                ab[2, -2] = 0.0
            d = solve_banded((1, 1), ab, -F)
            phi += d
            if np.abs(d).max() < tol or not nonlinear:
                break
        return phi

    def initial_guess(self, VD, VG=0.0):
        phi = np.full(self.N, self.phi_S)
        if self.lam:
            phi = np.where(self.gate > 0.5, self._phi_gate(VG), phi)
        return phi + VD * self.x / self.L

    def solve(self, VD=0.0, VG=0.0, nonlinear=True, mixer=None, tol=1e-5, max_iter=300, phi0=None,
              predictor="fermi", verbose=False):
        """반환: dict(phi, n, history=[max|G(φ)-φ|], converged, iterations)."""
        from .mixing import SimpleMixer
        mixer = mixer or SimpleMixer(1.0)
        phi = self.initial_guess(VD, VG) if phi0 is None else phi0.copy()
        pin = self.bc == "dirichlet" or not nonlinear
        if pin:
            phi[0], phi[-1] = self.phi_S, self.phi_S + VD
        hist = []
        for it in range(1, max_iter + 1):
            n = self.electron_density(phi, VD)
            new = self.poisson(n, phi, VD, VG, nonlinear=nonlinear, predictor=predictor)
            r = np.abs(new - phi).max()
            hist.append(r)
            if verbose:
                print(it, r)
            if not np.isfinite(r) or r > 50:
                break
            if r < tol:
                phi = new
                break
            phi = mixer(phi, new)
            if pin:
                phi[0], phi[-1] = self.phi_S, self.phi_S + VD
        conv = bool(hist and hist[-1] < tol)
        return {"phi": phi, "n": self.electron_density(phi, VD) if conv else None,
                "history": hist, "converged": conv, "iterations": len(hist)}
