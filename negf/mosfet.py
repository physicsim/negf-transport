"""2D 2중 게이트 초박막(UTB) MOSFET: 2D 포아송 + 모드 공간 NEGF 자기일관.

단면 (x: 수송, y: 두께), 폭 방향 z 는 무한 (전류는 폭 1 μm 당).
  y:  [산화막 t_ox][실리콘 T_si][산화막 t_ox],  위·아래 게이트는 채널 구간 x ∈ [L_sd, L_sd + L_g] 에만
  x:  [소스 n+ L_sd][채널 (도핑 없음) L_g][드레인 n+ L_sd]

모드 공간 (uncoupled mode space):
  1. x 마다 y 방향 슈뢰딩거 (실리콘 안, 산화막 경계는 딱딱한 벽):
       [-ħ²/2m_y d²/dy² + U(x,y)] χ_n = E_n(x) χ_n,   U = -φ
  2. 부대역 n 마다 x 방향 1D NEGF (퍼텐셜 E_n(x), 수송 질량 m_x).
     가로(z) 는 해석적 적분: 페르미 함수 → N_z(μ - E) (negf/fermi.py)
  3. 전자 밀도 n(x,y) = Σ_n n_n(x) |χ_n(x,y)|² / dy
  4. 2D 포아송 (비선형 예측자) → 새 φ.  1 로 (Anderson 혼합)
  부대역 사이 결합(모드 섞임)은 무시: 단면이 x 에 따라 천천히 변할 때 맞아요 (day09 에서 확인).

실리콘 (100) 웨이퍼의 '바닥 골짜기' 2 개만: 가둠 질량 m_y = 0.916 (무거움 → 가장 낮은 부대역),
수송·폭 질량 m_x = m_z = 0.19. 나머지 4 개 골짜기 (m_y = 0.19) 는 1/26 에 추가.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .chain import Device1D, cell_average
from .constants import G0, HB2M0, KT300
from .fermi import n_transverse, transverse_factor
from .mixing import AndersonMixer
from .transport import density_weighted, sqrt_grid

K_Q = 18.0951  # q/ε0 [V nm]


class DGMOSFET:
    def __init__(self, L_g=10.0, L_sd=10.0, T_si=3.0, t_ox=1.0, dx=0.25, dy=0.25,
                 N_sd=0.1, eps_si=11.7, eps_ox=3.9, phi_ms=0.35,
                 m_x=0.19, m_y=0.916, m_z=0.19, g_v=2, n_sub=3, kT=KT300, n_energy=300):
        self.L_g, self.L_sd, self.T_si, self.t_ox = L_g, L_sd, T_si, t_ox
        self.dx, self.dy = dx, dy
        self.Lx = 2 * L_sd + L_g
        self.Ly = T_si + 2 * t_ox
        self.x = np.arange(int(round(self.Lx / dx)) + 1) * dx
        self.y = np.arange(int(round(self.Ly / dy)) + 1) * dy
        self.Nx, self.Ny = len(self.x), len(self.y)
        self.m_x, self.m_y, self.m_z, self.g_v, self.n_sub = m_x, m_y, m_z, g_v, n_sub
        self.kT, self.phi_ms, self.n_energy = kT, phi_ms, n_energy
        self.eps_si, self.eps_ox = eps_si, eps_ox
        # 실리콘 안쪽 y 노드 (경계 노드는 파동함수 0)
        self.jsi = np.where((self.y > t_ox + 1e-9) & (self.y < t_ox + T_si - 1e-9))[0]
        # 도핑 (x 방향 칸 평균), 실리콘 노드에만
        nd_x = cell_average(lambda x: np.where((x > L_sd) & (x < L_sd + L_g), 0.0, N_sd), self.x, dx)
        self.ND = np.zeros((self.Nx, self.Ny))
        self.ND[:, self.jsi] = nd_x[:, None]
        self.gate_x = (self.x >= L_sd - 1e-9) & (self.x <= L_sd + L_g + 1e-9)
        self._build_poisson()
        # 1D 상태밀도 (2D 부대역) 예측자용: n ≈ Nc2 ln(1 + e^η) / T_si
        self.Nc2 = g_v * np.sqrt(m_x * m_z) * kT / (np.pi * 2 * HB2M0) / T_si    # [1/nm³]

    # ---------------- 포아송 ----------------
    def _build_poisson(self):
        Nx, Ny, dx, dy = self.Nx, self.Ny, self.dx, self.dy
        yc = 0.5 * (self.y[:-1] + self.y[1:])
        is_si = (yc > self.t_ox) & (yc < self.t_ox + self.T_si)
        eps_c = np.where(is_si, self.eps_si, self.eps_ox)               # 칸 (i, j) 의 ε, j 에만 의존
        idx = lambda i, j: i * Ny + j
        rows, cols, vals = [], [], []
        area = np.zeros((Nx, Ny))                                        # 노드 제어부피 중 실리콘 넓이
        for i in range(Nx):
            for j in range(Ny):
                for ci in (i - 1, i):
                    for cj in (j - 1, j):
                        if 0 <= ci < Nx - 1 and 0 <= cj < Ny - 1 and is_si[cj]:
                            area[i, j] += 0.25 * dx * dy
        def link(i1, j1, i2, j2, w):
            a, b = idx(i1, j1), idx(i2, j2)
            rows.extend([a, a, b, b]); cols.extend([b, a, a, b]); vals.extend([w, -w, w, -w])
        for i in range(Nx - 1):          # x 방향 결합: 위아래 칸의 ε · dy/2
            for j in range(Ny):
                e = (eps_c[j - 1] if j > 0 else 0) * dy / 2 + (eps_c[j] if j < Ny - 1 else 0) * dy / 2
                link(i, j, i + 1, j, e / dx)
        for i in range(Nx):              # y 방향 결합: 좌우 칸
            for j in range(Ny - 1):
                wx = (dx / 2 if i > 0 else 0) + (dx / 2 if i < Nx - 1 else 0)
                link(i, j, i, j + 1, eps_c[j] * wx / dy)
        self.Lap = sp.csr_matrix((vals, (rows, cols)), shape=(Nx * Ny, Nx * Ny))
        self.area = area.ravel()
        gate = np.zeros((Nx, Ny), bool)
        gate[self.gate_x, 0] = gate[self.gate_x, -1] = True
        self.dirichlet = gate.ravel()

    def poisson(self, n0, phi0, VG, tol=1e-9, max_iter=40):
        """비선형 포아송: n(φ) = Nc2 ln(1 + e^{η0 + (φ - φ0)/V_T}),  η0 는 n0 에 맞춘 값."""
        VT, Nc = self.kT, self.Nc2
        n0, phi = n0.ravel(), phi0.ravel().copy()
        x0 = np.maximum(n0, 1e-30) / Nc
        eta0 = np.where(x0 > 30, x0, np.log(np.expm1(np.minimum(x0, 30))))
        nd, D = self.ND.ravel(), self.dirichlet
        phi[D] = VG - self.phi_ms
        free = ~D
        for _ in range(max_iter):
            eta = eta0 + (phi - phi0.ravel()) / VT
            n = Nc * np.logaddexp(0, eta)
            dn = Nc / (1 + np.exp(-np.clip(eta, -700, 700))) / VT
            Fv = self.Lap @ phi + K_Q * self.area * (nd - n)
            J = self.Lap - sp.diags(K_Q * self.area * dn)
            d = np.zeros_like(phi)
            d[free] = spla.spsolve(J[free][:, free].tocsc(), -Fv[free])
            phi += d
            if np.abs(d).max() < tol:
                break
        return phi.reshape(self.Nx, self.Ny)

    # ---------------- 부대역 ----------------
    def subbands(self, phi):
        """x 마다 실리콘 안 y 방향 고유값·고유벡터. 반환 E (Nx, n_sub), chi2 (Nx, n_sub, len(jsi))."""
        t = HB2M0 / (self.m_y * self.dy ** 2)
        M = len(self.jsi)
        T = np.diag(np.full(M, 2 * t)) - t * (np.eye(M, k=1) + np.eye(M, k=-1))
        E = np.empty((self.Nx, self.n_sub))
        chi2 = np.empty((self.Nx, self.n_sub, M))
        for i in range(self.Nx):
            w, v = np.linalg.eigh(T + np.diag(-phi[i, self.jsi]))
            E[i], chi2[i] = w[: self.n_sub], (v[:, : self.n_sub] ** 2).T
        return E, chi2

    # ---------------- 전하와 전류 ----------------
    def charge(self, phi, VD):
        """전자 밀도 n(x, y) [1/nm³]."""
        E, chi2 = self.subbands(phi)
        muS, muD = 0.0, -VD
        top = max(muS, muD) + 20 * self.kT
        nz1 = lambda e: n_transverse(muS, e, self.m_z, self.kT)
        nz2 = lambda e: n_transverse(muD, e, self.m_z, self.kT)
        n = np.zeros((self.Nx, self.Ny))
        for k in range(self.n_sub):
            dev = Device1D(E[:, k], self.m_x, self.dx)
            nk = 2 * self.g_v * density_weighted(dev, nz1, nz2, top, self.n_energy)   # [1/nm²]
            n[:, self.jsi] += nk[:, None] * chi2[:, k, :] / self.dy
        return n

    def current(self, phi, VD, nE=1500):
        """드레인 전류 [μA/μm] (탄도). I/W = g_v (2q/h) Σ_n ∫ T_n [N_z(μS - E) - N_z(μD - E)] dE"""
        E_sub, _ = self.subbands(phi)
        tot = 0.0
        for k in range(self.n_sub):
            dev = Device1D(E_sub[:, k], self.m_x, self.dx)
            lo = max(dev.U_L, dev.U_R) + 1e-6
            E = np.linspace(lo, 25 * self.kT + max(0, lo), nE)
            T = dev.transmission(E)
            supply = n_transverse(0.0, E, self.m_z, self.kT) - n_transverse(-VD, E, self.m_z, self.kT)
            tot += np.trapezoid(T * supply, E)
        return self.g_v * G0 * tot * 1e9          # A/nm → A/m = μA/μm

    # ---------------- 자기일관 ----------------
    def initial_guess(self, VG, VD):
        phi_sd = 0.25          # n+ 소스의 대략적 전위 (E_C 가 E_F 아래 약 0.25 eV)
        px = np.where(self.gate_x, VG - self.phi_ms, phi_sd) + VD * (self.x >= self.L_sd + self.L_g)
        px = np.convolve(np.pad(px, 8, mode="edge"), np.ones(17) / 17, mode="valid")
        return np.repeat(px[:, None], self.Ny, axis=1)

    def solve(self, VG, VD, phi0=None, tol=1e-4, max_iter=150, mixer=None, verbose=False):
        mixer = mixer or AndersonMixer(beta=1.0, memory=5, restart=1.5)
        phi = self.initial_guess(VG, VD) if phi0 is None else phi0.copy()
        hist = []
        for it in range(1, max_iter + 1):
            n = self.charge(phi, VD)
            new = self.poisson(n, phi, VG)
            r = np.abs(new - phi).max()
            hist.append(r)
            if verbose:
                print(it, f"{r:.2e}")
            if r < tol or not np.isfinite(r):
                phi = new
                break
            phi = mixer(phi.ravel(), new.ravel()).reshape(phi.shape)
        conv = bool(hist[-1] < tol)
        return {"phi": phi, "converged": conv, "iterations": len(hist), "history": hist}
