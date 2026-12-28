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

골짜기 (valleys): 기본은 실리콘 (100) 웨이퍼의 '바닥 골짜기' 2 개만
  (가둠 질량 m_y = 0.916 → 가장 낮은 부대역, 수송·폭 질량 m_x = m_z = 0.19).
  valleys=si_valleys(...) 로 6 개 전부 (1/26).
"""
import json
import pathlib
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .chain import Device1D, cell_average
from .constants import G0, HB2M0, KT300
from .fermi import n_transverse, transverse_factor
from .mixing import AndersonMixer
from .transport import density_weighted, sqrt_grid

K_Q = 18.0951  # q/ε0 [V nm]

SI_EXP = {"m_l": 0.916, "m_t": 0.19}


def load_si_masses(path=None):
    """P1 (semi-dft) 15 단계의 results/si/effmass_model.json 이 있으면 DFT 질량, 없으면 실험값.
    찾는 곳: path, params/si_effmass_model.json"""
    root = pathlib.Path(__file__).resolve().parents[1]
    for p in ([pathlib.Path(path)] if path else []) + [root / "params" / "si_effmass_model.json"]:
        if p.exists():
            d = json.loads(p.read_text())
            return {"m_l": d["masses_dft"]["m_l"], "m_t": d["masses_dft"]["m_t"], "source": f"P1 DFT ({p.name})"}
    return {**SI_EXP, "source": "실험값"}


def si_valleys(m_l=0.916, m_t=0.19, which="all"):
    """(001) 웨이퍼, x = [100] 수송, y = [001] 가둠, z = [010] 폭.
    골짜기 한 쌍마다 (m_x, m_y, m_z, 겹침 수):
      ±[001] (Δ2): 가둠 방향이 길이 방향 → m_y = m_l (무거움, 낮은 부대역)
      ±[100]     : 수송 방향이 길이 방향 → m_x = m_l (전류에 무거움)
      ±[010]     : 폭 방향이 길이 방향  → m_z = m_l"""
    v = [dict(name="Δ2 [001]", m_x=m_t, m_y=m_l, m_z=m_t, g=2)]
    if which == "all":
        v += [dict(name="Δ4 [100]", m_x=m_l, m_y=m_t, m_z=m_t, g=2),
              dict(name="Δ4 [010]", m_x=m_t, m_y=m_t, m_z=m_l, g=2)]
    return v


class DGMOSFET:
    def __init__(self, L_g=10.0, L_sd=10.0, T_si=3.0, t_ox=1.0, dx=0.25, dy=0.25,
                 N_sd=0.1, eps_si=11.7, eps_ox=3.9, phi_ms=0.35,
                 m_x=0.19, m_y=0.916, m_z=0.19, g_v=2, n_sub=3, kT=KT300, n_energy=300, valleys=None):
        self.L_g, self.L_sd, self.T_si, self.t_ox = L_g, L_sd, T_si, t_ox
        self.dx, self.dy = dx, dy
        self.Lx = 2 * L_sd + L_g
        self.Ly = T_si + 2 * t_ox
        self.x = np.arange(int(round(self.Lx / dx)) + 1) * dx
        self.y = np.arange(int(round(self.Ly / dy)) + 1) * dy
        self.Nx, self.Ny = len(self.x), len(self.y)
        self.valleys = valleys or [dict(name="Δ2", m_x=m_x, m_y=m_y, m_z=m_z, g=g_v)]
        v0 = self.valleys[0]
        self.m_x, self.m_y, self.m_z, self.g_v, self.n_sub = v0["m_x"], v0["m_y"], v0["m_z"], v0["g"], n_sub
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
        # 골짜기가 여러 개면 상태밀도를 모두 더해요. 가장 낮은 골짜기만 쓰면 축퇴된 소스·드레인에서
        # dn/dφ 를 과소평가해 반복이 진동해요 (day13 노트). 예측자는 속도에만 영향.
        # 또 축퇴 영역에서는 부대역 여러 개가 차니 n_sub 배. 비축퇴(채널)에서는 dn/dφ = n/V_T 라 이 값과 무관.
        self.Nc2 = n_sub * sum(v["g"] * np.sqrt(v["m_x"] * v["m_z"]) for v in self.valleys) * kT / (np.pi * 2 * HB2M0) / T_si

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
    def subbands(self, phi, m_y=None):
        """x 마다 실리콘 안 y 방향 고유값·고유벡터. 반환 E (Nx, n_sub), chi2 (Nx, n_sub, len(jsi))."""
        t = HB2M0 / ((m_y or self.m_y) * self.dy ** 2)
        M = len(self.jsi)
        T = np.diag(np.full(M, 2 * t)) - t * (np.eye(M, k=1) + np.eye(M, k=-1))
        E = np.empty((self.Nx, self.n_sub))
        chi2 = np.empty((self.Nx, self.n_sub, M))
        for i in range(self.Nx):
            w, v = np.linalg.eigh(T + np.diag(-phi[i, self.jsi]))
            E[i], chi2[i] = w[: self.n_sub], (v[:, : self.n_sub] ** 2).T
        return E, chi2

    # ---------------- 전하와 전류 ----------------
    def charge(self, phi, VD, per_valley=False):
        """전자 밀도 n(x, y) [1/nm³]. per_valley=True 면 골짜기별 목록도 반환."""
        muS, muD = 0.0, -VD
        top = max(muS, muD) + 20 * self.kT
        n = np.zeros((self.Nx, self.Ny))
        parts = []
        for v in self.valleys:
            E, chi2 = self.subbands(phi, v["m_y"])
            nz1 = lambda e, mz=v["m_z"]: n_transverse(muS, e, mz, self.kT)
            nz2 = lambda e, mz=v["m_z"]: n_transverse(muD, e, mz, self.kT)
            nv = np.zeros((self.Nx, self.Ny))
            for k in range(self.n_sub):
                if E[:, k].min() > top + 0.2:        # 너무 높은 부대역은 건너뜀
                    continue
                dev = Device1D(E[:, k], v["m_x"], self.dx)
                nk = 2 * v["g"] * density_weighted(dev, nz1, nz2, top, self.n_energy)   # [1/nm²]
                nv[:, self.jsi] += nk[:, None] * chi2[:, k, :] / self.dy
            n += nv
            parts.append(nv)
        return (n, parts) if per_valley else n

    def current(self, phi, VD, nE=1500, per_valley=False):
        """드레인 전류 [μA/μm] (탄도). I/W = Σ_골짜기 g_v (2q/h) Σ_n ∫ T_n [N_z(μS - E) - N_z(μD - E)] dE"""
        out = []
        for v in self.valleys:
            E_sub, _ = self.subbands(phi, v["m_y"])
            tot = 0.0
            for k in range(self.n_sub):
                dev = Device1D(E_sub[:, k], v["m_x"], self.dx)
                lo = max(dev.U_L, dev.U_R) + 1e-6
                if E_sub[:, k].max() > 30 * self.kT:          # 장벽이 μ_S 보다 30 kT 위: 무시
                    continue
                E = np.linspace(lo, 25 * self.kT + max(0, lo), nE)
                T = dev.spectral_batch(E)[2]
                supply = n_transverse(0.0, E, v["m_z"], self.kT) - n_transverse(-VD, E, v["m_z"], self.kT)
                tot += np.trapezoid(T * supply, E)
            out.append(v["g"] * G0 * tot * 1e9)          # A/nm → A/m = μA/μm
        return (sum(out), out) if per_valley else sum(out)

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
