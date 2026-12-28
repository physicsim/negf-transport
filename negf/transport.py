"""에너지 적분: 전류, 전하, 적응 에너지 격자.

Landauer (1D, 스핀 포함):   I = (2q/h) ∫ T(E) [f1 - f2] dE
Tsu-Esaki (3D 평면 소자, 가로 방향은 자유 전자, 질량 같음):
   J = (q m* kT / 2π² ħ³) ∫ T(E_z) ln[(1 + e^{(μ1 - E_z)/kT}) / (1 + e^{(μ2 - E_z)/kT})] dE_z
   가로 운동량을 적분하면 페르미 함수가 로그 "공급 함수" 로 바뀌어요.
"""
import numpy as np

from .constants import G0, KB_EV, RICHARDSON, fermi


def adaptive_grid(func, E0, E1, n0=201, tol=1e-3, max_pts=20000, min_dE=1e-7):
    """func(E) 가 선형 보간에서 tol 이상 벗어나는 구간을 반씩 나누는 격자.
    좁은 공명 피크 (폭 μeV) 를 균일 격자로 잡으려면 수십만 점이 필요해서 써요.
    반환: (E, func(E)) 정렬됨."""
    E = np.linspace(E0, E1, n0)
    F = np.asarray(func(E), float)
    while len(E) < max_pts:
        Em = 0.5 * (E[1:] + E[:-1])
        Fm = np.asarray(func(Em), float)
        bad = (np.abs(Fm - 0.5 * (F[1:] + F[:-1])) > tol * max(np.abs(F).max(), 1e-30)) & (np.diff(E) > min_dE)
        if not bad.any():
            break
        E = np.concatenate([E, Em[bad]])
        F = np.concatenate([F, Fm[bad]])
        o = np.argsort(E)
        E, F = E[o], F[o]
    return E, F


def landauer_current(E, T, mu1, mu2, kT):
    """1D 전류 [A] (스핀 포함)."""
    return G0 * np.trapezoid(T * (fermi(E, mu1, kT) - fermi(E, mu2, kT)), E)


def supply_function(E, mu1, mu2, kT):
    """Tsu-Esaki 공급 함수 kT·ln[(1+e^{(μ1-E)/kT})/(1+e^{(μ2-E)/kT})] [eV]."""
    a = np.logaddexp(0, (mu1 - E) / kT)
    b = np.logaddexp(0, (mu2 - E) / kT)
    return kT * (a - b)


def tsu_esaki_J(E, T, mu1, mu2, kT, m_eff):
    """전류 밀도 [A/cm²].
    q m kT/(2π²ħ³) ∫ T ln(..) dE = RICHARDSON · m* · ∫ T · [kT ln(..)] dE / kB²  (E, kT 를 eV 로)"""
    integ = np.trapezoid(T * supply_function(E, mu1, mu2, kT), E)   # [eV²]
    return RICHARDSON * m_eff * integ / KB_EV ** 2 * 1e-4


def sqrt_grid(E_bottom, E_top, n):
    """밴드 바닥 E_b 에서 1D 상태밀도가 1/sqrt(E - E_b) 로 발산하니
    u = sqrt(E - E_b) 에 대해 균일한 중점 격자를 써요. dE = 2u du 가 발산을 지우고,
    중점이라 E = E_b (그린 함수가 특이한 점) 를 밟지 않아요.
    반환: (E, w)  — ∫ g(E) dE ≈ Σ w_k g(E_k)"""
    du = np.sqrt(E_top - E_bottom) / n
    u = (np.arange(n) + 0.5) * du
    return E_bottom + u ** 2, 2 * u * du


def electron_density(dev, E, f1, f2, w=None):
    """자리별 전자 밀도 [1/nm] (스핀 포함): n_i = 2 ∫ dE/2π [A1_ii f1 + A2_ii f2] / a.
    f1, f2 는 E 와 같은 길이의 배열. w = 적분 가중치 (없으면 사다리꼴)."""
    A1 = np.empty((len(E), dev.N))
    A2 = np.empty((len(E), dev.N))
    for k, e in enumerate(E):
        A1[k], A2[k], _ = dev.spectral(e)
    integrand = A1 * f1[:, None] + A2 * f2[:, None]
    integral = np.trapezoid(integrand, E, axis=0) if w is None else w @ integrand
    return 2 * integral / (2 * np.pi) / dev.a


def density(dev, mu1, mu2, kT, n=1500):
    """바이어스가 걸린 소자의 전자 밀도 [1/nm] (스핀 포함).

    접촉 1 이 채우는 상태 A1 은 E > U_L 에서만 있고 (Γ1 = 0 아래), 접촉 2 는 E > U_R.
    그래서 접촉마다 자기 밴드 바닥에서 시작하는 sqrt 격자로 따로 적분해요.
    주의: 두 접촉 밴드 바닥보다 아래에 있는 진짜 속박 상태는 어느 접촉과도
    연결되지 않아 (Γ = 0) 이 식으로는 채워지지 않아요. 산란이 없으면 생기는 NEGF 의 한계."""
    top = max(mu1, mu2) + 25 * kT
    n_out = np.zeros(dev.N)
    for which, Ub, mu in ((0, dev.U_L, mu1), (1, dev.U_R, mu2)):
        if top <= Ub:
            continue
        E, w = sqrt_grid(Ub, top, n)
        A = np.array([dev.spectral(e)[which] for e in E])
        n_out += 2 * (w * fermi(E, mu, kT)) @ A / (2 * np.pi) / dev.a
    return n_out


BATCH = True      # False 면 에너지마다 따로 (2/3 성능 비교용)


def density_weighted(dev, occ1, occ2, top, n=400):
    """일반화된 밀도: n_i = ∫ dE/2π [A1_ii occ1(E) + A2_ii occ2(E)] / a   (스핀·골짜기 계수 미포함).
    occ1, occ2 는 E 배열을 받는 함수 (1D 면 페르미 함수, 2D 소자면 가로 적분 N_z)."""
    out = np.zeros(dev.N)
    for which, Ub, occ in ((0, dev.U_L, occ1), (1, dev.U_R, occ2)):
        if top <= Ub:
            continue
        E, w = sqrt_grid(Ub, top, n)
        if BATCH and hasattr(dev, "spectral_batch"):
            A = dev.spectral_batch(E)[which]
        else:
            A = np.array([dev.spectral(e)[which] for e in E])
        out += (w * occ(E)) @ A / (2 * np.pi) / dev.a
    return out
