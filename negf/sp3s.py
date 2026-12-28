"""P1 (semi-dft) 의 sp3s* 강결합 모델 → 복소 밴드구조.

P1 의 semidft/tb.py 와 같은 해밀토니안 (Vogl, Hjalmarson, Dow, J. Phys. Chem. Solids 44, 365 (1983)).
기저: 원자마다 s, px, py, pz, s* → 원자 2 개 기본셀에 10 × 10.

복소 밴드: 갭 안 에너지에서는 실수 k 해가 없고 k = iκ (감쇠파) 만 있어요.
터널링 확률 ~ exp(-2 ∫ κ dx) 라서 κ(E) 가 대역간 터널링을 정해요.

[001] 방향 (k = (0, 0, k_z), 가로 k = 0):
  최근접 4 개 중 d_z = +a/4 (j = 1, 4), -a/4 (j = 2, 3) → 위상 z = e^{i π k_z / 2}  (k_z: 2π/a 단위)
  H(z) = H0 + Hp z + Hm / z     (실수 k 에서 Hm = Hp^T)
  det[E - H(z)] = 0  →  이차 고유값 문제  Hp z² - (E - H0) z + Hm = 0  →  20 × 20 일반화 고유값
"""
import numpy as np
from scipy.linalg import eig

VOGL = {
    "Si": dict(Esa=-4.2000, Epa=1.7150, Essa=6.6850, Esc=-4.2000, Epc=1.7150, Essc=6.6850,
               Vss=-8.3000, Vxx=1.7150, Vxy=4.5750, Vsapc=5.7292, Vscpa=5.7292,
               Vssapc=5.3749, Vpassc=5.3749),
    "GaAs": dict(Esa=-8.3431, Epa=1.0414, Essa=8.5914, Esc=-2.6569, Epc=3.6686, Essc=6.7386,
                 Vss=-6.4513, Vxx=1.9546, Vxy=5.0779, Vsapc=4.4800, Vscpa=5.7839,
                 Vssapc=4.8422, Vpassc=4.8077),
}
LATTICE_NM = {"Si": 0.5431, "GaAs": 0.5653}

D = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], float) / 4.0
N = D / np.linalg.norm(D[0])
S, X, Y, Z, SS = range(5)


def _bond_block(P, n):
    pi = (P["Vxx"] - P["Vxy"]) / 4.0
    sig = (P["Vxx"] + 2 * P["Vxy"]) / 4.0
    r3 = np.sqrt(3) / 4.0
    t = dict(ss=P["Vss"] / 4.0, sp=r3 * P["Vsapc"], ps=r3 * P["Vscpa"], ssp=r3 * P["Vssapc"], pss=r3 * P["Vpassc"])
    T = np.zeros((5, 5))
    T[S, S] = t["ss"]
    for i, ax in enumerate((X, Y, Z)):
        T[S, ax] = n[i] * t["sp"]
        T[SS, ax] = n[i] * t["ssp"]
        T[ax, S] = -n[i] * t["ps"]
        T[ax, SS] = -n[i] * t["pss"]
        for j, bx in enumerate((X, Y, Z)):
            T[ax, bx] = n[i] * n[j] * (sig - pi) + (i == j) * pi
    return T


def onsite(P):
    H0 = np.zeros((10, 10))
    H0[:5, :5] = np.diag([P["Esa"], P["Epa"], P["Epa"], P["Epa"], P["Essa"]])
    H0[5:, 5:] = np.diag([P["Esc"], P["Epc"], P["Epc"], P["Epc"], P["Essc"]])
    return H0


def hamiltonian(k, P):
    """k: 데카르트, 2π/a 단위 (P1 과 같은 관례)."""
    H = onsite(P).astype(complex)
    HAC = sum(np.exp(2j * np.pi * np.asarray(k) @ d) * _bond_block(P, n) for d, n in zip(D, N))
    H[:5, 5:] = HAC
    H[5:, :5] = HAC.conj().T
    return H


def z_split(P):
    """H(z) = H0 + Hp z + Hm / z  ([001], 가로 k = 0)."""
    Bp = _bond_block(P, N[0]) + _bond_block(P, N[3])      # d_z = +1/4
    Bm = _bond_block(P, N[1]) + _bond_block(P, N[2])      # d_z = -1/4
    Hp = np.zeros((10, 10)); Hm = np.zeros((10, 10))
    Hp[:5, 5:], Hp[5:, :5] = Bp, Bm.T
    Hm[:5, 5:], Hm[5:, :5] = Bm, Bp.T
    return onsite(P), Hp, Hm


def complex_kz(E, P):
    """에너지 E 에서 det[E - H(z)] = 0 의 모든 k_z (2π/a 단위, 복소). 무한대·0 인 z 는 버림."""
    H0, Hp, Hm = z_split(P)
    n = 10
    A = np.block([[np.zeros((n, n)), np.eye(n)], [-Hm, E * np.eye(n) - H0]])
    B = np.block([[np.eye(n), np.zeros((n, n))], [np.zeros((n, n)), Hp]])
    z = eig(A, B, right=False)
    z = z[np.isfinite(z) & (np.abs(z) > 1e-8) & (np.abs(z) < 1e8)]
    return -1j * np.log(z) * 2 / np.pi                    # z = e^{iπk/2}


def gamma_gap(P):
    """Γ 에서 가전자대 꼭대기, 전도대 바닥."""
    w = np.linalg.eigvalsh(hamiltonian([0, 0, 0], P))
    return w[3], w[4]


def kappa_gap(E_list, P, a_nm):
    """갭 안 에너지마다 가장 작은 감쇠 상수 κ = min|Im k| [1/nm] (Γ 근처의 실수부 작은 가지).
    Γ 갭을 잇는 가지는 Re k ≈ 0 이라 그쪽에서 고름."""
    out = []
    for E in E_list:
        k = complex_kz(E, P)
        k = k[np.abs(k.real) < 0.05]                       # Γ 근처 가지
        k = k[np.abs(k.imag) > 1e-9]
        out.append(np.abs(k.imag).min() * 2 * np.pi / a_nm if len(k) else np.nan)
    return np.array(out)
