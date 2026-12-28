"""재귀 그린 함수 (RGF) — 블록 삼중대각 소자.

소자를 x 방향 조각(slice) N 개로 나누고, 조각마다 가로 격자점 M 개.
  M = E - H - Σ  는 블록 삼중대각:  대각 블록 D_i (M×M),  비대각 C_i = M_{i,i+1}, B_i = M_{i+1,i}
  전체를 직접 역행렬하면 O((NM)³), RGF 는 O(N M³).

필요한 것은 (1D 에서와 같이) G 의 첫 블록 열과 끝 블록 열뿐:
  오른쪽 연결 g^R_i = [D_i - C_i g^R_{i+1} B_i]^{-1},   g^R_{N-1} = D_{N-1}^{-1}
  G_{00} = g^R_0,   G_{i+1,0} = -g^R_{i+1} B_i G_{i,0}
  왼쪽 연결 g^L_i = [D_i - B_{i-1} g^L_{i-1} C_{i-1}]^{-1},  g^L_0 = D_0^{-1}
  G_{N-1,N-1} = g^L_{N-1},   G_{i-1,N-1} = -g^L_{i-1} C_{i-1} G_{i,N-1}
  T = Tr[Γ_R G_{N-1,0} Γ_L G_{N-1,0}†]
  A1_ii = G_{i0} Γ_L G_{i0}†,  A2_ii = G_{i,N-1} Γ_R G_{i,N-1}†   (대각 원소만)

접촉 자기에너지: 접촉이 x 방향으로 균일하고 조각 사이 결합이 -t·I 이면
조각 해밀토니안 H00 = V diag(ε_n) V† 의 모드마다 1D 사슬이 돼서
  Σ = V diag(Σ_1D(E - ε_n)) V†    (정확, 반복 없음)
일반 결합에는 Sancho-Rubio 반복 (검증용으로 같이 둠).
"""
import numpy as np

from .chain import lead_self_energy


def lead_sigma_modes(E, H00, t):
    """균일 접촉 (조각 H00, 조각 사이 결합 -t I) 의 표면 자기에너지 (M×M)."""
    eps, V = np.linalg.eigh(H00)
    # 각 모드: 자리 에너지 eps_n, 결합 -t 인 1D 사슬 → Σ_1D 는 lead_self_energy(E, U, t) 에서
    # 자리 에너지가 2t + U 꼴이므로 U = eps_n - 2t
    s = lead_self_energy(E, eps - 2 * t, t)
    return (V * s) @ V.conj().T


def sancho_rubio(E, H00, H01, eta=1e-7, tol=1e-12, max_iter=200):
    """반무한 접촉의 표면 그린 함수 (Lopez Sancho 1985). H01 = 표면 조각 → 다음 조각 결합.
    반환 g_s; 오른쪽 접촉의 자기에너지는 H10 g_s H01 꼴로 써요."""
    M = H00.shape[0]
    z = (E + 1j * eta) * np.eye(M)
    a, b = H01.astype(complex), H01.conj().T.astype(complex)
    es, e = H00.astype(complex), H00.astype(complex)
    for _ in range(max_iter):
        g = np.linalg.inv(z - e)
        agb, bga = a @ g @ b, b @ g @ a
        es = es + agb
        e = e + agb + bga
        a, b = a @ g @ a, b @ g @ b
        if np.abs(a).max() < tol and np.abs(b).max() < tol:
            break
    return np.linalg.inv(z - es)


def rgf(E, Hd, t, sigL, sigR, need_density=True):
    """블록 삼중대각 H (대각 블록 Hd[i], 조각 사이 결합 -t I) 의 RGF.

    반환: T, A1 (N×M 대각), A2 (N×M 대각)"""
    N, M = len(Hd), Hd[0].shape[0]
    I = np.eye(M)
    D = [E * I - Hd[i] for i in range(N)]
    D[0] = D[0] - sigL
    D[-1] = D[-1] - sigR
    C = t * I            # M_{i,i+1} = -H_{i,i+1} = +t I  (B 도 같음)
    gR = [None] * N
    gR[-1] = np.linalg.inv(D[-1])
    for i in range(N - 2, -1, -1):
        gR[i] = np.linalg.inv(D[i] - C @ gR[i + 1] @ C)
    G_i0 = [None] * N
    G_i0[0] = gR[0]
    for i in range(N - 1):
        G_i0[i + 1] = -gR[i + 1] @ C @ G_i0[i]
    GamL = 1j * (sigL - sigL.conj().T)
    GamR = 1j * (sigR - sigR.conj().T)
    GN0 = G_i0[-1]
    T = np.trace(GamR @ GN0 @ GamL @ GN0.conj().T).real
    if not need_density:
        return T, None, None
    gL = [None] * N
    gL[0] = np.linalg.inv(D[0])
    for i in range(1, N):
        gL[i] = np.linalg.inv(D[i] - C @ gL[i - 1] @ C)
    G_iN = [None] * N
    G_iN[-1] = gL[-1]
    for i in range(N - 1, 0, -1):
        G_iN[i - 1] = -gL[i - 1] @ C @ G_iN[i]
    A1 = np.array([np.einsum("ij,jk,ik->i", g, GamL, g.conj()).real for g in G_i0])
    A2 = np.array([np.einsum("ij,jk,ik->i", g, GamR, g.conj()).real for g in G_iN])
    return T, A1, A2


class Strip2D:
    """2D 실공간 띠 (x: 수송, y: 가로, 양옆 딱딱한 벽).

    U[i, j]: 조각 i, 가로 자리 j 의 퍼텐셜 [eV]. 질량 m (등방), 격자 a.
    접촉은 첫·끝 조각을 x 방향으로 무한히 이어 붙인 것."""

    def __init__(self, U, m, a):
        from .constants import hopping
        self.U = np.asarray(U, float)
        self.N, self.M = self.U.shape
        self.t = hopping(m, a)
        self.a = a

    def slice_H(self, i):
        t, M = self.t, self.M
        return np.diag(4 * t + self.U[i]) - t * (np.eye(M, k=1) + np.eye(M, k=-1))

    def solve(self, E, need_density=False):
        Hd = [self.slice_H(i) for i in range(self.N)]
        sL = lead_sigma_modes(E, Hd[0], self.t)
        sR = lead_sigma_modes(E, Hd[-1], self.t)
        return rgf(E, Hd, self.t, sL, sR, need_density)

    def transmission(self, E):
        return np.array([self.solve(e)[0] for e in np.atleast_1d(E)])

    def dense_transmission(self, E):
        """검증용: 전체 행렬 직접 역행렬."""
        N, M, t = self.N, self.M, self.t
        H = np.zeros((N * M, N * M))
        for i in range(N):
            H[i * M:(i + 1) * M, i * M:(i + 1) * M] = self.slice_H(i)
            if i < N - 1:
                H[i * M:(i + 1) * M, (i + 1) * M:(i + 2) * M] = -t * np.eye(M)
                H[(i + 1) * M:(i + 2) * M, i * M:(i + 1) * M] = -t * np.eye(M)
        sL = lead_sigma_modes(E, self.slice_H(0), t)
        sR = lead_sigma_modes(E, self.slice_H(N - 1), t)
        S = np.zeros((N * M, N * M), complex)
        S[:M, :M], S[-M:, -M:] = sL, sR
        G = np.linalg.inv(E * np.eye(N * M) - H - S)
        gl, gr = 1j * (sL - sL.conj().T), 1j * (sR - sR.conj().T)
        GN0 = G[-M:, :M]
        return np.trace(gr @ GN0 @ gl @ GN0.conj().T).real

    def mode_energies(self, i=0):
        """조각 i 의 가로 모드 에너지 (x 운동 에너지 0 일 때 밴드 바닥)."""
        return np.linalg.eigvalsh(self.slice_H(i)) - 2 * self.t


def rgf_general(E, Hd, H01, sigL, sigR, need_density=True):
    """블록 삼중대각 RGF, 조각 사이 결합이 일반 행렬 H01 (= H_{i,i+1}, H_{i+1,i} = H01†).
    rgf() 는 H01 = -t I 인 특수한 경우. 반환: T, A1, A2."""
    N, M = len(Hd), Hd[0].shape[0]
    I = np.eye(M)
    D = [E * I - Hd[i] for i in range(N)]
    D[0] = D[0] - sigL
    D[-1] = D[-1] - sigR
    Cu, Cd = -H01, -H01.conj().T         # M_{i,i+1}, M_{i+1,i}
    gR = [None] * N
    gR[-1] = np.linalg.inv(D[-1])
    for i in range(N - 2, -1, -1):
        gR[i] = np.linalg.inv(D[i] - Cu @ gR[i + 1] @ Cd)
    G_i0 = [gR[0]]
    for i in range(N - 1):
        G_i0.append(-gR[i + 1] @ Cd @ G_i0[i])
    GamL = 1j * (sigL - sigL.conj().T)
    GamR = 1j * (sigR - sigR.conj().T)
    T = np.trace(GamR @ G_i0[-1] @ GamL @ G_i0[-1].conj().T).real
    if not need_density:
        return T, None, None
    gL = [np.linalg.inv(D[0])]
    for i in range(1, N):
        gL.append(np.linalg.inv(D[i] - Cd @ gL[i - 1] @ Cu))
    G_iN = [None] * N
    G_iN[-1] = gL[-1]
    for i in range(N - 1, 0, -1):
        G_iN[i - 1] = -gL[i - 1] @ Cu @ G_iN[i]
    A1 = np.array([np.einsum("ij,jk,ik->i", g, GamL, g.conj()).real for g in G_i0])
    A2 = np.array([np.einsum("ij,jk,ik->i", g, GamR, g.conj()).real for g in G_iN])
    return T, A1, A2


def lead_sigmas_general(E, H00L, H00R, H01, eta=1e-9):
    """왼쪽 접촉 (…, -2, -1) 과 오른쪽 접촉 (N, N+1, …) 의 자기에너지 (Sancho-Rubio).
    Σ_L = H01† g_L H01,  Σ_R = H01 g_R H01†"""
    gL = sancho_rubio(E, H00L, H01.conj().T, eta=eta)
    gR = sancho_rubio(E, H00R, H01, eta=eta)
    return H01.conj().T @ gL @ H01, H01 @ gR @ H01.conj().T
