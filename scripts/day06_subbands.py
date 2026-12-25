"""1/18: 가둠과 부대역, 양자화된 전도도 (모드 공간)."""
import numpy as np
from _common import outdir, plt, save_json, table

from negf.constants import G0, KB_EV, fermi
from negf.modes import infinite_well, mode_space_T, qpc_potential, subbands_1d

d = outdir("day06")

# ① 실리콘 초박막의 부대역: 무거운 가둠 질량 (바닥 골짜기 2개) vs 가벼운 (나머지 4개)
rows, res = [], {}
for T in (2.0, 3.0, 5.0, 10.0):
    dy = 0.05
    M = int(round(T / dy)) - 1
    Eu = subbands_1d(np.zeros(M), 0.916, dy, 2)[0]
    Ep = subbands_1d(np.zeros(M), 0.19, dy, 1)[0]
    res[T] = (Eu[0], Ep[0])
    rows.append((T, f"{Eu[0]*1e3:.1f}", f"{infinite_well(1, T, 0.916)*1e3:.1f}", f"{Eu[1]*1e3:.1f}",
                 f"{Ep[0]*1e3:.1f}", f"{(Ep[0]-Eu[0])*1e3:.0f}", f"{(Ep[0]-Eu[0])/0.02585:.1f}"))
print("① 실리콘 초박막 부대역 (meV, 딱딱한 벽)")
table(rows, ["T_si (nm)", "E1 (m_y=0.916)", "무한 우물 식", "E2", "E1' (m_y=0.19)", "E1' - E1", "÷ kT"])

# 게이트 전기장 (1 MV/cm = 0.1 V/nm) 이 있을 때 파동함수가 한쪽으로 쏠림
T, dy = 5.0, 0.05
y = np.arange(1, int(round(T / dy))) * dy
E0, p0 = subbands_1d(np.zeros(len(y)), 0.916, dy, 2)
EF, pF = subbands_1d(0.1 * y, 0.916, dy, 2)
cen = lambda p: (p * y).sum()
print(f"\n5 nm 막, 전기장 1 MV/cm: 바닥 부대역 무게중심 {cen(p0[0]):.2f} → {cen(pF[0]):.2f} nm (벽에서), E1 {E0[0]*1e3:.1f} → {EF[0]*1e3:.1f} meV")

# ② 양자 점 접촉 (QPC): 모드 공간 전도도 계단
m, a = 0.067, 1.0
U, x, yq = qpc_potential(ell=15.0, a=a)
E = np.linspace(0.002, 0.32, 6000)     # 4 K 의 kT (0.34 meV) 보다 촘촘하게
Tm, Tn, En = mode_space_T(U, m, a, E, n_modes=5)
EF_list = np.linspace(0.01, 0.3, 300)
G = {}
for TK in (4.0, 20.0, 77.0):
    kT = KB_EV * TK
    G[TK] = [np.trapezoid(Tm * fermi(E, ef, kT) * (1 - fermi(E, ef, kT)) / kT, E) for ef in EF_list]
print("\n② QPC 가장 좁은 곳의 부대역 바닥 (meV):", np.round(En.max(0)[:4] * 1e3, 1))
probe = [0.02, 0.08, 0.2, 0.28]
rows = [(f"{TK:.0f} K",) + tuple(f"{np.interp(p, EF_list, g):.3f}" for p in probe) for TK, g in G.items()]
table(rows, ["온도"] + [f"E_F = {p*1e3:.0f} meV" for p in probe])

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for TK, g in G.items():
    ax[0].plot(EF_list * 1e3, g, label=f"{TK:.0f} K")
ax[0].set_xlabel("E_F (meV)"); ax[0].set_ylabel("G (2q²/h)"); ax[0].legend(); ax[0].set_title("QPC 전도도 계단 (모드 공간)")
for k in range(4):
    ax[1].plot(x, En[:, k] * 1e3, label=f"n = {k+1}")
ax[1].set_ylim(0, 400); ax[1].set_xlabel("x (nm)"); ax[1].set_ylabel("E_n(x) (meV)"); ax[1].legend(); ax[1].set_title("부대역이 x 방향 퍼텐셜이 됨")
ax[2].plot(y, p0[0] / dy, label="E = 0, n = 1"); ax[2].plot(y, pF[0] / dy, label="1 MV/cm, n = 1")
ax[2].plot(y, p0[1] / dy, ":", label="E = 0, n = 2")
ax[2].set_xlabel("y (nm)"); ax[2].set_ylabel("|χ|² (1/nm)"); ax[2].legend(); ax[2].set_title("5 nm 실리콘 막의 파동함수")
plt.tight_layout(); plt.savefig(d / "subbands.png"); plt.close()
save_json(d, {"Si_E1_meV": {str(k): v[0] * 1e3 for k, v in res.items()},
              "Si_E1prime_meV": {str(k): v[1] * 1e3 for k, v in res.items()},
              "qpc_mode_bottoms_meV": (En.max(0)[:4] * 1e3).tolist()})
