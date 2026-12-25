"""1/21: 재귀 그린 함수 (RGF). 검증, 시간, 그리고 모드 공간이 맞는 조건."""
import time
import numpy as np
from _common import outdir, plt, save_json, table

from negf.chain import Device1D
from negf.constants import KB_EV, fermi
from negf.modes import mode_space_T, qpc_potential
from negf.rgf import Strip2D, lead_sigma_modes, sancho_rubio

d = outdir("day09")
m, a = 0.067, 0.5
rng = np.random.default_rng(0)

# ① 검증
s = Strip2D(rng.uniform(0, 0.1, (15, 8)), m, a)
e0 = s.mode_energies()[0]
err_dense = max(abs(s.transmission(e)[0] - s.dense_transmission(e)) for e in (e0 + 0.05, e0 + 0.4, e0 + 1.2))
U1 = rng.uniform(0, 0.1, 40)
s1 = Strip2D(U1[:, None], m, a)
d1 = Device1D(U1 + 2 * s1.t, m, a)
err_1d = max(abs(s1.transmission(e)[0] - d1.transmission(e)[0]) for e in 2 * s1.t + np.array([0.03, 0.1, 0.3]))
H00 = s.slice_H(0)
err_sr = np.abs(s.t ** 2 * sancho_rubio(e0 + 0.2, H00, -s.t * np.eye(8)) - lead_sigma_modes(e0 + 0.2, H00, s.t)).max()
W = 20.0
su = Strip2D(np.zeros((30, int(W / a) - 1)), m, a)
Em = su.mode_energies()
Ec = np.linspace(0.001, 0.3, 40)
err_stair = np.abs(su.transmission(Ec) - (Em[None, :] < Ec[:, None]).sum(1)).max()
table([("RGF vs 직접 역행렬 (8 × 15)", f"{err_dense:.1e}"), ("가로 1 자리 RGF vs 1D 코드", f"{err_1d:.1e}"),
       ("Sancho-Rubio vs 모드 분해 자기에너지", f"{err_sr:.1e}"), ("균일 띠: T = 열린 모드 수", f"{err_stair:.1e}")],
      ["검증", "최대 차이"])

# ② 시간: RGF O(N M³) vs 직접 O((NM)³)
rows, tim = [], []
for M in (5, 10, 20, 40):
    st = Strip2D(np.zeros((60, M)), m, a)
    t0 = time.time(); [st.solve(0.3, need_density=True) for _ in range(3)]; tr = (time.time() - t0) / 3
    t0 = time.time(); st.dense_transmission(0.3); td = time.time() - t0
    tim.append((M, tr, td)); rows.append((M, 60 * M, f"{tr*1e3:.1f}", f"{td*1e3:.1f}", f"{td/tr:.0f}"))
print("\n② 에너지 한 점당 시간 (조각 60 개)")
table(rows, ["가로 M", "전체 크기", "RGF (ms)", "직접 (ms)", "배"])

# ③ QPC: 모드 공간 vs 실공간 (매끈 / 급격)
m2, a2 = 0.067, 1.0
E = np.linspace(0.002, 0.25, 160)
qres, rows = {}, []
for ell in (15.0, 4.0, 1.5):
    U, x, y = qpc_potential(ell=ell, a=a2)
    Tm = mode_space_T(U, m2, a2, E, n_modes=5)[0]
    t0 = time.time(); Tr = Strip2D(U, m2, a2).transmission(E); tt = time.time() - t0
    qres[ell] = (Tm, Tr)
    rows.append((ell, f"{np.abs(Tm - Tr).max():.2f}", f"{np.abs(Tm-Tr).mean():.3f}", f"{tt:.1f}"))
print("\n③ QPC 투과율: 모드 공간 vs 실공간 RGF")
table(rows, ["좁아지는 길이 ℓ (nm)", "최대 차이", "평균 차이", "실공간 시간 (s)"])

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
tim = np.array(tim)
ax[0].loglog(tim[:, 0], tim[:, 1] * 1e3, "o-", label="RGF"); ax[0].loglog(tim[:, 0], tim[:, 2] * 1e3, "s-", label="직접 역행렬")
ax[0].set_xlabel("가로 격자 M"); ax[0].set_ylabel("ms / 에너지"); ax[0].legend(); ax[0].set_title("계산 시간 (조각 60 개)")
for k, ell in enumerate((15.0, 1.5)):
    Tm, Tr = qres[ell]
    ax[1 + k].plot(E * 1e3, Tr, label="실공간 (RGF)"); ax[1 + k].plot(E * 1e3, Tm, "--", label="모드 공간")
    ax[1 + k].set_xlabel("E (meV)"); ax[1 + k].set_ylabel("T"); ax[1 + k].legend()
    ax[1 + k].set_title(f"QPC, ℓ = {ell} nm ({'매끈' if ell > 5 else '급격'})")
plt.tight_layout(); plt.savefig(d / "rgf.png"); plt.close()
save_json(d, {"err_dense": err_dense, "err_1d": err_1d, "err_sancho": float(err_sr), "err_staircase": float(err_stair),
              "qpc_maxdiff": {str(k): float(np.abs(v[0] - v[1]).max()) for k, v in qres.items()}})
