"""1/16: 전자 밀도와 전류 보존. 우물에 쌓이는 전하가 다음 주 자기일관 계산의 동기."""
import numpy as np
from _common import outdir, plt, save_json, table

from negf.chain import Device1D
from negf.constants import KT300, fermi
from negf.devices import rtd
from negf.transport import density, electron_density, sqrt_grid

d = outdir("day05")
EF, kT = 0.05, KT300

# ① 균일 사슬: 에너지 격자 선택이 밀도에 주는 영향
uni = Device1D(np.zeros(20), 0.067, 0.25)
k = np.linspace(-np.pi / uni.a, np.pi / uni.a, 400001)
n_exact = np.trapezoid(fermi(2 * uni.t * (1 - np.cos(k * uni.a)), EF, kT), k) / np.pi
rows = []
for n in (25, 50, 100, 400):
    E, w = sqrt_grid(0, EF + 25 * kT, n)
    f = fermi(E, EF, kT)
    n_s = electron_density(uni, E, f, f, w).mean()
    El = np.linspace(0, EF + 25 * kT, n + 1)[1:]       # 균일 격자 (E = 0 은 발산이라 뺌)
    fl = fermi(El, EF, kT)
    n_u = electron_density(uni, El, fl, fl).mean()
    rows.append((n, f"{n_s/n_exact-1:+.1e}", f"{n_u/n_exact-1:+.1e}"))
print(f"정확한 밀도 {n_exact:.4f} /nm  (3D 로 바꾸면 이 단면당 값)")
table(rows, ["에너지 점", "sqrt 격자 상대 오차", "균일 격자 상대 오차"])

# ② 바이어스별 RTD 밀도와 전류 보존
Vs = [0.0, 0.08, 0.14, 0.22]
prof, cons, well_charge = {}, [], []
for V in Vs:
    dv = rtd(V)
    n = density(dv, EF, EF - V, kT, n=1500)
    prof[V] = (dv.x, dv.U, n)
    # 전류 보존: 몇 개 에너지에서 결합 전류가 모든 결합에서 같은지
    worst = 0.0
    for e in np.linspace(max(0, -V) + 1e-3, EF + 0.2, 25):
        j = dv.bond_current(e, fermi(e, EF, kT), fermi(e, EF - V, kT))
        if np.abs(j).max() > 1e-12:
            worst = max(worst, (j.max() - j.min()) / np.abs(j).max())
    well = (dv.x > 8) & (dv.x < 13)
    q = n[well].sum() * dv.a
    cons.append((V, f"{worst:.1e}"))
    well_charge.append((V, f"{q:.4f}"))
print("\n전류 보존: 결합마다 전류의 (최대 - 최소)/최대")
table(cons, ["V (V)", "상대 편차"])
print("\n우물 (5 nm) 안의 전자 수 (단면 하나, 스핀 포함)")
table(well_charge, ["V (V)", "전자 수"])

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for V, (x, U, n) in prof.items():
    l, = ax[0].plot(x, U, label=f"V = {V}")
    ax[1].plot(x, n, color=l.get_color(), label=f"V = {V}")
ax[0].axhline(EF, color="k", ls=":", lw=0.8)
ax[0].set_xlabel("x (nm)"); ax[0].set_ylabel("전도대 (eV)"); ax[0].legend(); ax[0].set_title("가정한 퍼텐셜 (선형 강하, 자기일관 아님)")
ax[1].set_xlabel("x (nm)"); ax[1].set_ylabel("n (1/nm)"); ax[1].legend(); ax[1].set_title("전자 밀도")
plt.tight_layout(); plt.savefig(d / "density.png"); plt.close()
save_json(d, {"n_exact_per_nm": n_exact, "well_charge": {str(v): float(q) for v, q in well_charge},
              "current_conservation": {str(v): float(c) for v, c in cons}})
