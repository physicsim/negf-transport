"""1/12: 한 준위 모형. 넓어짐이 전류의 상한을 만든다 + 충전 효과가 있는 자기일관 I-V."""
import numpy as np
from _common import outdir, plt, save_json, table

from negf import onelevel as ol
from negf.constants import KT300, Q2_H

d = outdir("day01")
kT = KT300

# ① 결합 세기 γ 에 따른 전류: 넓어짐 없음 vs 있음
V = 0.5
gs = np.logspace(-4, 1, 26)
I_sharp = np.array([ol.current_sharp(0.0, g / 2, g / 2, V / 2, -V / 2, kT) for g in gs])
I_broad = np.array([ol.current_broadened(0.0, g / 2, g / 2, V / 2, -V / 2, kT) for g in gs])
lim = Q2_H * V

# ② T(E): 대칭 vs 비대칭 결합
E = np.linspace(-0.1, 0.1, 2001)
T_sym = ol.transmission(E, 0, 0.01, 0.01)
T_asym = ol.transmission(E, 0, 0.016, 0.004)

# ③ 자기일관 I-V (충전 에너지 U0)
Vs = np.linspace(0, 1.0, 51)
cases = {}
for U0 in (0.0, 0.1, 0.25):
    res = [ol.scf_iv(v, 0.2, 0.005, 0.005, 0.0, kT, U0) for v in Vs]
    cases[U0] = (np.array([r[0] for r in res]), np.array([r[1] for r in res]), max(r[2] for r in res))

fig, ax = plt.subplots(1, 3, figsize=(14, 4))
ax[0].loglog(gs, I_sharp * 1e6, "o-", label="넓어짐 없음")
ax[0].loglog(gs, I_broad * 1e6, "s-", label="넓어짐 있음")
ax[0].axhline(lim * 1e6, color="k", ls="--", label="(q²/h)·V")
ax[0].set_xlabel("γ = γ1 + γ2 (eV)"); ax[0].set_ylabel("I (μA, 스핀 하나)"); ax[0].legend()
ax[0].set_title("① 결합을 세게 해도 전류에 상한")
ax[1].plot(E * 1e3, T_sym, label="γ1 = γ2")
ax[1].plot(E * 1e3, T_asym, label="γ1 = 4γ2")
ax[1].set_xlabel("E - ε (meV)"); ax[1].set_ylabel("T(E)"); ax[1].legend(); ax[1].set_title("② 대칭일 때만 T = 1")
for U0, (I, eps, _) in cases.items():
    ax[2].plot(Vs, I * 1e6, label=f"U0 = {U0} eV")
ax[2].set_xlabel("V (V)"); ax[2].set_ylabel("I (μA)"); ax[2].legend(); ax[2].set_title("③ 충전 효과가 켜짐을 늦춤")
plt.tight_layout(); plt.savefig(d / "onelevel.png"); plt.close()

print("\n① γ 에 따른 전류 (V = 0.5 V)")
rows = [(f"{g:.0e}", f"{a*1e6:.3g}", f"{b*1e6:.3g}", f"{b/lim:.3f}") for g, a, b in zip(gs[::5], I_sharp[::5], I_broad[::5])]
table(rows, ["γ (eV)", "넓어짐 없음 (μA)", "넓어짐 있음 (μA)", "한계 대비"])
print(f"상한 (q²/h)·V = {lim*1e6:.2f} μA  →  전도도 q²/h = {Q2_H*1e6:.2f} μS (스핀 포함 2배 = 77.5 μS, 12.9 kΩ)")

print("\n③ 전류가 최대의 절반이 되는 전압")
rows = []
for U0, (I, eps, it) in cases.items():
    v_half = float(np.interp(I.max() / 2, I, Vs))
    rows.append((U0, f"{v_half:.3f}", f"{I.max()*1e6:.3f}", it))
table(rows, ["U0 (eV)", "V_1/2 (V)", "I_max (μA)", "최대 반복"])

save_json(d, {"limit_uA": lim * 1e6, "broad_over_limit_at_gamma10": float(I_broad[-1] / lim),
              "v_half": {str(k): float(np.interp(v[0].max() / 2, v[0], Vs)) for k, v in cases.items()}})
