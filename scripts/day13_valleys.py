"""1/26: 실리콘 6 골짜기 전부 (P1 DFT 유효질량). 얇은 막이 전자를 골짜기 하나로 모으는 효과."""
import time
import numpy as np
from _common import outdir, plt, save_json, table

from negf.modes import subbands_1d
from negf.mosfet import DGMOSFET, load_si_masses, si_valleys

d = outdir("day13")
M = load_si_masses()
print(f"질량: m_l = {M['m_l']:.3f}, m_t = {M['m_t']:.3f}  ({M['source']})")
vals = si_valleys(M["m_l"], M["m_t"])

rows, frac_rows, res = [], [], {}
t0 = time.time()
for T in (3.0, 5.0, 7.0):
    for label, valleys in (("2 골짜기", si_valleys(M["m_l"], M["m_t"], which="delta2")), ("6 골짜기", vals)):
        dev = DGMOSFET(T_si=T, valleys=valleys)
        out = {}
        for VG in (0.1, 0.5):
            r = dev.solve(VG, 0.5)
            I, parts = dev.current(r["phi"], 0.5, per_valley=True)
            n, pv = dev.charge(r["phi"], 0.5, per_valley=True)
            ch = dev.Nx // 2
            out[VG] = (I, parts, [p[ch].sum() / n[ch].sum() for p in pv], r["iterations"])
        res[(T, label)] = out
        rows.append((T, label, f"{out[0.1][0]:.3g}", f"{out[0.5][0]:.0f}", f"{out[0.1][3]}, {out[0.5][3]}"))
        if label == "6 골짜기":
            f = out[0.5][2]
            frac_rows.append((T, f"{f[0]*100:.1f} %", f"{f[1]*100:.1f} %", f"{f[2]*100:.1f} %",
                              " / ".join(f"{p/out[0.5][0]*100:.0f}" for p in out[0.5][1])))
print(f"계산 {time.time()-t0:.0f} s")
table(rows, ["T_si (nm)", "모형", "I (V_G 0.1) μA/μm", "I (V_G 0.5)", "반복"])
print("\n6 골짜기, V_G = V_D = 0.5 V: 채널 가운데 전자 비율과 전류 몫 (%)")
table(frac_rows, ["T_si", "Δ2 [001] (가둠 m_l)", "[100] (수송 m_l)", "[010] (폭 m_l)", "전류 몫 Δ2/[100]/[010]"])

# 부대역 사다리 (평평한 막)
dy = 0.05
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for T in (3.0, 5.0, 7.0):
    Mn = int(round(T / dy)) - 1
    e2 = subbands_1d(np.zeros(Mn), M["m_l"], dy, 3)[0]
    e4 = subbands_1d(np.zeros(Mn), M["m_t"], dy, 2)[0]
    ax[0].hlines(e2 * 1e3, T - 0.4, T, colors="C0"); ax[0].hlines(e4 * 1e3, T, T + 0.4, colors="C1")
ax[0].set_xlabel("T_si (nm)"); ax[0].set_ylabel("부대역 (meV)"); ax[0].set_title("파랑: Δ2 (가둠 m_l), 주황: Δ4 (가둠 m_t)")
ax[0].set_ylim(0, 400)
for lab, c in (("2 골짜기", "C0"), ("6 골짜기", "C1")):
    ax[1].plot([3, 5, 7], [res[(T, lab)][0.5][0] for T in (3.0, 5.0, 7.0)], "o-", color=c, label=lab)
ax[1].set_xlabel("T_si (nm)"); ax[1].set_ylabel("I_D (μA/μm), V_G = V_D = 0.5"); ax[1].legend(); ax[1].set_title("골짜기를 다 넣으면")
plt.tight_layout(); plt.savefig(d / "valleys.png"); plt.close()
save_json(d, {"masses": M, "rows": [list(map(str, r)) for r in rows], "fractions": [list(map(str, r)) for r in frac_rows]})
