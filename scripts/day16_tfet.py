"""1/29: 터널 FET. 60 mV/dec 아래로, 그리고 그 대가 (작은 전류, 양극성)."""
import time
import numpy as np
from _common import outdir, plt, save_json, table

from negf.tfet import TFET1D

d = outdir("day16")
mats = [("GaAs (P1 강결합)", 1.55, 0.0996, 0.3), ("In0.53Ga0.47As", 0.74, 0.041, 0.3), ("InAs", 0.354, 0.023, 0.2)]
VGs = np.round(np.arange(-0.2, 0.701, 0.05), 3)
IV, rows = {}, []
t0 = time.time()
for name, Eg, m, VD in mats:
    t = TFET1D(Eg, m)
    I = np.array([t.current(vg, VD)[0] for vg in VGs])
    IV[name] = I
    ss = 0.05 / np.log10(I[1:] / I[:-1]) * 1e3
    good = (ss > 0) & (ss < 59.5)
    imin = int(np.argmin(I))
    rows.append((name, Eg, VD, f"{np.nanmin(np.where(ss > 0, ss, np.nan)):.0f}", f"{good.sum()*50} mV",
                 f"{I[imin]:.2e} (V_G {VGs[imin]:+.2f})", f"{I[-1]:.2e}", f"{I[-1]/I[imin]:.1e}"))
print(f"계산 {time.time()-t0:.0f} s")
table(rows, ["물질", "E_g", "V_D", "최소 SS (mV/dec)", "SS < 60 구간", "최소 전류 (μA)", "I (V_G 0.7)", "비"])

# 자연 길이 효과 (InGaAs)
lrows = []
for lam in (1.5, 2.12, 3.0):
    t = TFET1D(0.74, 0.041, lam=lam)
    I = np.array([t.current(vg, 0.3)[0] for vg in (0.2, 0.25, 0.3, 0.35, 0.5)])
    ss = 0.05 / np.log10(I[1:4] / I[:3]) * 1e3
    lrows.append((lam, f"{ss.min():.0f}", f"{I[-1]:.3f}"))
print("\nIn0.53Ga0.47As, 자연 길이 λ 효과")
table(lrows, ["λ (nm)", "최소 SS", "I (V_G 0.5, μA)"])

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for name in IV:
    ax[0].semilogy(VGs, IV[name], "o-", ms=3, label=name)
ax[0].set_xlabel("V_G (V)"); ax[0].set_ylabel("I (μA)"); ax[0].legend(fontsize=8); ax[0].set_title("TFET I_D–V_G")
x0 = None
for k, VG in enumerate((0.0, 0.5)):
    t = TFET1D(0.74, 0.041)
    U = t.profile(VG, 0.3)
    ax[1 + k].plot(t.x, U + 0.37, "C0", label="E_c"); ax[1 + k].plot(t.x, U - 0.37, "C1", label="E_v")
    ax[1 + k].axhline(0, color="k", ls=":", lw=0.8); ax[1 + k].axhline(-0.3, color="C3", ls=":", lw=0.8)
    ax[1 + k].set_xlabel("x (nm)"); ax[1 + k].set_ylabel("E (eV)"); ax[1 + k].legend()
    ax[1 + k].set_title(f"InGaAs, V_G = {VG} ({'꺼짐' if VG == 0 else '켜짐'})")
plt.tight_layout(); plt.savefig(d / "tfet.png"); plt.close()
save_json(d, {"VG": VGs.tolist(), "I_uA": {k: v.tolist() for k, v in IV.items()}, "rows": [list(map(str, r)) for r in rows]})
