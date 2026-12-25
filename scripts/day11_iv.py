"""1/23: 탄도 MOSFET I-V, 문턱 아래 기울기, DIBL, 장벽 꼭대기 모형과 비교."""
import time
import numpy as np
from _common import outdir, plt, save_json, table

from negf.constants import G0
from negf.fermi import n_transverse
from negf.mosfet import DGMOSFET

d = outdir("day11")
dev = DGMOSFET()
VGs = np.round(np.arange(0.0, 0.601, 0.05), 3)


def top_of_barrier(phi, VD):
    """장벽 꼭대기 모형: 부대역마다 꼭대기 위는 T = 1, 아래는 0 (터널링·반사 없음)."""
    E_sub, _ = dev.subbands(phi)
    tot = 0.0
    for k in range(dev.n_sub):
        Et = E_sub[:, k].max()
        E = np.linspace(Et, Et + 0.8, 4000)
        tot += np.trapezoid(n_transverse(0, E, dev.m_z, dev.kT) - n_transverse(-VD, E, dev.m_z, dev.kT), E)
    return dev.g_v * G0 * tot * 1e9


t0 = time.time()
IV, TOB, BAR = {}, {}, {}
for VD in (0.05, 0.5):
    phi, I, It, B = None, [], [], []
    for VG in VGs:
        r = dev.solve(VG, VD, phi0=phi)
        phi = r["phi"]
        I.append(dev.current(phi, VD)); It.append(top_of_barrier(phi, VD))
        B.append(dev.subbands(phi)[0][:, 0].max())
    IV[VD], TOB[VD], BAR[VD] = map(np.array, (I, It, B))
print(f"I_D–V_G 계산 {time.time()-t0:.0f} s")

ss = {VD: 0.05 / np.log10(IV[VD][1:4] / IV[VD][:3]) * 1e3 for VD in IV}
Ith = 1.0      # μA/μm 에서 문턱 전압
Vt = {VD: float(np.interp(np.log10(Ith), np.log10(IV[VD]), VGs)) for VD in IV}
dibl = (Vt[0.05] - Vt[0.5]) / 0.45 * 1e3
dibl_bar = (BAR[0.05][0] - BAR[0.5][0]) / 0.45 * 1e3
print(f"문턱 아래 기울기 (V_G 0–0.15): V_D = 0.05: {np.round(ss[0.05],1)}, 0.5: {np.round(ss[0.5],1)} mV/dec (한계 59.5)")
print(f"문턱 전압 (I = {Ith} μA/μm): {Vt[0.05]:.3f} V (V_D = 0.05), {Vt[0.5]:.3f} V (0.5) → DIBL {dibl:.0f} mV/V")
print(f"V_G = 0 장벽 낮아짐: {dibl_bar:.0f} meV/V")
print(f"I_on (V_G = 0.6, V_D = 0.5) = {IV[0.5][-1]:.0f} μA/μm, I_off (V_G = 0) = {IV[0.5][0]:.3g} μA/μm, 비 {IV[0.5][-1]/IV[0.5][0]:.1e}")
rows = [(VG, f"{a:.3g}", f"{b:.3g}", f"{(a-b)/a*100:.0f} %", f"{c*1e3:.0f}") for VG, a, b, c in zip(VGs[::2], IV[0.5][::2], TOB[0.5][::2], BAR[0.5][::2])]
print("\nV_D = 0.5 V: NEGF vs 장벽 꼭대기 모형")
table(rows, ["V_G", "NEGF (μA/μm)", "꼭대기 모형", "터널링 몫", "장벽 (meV)"])

t0 = time.time()
VDs = np.round(np.arange(0.0, 0.601, 0.05), 3)
IVd = {}
for VG in (0.3, 0.45, 0.6):
    phi, I = None, []
    for VD in VDs:
        r = dev.solve(VG, VD, phi0=phi)
        phi = r["phi"]
        I.append(dev.current(phi, VD))
    IVd[VG] = np.array(I)
print(f"\nI_D–V_D 계산 {time.time()-t0:.0f} s; V_G = 0.6 포화 전류 {IVd[0.6][-1]:.0f} μA/μm")

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for VD in IV:
    l, = ax[0].semilogy(VGs, IV[VD], "o-", ms=3, label=f"NEGF V_D = {VD}")
    ax[0].semilogy(VGs, TOB[VD], "--", color=l.get_color(), label=f"꼭대기 모형 {VD}")
ax[0].set_xlabel("V_G (V)"); ax[0].set_ylabel("I_D (μA/μm)"); ax[0].legend(fontsize=8); ax[0].set_title("I_D–V_G (L_g = 10 nm)")
for VD in IV:
    ax[1].plot(VGs, IV[VD], "o-", ms=3, label=f"V_D = {VD}")
ax[1].set_xlabel("V_G (V)"); ax[1].set_ylabel("I_D (μA/μm)"); ax[1].legend(); ax[1].set_title("선형 눈금")
for VG, I in IVd.items():
    ax[2].plot(VDs, I, "o-", ms=3, label=f"V_G = {VG}")
ax[2].set_xlabel("V_D (V)"); ax[2].set_ylabel("I_D (μA/μm)"); ax[2].legend(); ax[2].set_title("I_D–V_D")
plt.tight_layout(); plt.savefig(d / "iv.png"); plt.close()
save_json(d, {"VG": VGs.tolist(), "I": {str(k): v.tolist() for k, v in IV.items()},
              "tob": {str(k): v.tolist() for k, v in TOB.items()}, "SS_mV": {str(k): v.tolist() for k, v in ss.items()},
              "Vt": {str(k): v for k, v in Vt.items()}, "DIBL_mV_per_V": dibl, "VD": VDs.tolist(),
              "IdVd": {str(k): v.tolist() for k, v in IVd.items()}})
