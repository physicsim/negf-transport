"""1/25: 게이트 길이 20 → 5 nm. 소스-드레인 터널링이 꺼짐 전류를 지배하는 지점, WKB 비교."""
import time
import numpy as np
from _common import outdir, plt, save_json, table

from negf.chain import Device1D
from negf.constants import G0, HB2M0
from negf.fermi import n_transverse
from negf.mosfet import DGMOSFET

d = outdir("day12")
Lgs = [20.0, 15.0, 10.0, 7.0, 5.0]


def tob(dev, phi, VD):
    E_sub, _ = dev.subbands(phi)
    tot = 0.0
    for k in range(dev.n_sub):
        Et = E_sub[:, k].max()
        E = np.linspace(Et, Et + 0.8, 4000)
        tot += np.trapezoid(n_transverse(0, E, dev.m_z, dev.kT) - n_transverse(-VD, E, dev.m_z, dev.kT), E)
    return dev.g_v * G0 * tot * 1e9


t0 = time.time()
res, rows = {}, []
for Lg in Lgs:
    dev = DGMOSFET(L_g=Lg)
    out = {}
    for VD in (0.05, 0.5):
        phi = None
        for VG in (0.0, 0.05, 0.1, 0.15):
            r = dev.solve(VG, VD, phi0=phi); phi = r["phi"]
            out[(VG, VD)] = (dev.current(phi, VD), dev.subbands(phi)[0][:, 0].max(), phi)
    r = dev.solve(0.6, 0.5, phi0=out[(0.15, 0.5)][2])
    Ion = dev.current(r["phi"], 0.5)
    I = np.array([out[(vg, 0.5)][0] for vg in (0.0, 0.05, 0.1, 0.15)])
    ss = float(np.mean(0.05 / np.log10(I[1:] / I[:-1]))) * 1e3
    bl = (out[(0.0, 0.05)][1] - out[(0.0, 0.5)][1]) / 0.45 * 1e3
    It = tob(dev, out[(0.0, 0.5)][2], 0.5)
    share = 1 - It / out[(0.0, 0.5)][0]
    res[Lg] = dict(SS=ss, barrier_lowering=bl, Ioff=float(I[0]), Ion=Ion, tunnel_share=share,
                   barrier=float(out[(0.0, 0.5)][1]), phi=out[(0.0, 0.5)][2], dev=dev)
    rows.append((Lg, f"{ss:.1f}", f"{bl:.0f}", f"{out[(0.0, 0.5)][1]*1e3:.0f}", f"{I[0]:.3g}", f"{Ion:.0f}",
                 f"{Ion/I[0]:.1e}", f"{share*100:.0f} %"))
print(f"계산 {time.time()-t0:.0f} s (V_D = 0.5 V, 꺼짐 = V_G 0, 켜짐 = V_G 0.6)")
table(rows, ["L_g (nm)", "SS (mV/dec)", "장벽 낮아짐 (meV/V)", "장벽 (meV)", "I_off (μA/μm)", "I_on", "I_on/I_off", "꺼짐 터널링 몫"])

# WKB: L_g = 5 nm, 꺼짐, 부대역 1 의 투과율
dev, phi = res[5.0]["dev"], res[5.0]["phi"]
E1 = dev.subbands(phi)[0][:, 0]
top = E1.max()
Es = top - np.array([0.02, 0.05, 0.1, 0.15, 0.2])
T_negf = Device1D(E1, dev.m_x, dev.dx).transmission(Es)
T_wkb = [np.exp(-2 * np.trapezoid(np.sqrt(np.clip(E1 - e, 0, None) * dev.m_x / HB2M0), dev.x)) for e in Es]
rows = [(f"{(top-e)*1e3:.0f}", f"{a:.3e}", f"{b:.3e}", f"{a/b:.2f}") for e, a, b in zip(Es, T_negf, T_wkb)]
print("\nL_g = 5 nm 꺼짐, 부대역 1 의 장벽 아래 투과율")
table(rows, ["꼭대기 아래 (meV)", "NEGF", "WKB", "비"])

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
L = np.array(Lgs)
ax[0].plot(L, [res[l]["SS"] for l in Lgs], "o-"); ax[0].axhline(59.5, color="k", ls=":")
ax[0].set_xlabel("L_g (nm)"); ax[0].set_ylabel("SS (mV/dec)"); ax[0].set_title("문턱 아래 기울기")
ax[1].semilogy(L, [res[l]["Ioff"] for l in Lgs], "o-", label="I_off (V_G = 0)")
ax[1].semilogy(L, [res[l]["Ioff"] * (1 - res[l]["tunnel_share"]) for l in Lgs], "s--", label="그중 열전자 (꼭대기 모형)")
ax[1].set_xlabel("L_g (nm)"); ax[1].set_ylabel("μA/μm"); ax[1].legend(); ax[1].set_title("꺼짐 전류와 터널링")
for l in (20.0, 10.0, 5.0):
    dv = res[l]["dev"]
    ax[2].plot(dv.x - dv.L_sd - l / 2, dv.subbands(res[l]["phi"])[0][:, 0], label=f"L_g = {l:g}")
ax[2].axhline(0, color="k", ls=":"); ax[2].axhline(-0.5, color="C3", ls=":")
ax[2].set_xlabel("x - 채널 가운데 (nm)"); ax[2].set_ylabel("E1(x) (eV)"); ax[2].legend(); ax[2].set_title("꺼짐 상태 장벽 (V_D = 0.5)")
plt.tight_layout(); plt.savefig(d / "scaling.png"); plt.close()
save_json(d, {str(l): {k: v for k, v in res[l].items() if k not in ("phi", "dev")} for l in Lgs})
