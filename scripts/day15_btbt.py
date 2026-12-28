"""1/28: P1 sp3s* 강결합의 복소 밴드 → 두 밴드 모형 → 대역간 터널링 (Kane, Landau-Zener)."""
import numpy as np
from _common import outdir, plt, save_json, table

from negf.constants import HB2M0
from negf.sp3s import LATTICE_NM, VOGL, gamma_gap, hamiltonian, kappa_gap
from negf.twoband import TwoBand1D, kane_T_uniform, kappa_kane

d = outdir("day15")

# ① 복소 밴드 (GaAs, Γ 갭)
P = VOGL["GaAs"]
a = LATTICE_NM["GaAs"]
ev, ec = gamma_gap(P)
Eg = ec - ev
E = np.linspace(ev + 0.01, ec - 0.01, 41)
kap = kappa_gap(E, P, a)
m_fit = 4 * HB2M0 * np.nanmax(kap) ** 2 / Eg
kk = kappa_kane(E, ec, ev, m_fit)
print(f"GaAs (Vogl sp3s*): Γ 갭 {Eg:.3f} eV, 갭 가운데 최대 κ = {np.nanmax(kap):.3f} /nm → 2 밴드 질량 m* = {m_fit:.4f}")
print(f"강결합 κ 와 2 밴드 κ 의 최대 상대 차이 (갭 안): {np.nanmax(np.abs(kap/kk - 1)[3:-3])*100:.1f} %")
kz = np.linspace(0, 0.5, 60)
bands = np.array([np.linalg.eigvalsh(hamiltonian([0, 0, k], P)) for k in kz])

# ② 균일 전기장: NEGF vs Kane (= Landau-Zener)
m, Eg2, aa, Dl = 0.05, 1.0, 0.1, 1.2
Fs = np.array([0.07, 0.1, 0.14, 0.2])
res = {}
for f in (0.0, 0.05):
    lnT = []
    for F in Fs:
        Ld = (Eg2 + Dl) / F
        x = np.arange(int(round((20 + Ld) / aa)) + 1) * aa
        U = -F * np.clip(x - 10, 0, Ld)
        dev = TwoBand1D(U, Eg2, m, aa, f_wilson=f)
        lnT.append(np.log(dev.transmission(-Eg2 / 2 - Dl / 2 + np.linspace(-0.1, 0.1, 5))).mean())
    res[f] = np.array(lnT)
kane = np.log(kane_T_uniform(Fs, Eg2, m))
rows = [(F, f"{np.exp(k):.3e}", f"{np.exp(res[0.0][i]):.3e}", f"{np.exp(res[0.05][i]):.3e}", f"{np.exp(res[0.05][i]-k):.2f}")
        for i, (F, k) in enumerate(zip(Fs, kane))]
print("\n② 균일 전기장 대역간 터널링 (E_g = 1 eV, m* = 0.05)")
table(rows, ["F (V/nm)", "Kane", "NEGF (w = 0)", "NEGF (w: 5 %)", "NEGF/Kane"])
for f in (0.0, 0.05):
    p = np.polyfit(1 / Fs, res[f], 1)
    print(f"  w {'없음' if f == 0 else '5 %'}: ln T 기울기 {p[0]:.4f} (Kane {-np.pi*np.sqrt(m)*Eg2**1.5/(4*np.sqrt(HB2M0)):.4f}), 앞 계수 {np.exp(p[1]):.3f}")

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].plot(kz, bands, "k", lw=0.8); ax[0].set_ylim(-3, 4); ax[0].set_xlabel("k_z (2π/a)"); ax[0].set_ylabel("E (eV)")
ax[0].set_title("GaAs sp3s* (P1): Γ → X 절반")
ax[1].plot(kap, E, "o", ms=3, label="sp3s* 복소 밴드"); ax[1].plot(kk, E, "-", label=f"2 밴드 (m* = {m_fit:.3f})")
ax[1].set_xlabel("κ (1/nm)"); ax[1].set_ylabel("E (eV)"); ax[1].legend(); ax[1].set_title("갭 안의 감쇠 상수")
ax[2].plot(1 / Fs, kane, "k-", label="Kane / Landau-Zener"); ax[2].plot(1 / Fs, res[0.0], "s", label="NEGF, w = 0 (두 배 문제)")
ax[2].plot(1 / Fs, res[0.05], "o", label="NEGF, w = 5 %"); ax[2].set_xlabel("1/F (nm/V)"); ax[2].set_ylabel("ln T"); ax[2].legend()
plt.tight_layout(); plt.savefig(d / "btbt.png"); plt.close()
save_json(d, {"GaAs_gap": Eg, "m_fit": m_fit, "prefactor_w0": float(np.exp(np.polyfit(1/Fs, res[0.0], 1)[1])),
              "prefactor_w5": float(np.exp(np.polyfit(1/Fs, res[0.05], 1)[1]))})
