"""2/2: Büttiker 탐침 산란. 탄도 → 확산, 그리고 탄도율 (ballisticity)."""
import time
import numpy as np
from _common import outdir, plt, save_json, table

from negf.buttiker import ProbeChain
from negf.constants import G0, HB2M0, HBAR_EVS, KT300, fermi
from negf.mixing import AndersonMixer
from negf.scf1d import Wire1D

d = outdir("day19")
m, a = 0.19, 0.25

# ① 균일한 와이어: 1/T = 1 + L/λ, λ = 2ħv/γ ?
rows, fits = [], {}
Ls = np.array([5, 10, 20, 40, 80.0])
E = 0.05
for g in (0.002, 0.005, 0.01, 0.02):
    inv = []
    for L in Ls:
        c = ProbeChain(np.zeros(int(L / a) + 1), m, a, g)
        TL, TR, _ = c.T_eff(E)
        inv.append(1 / TL)
    p = np.polyfit(Ls, inv, 1)
    k = np.arccos(1 - E / (2 * c.t)) / a
    v = 2 * c.t * a * np.sin(k * a) / HBAR_EVS
    lam = 1 / p[0]
    fits[g] = (Ls, inv, p)
    rows.append((g, f"{p[1]:.3f}", f"{lam:.1f}", f"{2*HBAR_EVS*v/g:.1f}", f"{lam*g/(HBAR_EVS*v):.3f}"))
print("① 균일 와이어 (E = 50 meV): 1/T_eff = 절편 + L/λ")
table(rows, ["γ (eV)", "절편", "λ 맞춤 (nm)", "2ħv/γ (nm)", "λγ/(ħv)"])
c = ProbeChain(np.zeros(161), m, a, 0.01)
TL, TR, _ = c.T_eff(0.05)
print(f"전류 보존 (왼쪽 기준 - 오른쪽 기준): {abs(TL-TR):.1e}")

# ② 게이트 와이어의 탄도율: 채널에만 산란, λ(E = kT) = 10 nm
lam_t = 10.0
k = np.sqrt(KT300 * m / HB2M0)
v = 2 * HB2M0 * k / m / HBAR_EVS
gam = 2 * HBAR_EVS * v / lam_t
print(f"\n② 채널 산란 γ = {gam*1e3:.1f} meV (전자 에너지 kT 에서 λ = {lam_t} nm; λ ∝ 속도라 빠른 전자는 더 멀리 감)")
rows, B = [], {}
t0 = time.time()
for L in (10.0, 20.0, 40.0):
    # 에너지 점 1500: 400 이면 40 nm 채널에서 전하가 들쭉날쭉해 자기일관이 3 mV 에서 멈춰요 (day21 노트)
    w = Wire1D(L_s=10, L_ch=L, L_d=10, a=a, lam=2.12, phi_ms=0.4, n_energy=1500)
    for VD in (0.05, 0.3):
        r = w.solve(VD=VD, VG=0.5, mixer=AndersonMixer(1.0, 5, restart=1.5))
        assert r["converged"], f"자기일관 미수렴: L = {L}, V_D = {VD}, 마지막 |Δφ| = {r['history'][-1]:.1e}"
        c = ProbeChain(-r["phi"], m, a, np.where((w.x > 10) & (w.x < 10 + L), gam, 0.0))
        Eg = np.linspace(min(c.U_L, c.U_R) + 1e-6, 25 * KT300, 300)
        df = fermi(Eg, 0, KT300) - fermi(Eg, -VD, KT300)
        Ib = G0 * np.trapezoid(c.transmission(Eg) * df, Eg)
        Is = G0 * np.trapezoid(c.T_eff_batch(Eg) * df, Eg)
        b = Is / Ib
        B[(L, VD)] = b
        rows.append((L, VD, r["iterations"], f"{Ib*1e6:.3f}", f"{Is*1e6:.3f}", f"{b:.2f}", f"{lam_t/(lam_t+L):.2f}", f"{b*L/(1-b):.0f}"))
print(f"계산 {time.time()-t0:.0f} s (전위는 탄도 자기일관 해를 그대로 씀)")
table(rows, ["L_ch", "V_D", "반복", "탄도 I (μA)", "산란 I (μA)", "탄도율 B", "λ/(λ+L), λ = 10", "실효 λ = BL/(1-B)"])

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for g, (L, inv, p) in fits.items():
    l, = ax[0].plot(L, inv, "o", label=f"γ = {g} eV")
    ax[0].plot(L, np.polyval(p, L), "-", color=l.get_color())
ax[0].set_xlabel("L (nm)"); ax[0].set_ylabel("1 / T_eff"); ax[0].legend(); ax[0].set_title("탄도 → 확산: 저항이 길이에 비례")
for VD, mk in ((0.05, "o-"), (0.3, "s-")):
    ax[1].plot([10, 20, 40], [B[(L, VD)] for L in (10.0, 20.0, 40.0)], mk, label=f"NEGF, V_D = {VD}")
Lc = np.linspace(5, 45, 50)
ax[1].plot(Lc, lam_t / (lam_t + Lc), "k:", label="λ/(λ+L), λ = 10 nm")
ax[1].set_xlabel("채널 길이 (nm)"); ax[1].set_ylabel("탄도율 B = I/I_탄도"); ax[1].legend(); ax[1].set_title("게이트 와이어 (V_G = 0.5)")
plt.tight_layout(); plt.savefig(d / "scattering.png"); plt.close()
save_json(d, {"gamma_eV": gam, "B": {f"{k[0]}_{k[1]}": v for k, v in B.items()}})
