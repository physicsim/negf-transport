"""1/15: 이중 장벽 공명 터널링 다이오드 (RTD).
① 공명 폭 = 준속박 상태의 수명 (Breit-Wigner)  ② 장벽 두께에 따른 폭  ③ I-V 와 부성 미분 저항."""
import numpy as np
from _common import outdir, plt, save_json, table

from negf.analytic import double_barrier, transfer_T
from negf.constants import HB2M0, HBAR_EVS, KT300
from negf.devices import rtd
from negf.transport import adaptive_grid, tsu_esaki_J

d = outdir("day04")
m, V0, Lw = 0.067, 0.3, 5.0
EF = 0.05            # 도핑된 접촉의 페르미 준위 (전도대 바닥 위)

# ① 기본 소자: 장벽 3 nm, 우물 5 nm
dev = rtd(0.0)
E, T = adaptive_grid(dev.transmission, 1e-4, 0.6, tol=1e-3)
Er, G = dev.quasi_bound_states(0.088)
Ef = np.linspace(Er - 5 * G, Er + 5 * G, 4001)
Tf = dev.transmission(Ef)
half = Ef[Tf > 0.5]
fwhm = half.max() - half.min()
edges, U, _ = double_barrier(V0, 3.0, Lw)
Tc = transfer_T(Ef, edges, U, m)
print(f"공명 E_r = {Er*1e3:.2f} meV, Γ = {G*1e3:.3f} meV (복소 고유값), 반치폭 = {fwhm*1e3:.3f} meV, 수명 ħ/Γ = {HBAR_EVS/G*1e15:.0f} fs")
print(f"무한 우물 근사 E1 = {HB2M0/m*(np.pi/Lw)**2*1e3:.1f} meV (장벽이 유한해서 실제는 더 낮음)")
print(f"적응 격자 점 수: {len(E)} (균일 격자로 피크를 10 점에 잡으려면 {int(0.6/(fwhm/10))} 점)")

# ② 장벽 두께 → 폭: Γ ∝ e^{-2κ Lb}
rows, Lbs, Gs = [], [2.0, 2.5, 3.0, 3.5, 4.0, 5.0], []
for Lb in Lbs:
    dv = rtd(0.0, Lb=Lb)
    e_r, g = dv.quasi_bound_states(0.085)
    Gs.append(g)
    kap = np.sqrt((V0 - e_r) * m / HB2M0)
    rows.append((Lb, f"{e_r*1e3:.2f}", f"{g*1e3:.4f}", f"{HBAR_EVS/g*1e12:.3f}", f"{kap:.3f}"))
table(rows, ["장벽 (nm)", "E_r (meV)", "Γ (meV)", "수명 (ps)", "κ (1/nm)"])
slope = np.polyfit(Lbs, np.log(Gs), 1)[0]
kap = np.sqrt((V0 - Er) * m / HB2M0)
print(f"ln Γ 기울기 = {slope:.3f} /nm,  -2κ = {-2*kap:.3f} /nm")

# ③ I-V (Tsu-Esaki, 300 K)
Vs = np.round(np.arange(0, 0.501, 0.01), 3)
J, T_at = [], {}
for V in Vs:
    dv = rtd(V)
    e, t = adaptive_grid(dv.transmission, 1e-5, EF + 0.55, tol=1e-3)
    J.append(tsu_esaki_J(e, t, EF, EF - V, KT300, m))
    if V in (0.0, 0.1, 0.14, 0.2):
        T_at[V] = (e, t)
J = np.array(J)
ip = int(np.argmax(J[: int(0.3 / 0.01)]))
iv = ip + int(np.argmin(J[ip: int(0.4 / 0.01)]))
print(f"\n피크 V = {Vs[ip]:.2f} V, J = {J[ip]:.3e} A/cm²;  골 V = {Vs[iv]:.2f} V, J = {J[iv]:.3e};  PVR = {J[ip]/J[iv]:.1f}")
print(f"예상: 공명이 이미터 전도대 바닥을 지날 때 끊김 ≈ 2·E_r = {2*Er:.3f} V (우물 중심에 V/2 가 걸린다고 보면)")

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].semilogy(E, T, label="NEGF a = 0.1 nm")
ax[0].semilogy(Ef, Tc, "k:", label="연속 해석해")
ax[0].set_xlabel("E (eV)"); ax[0].set_ylabel("T"); ax[0].set_title("공명 투과 (바이어스 0)"); ax[0].legend()
ax[1].semilogy(Lbs, np.array(Gs) * 1e3, "o-", label="Γ (복소 고유값)")
ax[1].semilogy(Lbs, Gs[0] * 1e3 * np.exp(-2 * kap * (np.array(Lbs) - Lbs[0])), "k--", label="∝ e^{-2κL_b}")
ax[1].set_xlabel("장벽 두께 (nm)"); ax[1].set_ylabel("Γ (meV)"); ax[1].legend(); ax[1].set_title("장벽이 두꺼우면 공명이 좁아짐")
ax[2].plot(Vs, J / 1e3, "o-", ms=3)
ax[2].set_xlabel("V (V)"); ax[2].set_ylabel("J (kA/cm²)"); ax[2].set_title(f"I-V (300 K, E_F = {EF} eV): PVR {J[ip]/J[iv]:.1f}")
plt.tight_layout(); plt.savefig(d / "rtd.png"); plt.close()

fig, ax = plt.subplots(figsize=(6, 4))
for V, (e, t) in T_at.items():
    ax.semilogy(e, t, label=f"V = {V} V")
ax.axvline(0, color="gray", lw=0.5); ax.set_xlabel("E (eV, 왼쪽 접촉 전도대 바닥 = 0)"); ax.set_ylabel("T")
ax.legend(); ax.set_title("바이어스에 따라 공명이 내려감"); plt.tight_layout(); plt.savefig(d / "rtd_T_bias.png"); plt.close()

save_json(d, {"E_r_meV": Er * 1e3, "Gamma_meV": G * 1e3, "fwhm_meV": fwhm * 1e3, "lifetime_fs": HBAR_EVS / G * 1e15,
              "slope_lnGamma": slope, "minus_2kappa": -2 * kap, "V": Vs.tolist(), "J_Acm2": J.tolist(),
              "peak_V": float(Vs[ip]), "valley_V": float(Vs[iv]), "PVR": float(J[ip] / J[iv])})
