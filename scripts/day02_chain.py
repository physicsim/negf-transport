"""1/13: 강결합 사슬, 자기에너지, 완전한 사슬의 투과율."""
import numpy as np
from _common import outdir, plt, save_json, table

from negf.chain import Device1D, ka_of, lead_self_energy
from negf.constants import HB2M0, HBAR_EVS

d = outdir("day02")
m, a = 0.067, 0.5
dev = Device1D(np.zeros(30), m, a)
t = dev.t
E = np.linspace(-0.5 * t, 4.5 * t, 1001)
S = lead_self_energy(E, 0, t)
T = dev.transmission(E)

k = np.linspace(0, np.pi / a, 400)
E_lat = 2 * t * (1 - np.cos(k * a))
E_par = HB2M0 / m * k ** 2

fig, ax = plt.subplots(1, 3, figsize=(14, 4))
ax[0].plot(k * a / np.pi, E_lat, label="격자 2t(1 - cos ka)")
ax[0].plot(k * a / np.pi, E_par, "--", label="포물선 ħ²k²/2m")
ax[0].set_ylim(0, 4.2 * t); ax[0].set_xlabel("ka / π"); ax[0].set_ylabel("E (eV)"); ax[0].legend()
ax[0].set_title(f"분산 (a = {a} nm, t = {t:.3f} eV)")
ax[1].plot(E / t, S.real / t, label="Re Σ / t")
ax[1].plot(E / t, S.imag / t, label="Im Σ / t")
ax[1].axvspan(0, 4, color="gray", alpha=0.1)
ax[1].set_xlabel("E / t"); ax[1].legend(); ax[1].set_title("자기에너지 (회색 = 밴드)")
ax[2].plot(E / t, T); ax[2].set_xlabel("E / t"); ax[2].set_ylabel("T(E)"); ax[2].set_title("완전한 사슬: 밴드 안 T = 1")
plt.tight_layout(); plt.savefig(d / "chain.png"); plt.close()

# Γ = ħ v / a 확인, 포물선 근사가 맞는 범위
Ec = np.array([0.01, 0.05, 0.1, 0.2]) * 4 * t
ka = ka_of(Ec, 0, t)
Gam = -2 * lead_self_energy(Ec, 0, t).imag
v = 2 * t * a * np.sin(ka) / HBAR_EVS
E_par_at = HB2M0 / m * (ka / a) ** 2
rows = [(f"{e:.4f}", f"{x/np.pi:.3f}", f"{g:.4e}", f"{HBAR_EVS*vv/a:.4e}", f"{(E_par_at[i]-e)/e*100:.2f} %")
        for i, (e, x, g, vv) in enumerate(zip(Ec, ka, Gam, v))]
table(rows, ["E (eV)", "ka/π", "Γ = -2 Im Σ", "ħv/a", "포물선과 차이"])
print(f"\n밴드 밖 (E = -0.5t, 4.5t) T = {T[0]:.1e}, {T[-1]:.1e}; 밴드 안 최소 T = {T[(E>0.001*t)&(E<3.999*t)].min():.12f}")
save_json(d, {"t_eV": t, "min_T_inside": float(T[(E > 0.001 * t) & (E < 3.999 * t)].min())})
