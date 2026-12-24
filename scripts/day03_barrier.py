"""1/14: 사각 장벽. NEGF vs 해석해, 격자 수렴 (칸 평균 vs 점 샘플링)."""
import numpy as np
from _common import outdir, plt, save_json, table

from negf.analytic import rect_barrier_T
from negf.chain import Device1D
from negf.devices import rect_barrier

d = outdir("day03")
V0, L, m = 0.3, 3.0, 0.067
E = np.linspace(0.005, 0.6, 400)
exact = rect_barrier_T(E, V0, L, m)
T01 = rect_barrier(V0, L, m, 0.1).transmission(E)

Eck = np.array([0.05, 0.1, 0.2, 0.35, 0.5])
ex = rect_barrier_T(Eck, V0, L, m)
a_list = [0.5, 0.25, 0.125, 0.0625]
err_cell, err_pt = [], []
for a in a_list:
    err_cell.append(np.abs(rect_barrier(V0, L, m, a).transmission(Eck) / ex - 1).max())
    x = np.arange(int(round(13 / a)) + 1) * a
    err_pt.append(np.abs(Device1D(np.where((x > 5) & (x < 8), V0, 0.0), m, a).transmission(Eck) / ex - 1).max())

R = rect_barrier(V0, L, m, 0.1).reflection(E)

fig, ax = plt.subplots(1, 3, figsize=(14, 4))
ax[0].semilogy(E, exact, "k-", label="해석해")
ax[0].semilogy(E[::8], T01[::8], "o", ms=4, label="NEGF, a = 0.1 nm")
ax[0].axvline(V0, color="gray", ls=":"); ax[0].set_xlabel("E (eV)"); ax[0].set_ylabel("T"); ax[0].legend()
ax[0].set_title("사각 장벽 0.3 eV, 3 nm (GaAs 질량)")
ax[1].loglog(a_list, err_cell, "o-", label="칸 평균")
ax[1].loglog(a_list, err_pt, "s-", label="점 샘플링")
aa = np.array(a_list)
ax[1].loglog(aa, err_cell[0] * (aa / aa[0]) ** 2, "k:", label="기울기 2")
ax[1].loglog(aa, err_pt[0] * (aa / aa[0]), "k--", label="기울기 1")
ax[1].set_xlabel("a (nm)"); ax[1].set_ylabel("최대 상대 오차"); ax[1].legend(); ax[1].set_title("격자 수렴")
ax[2].plot(E, np.abs(T01 + R - 1)); ax[2].set_yscale("log"); ax[2].set_xlabel("E (eV)")
ax[2].set_title("|T + R - 1| (확률 보존)")
plt.tight_layout(); plt.savefig(d / "barrier.png"); plt.close()

rows = [(a, f"{c:.2e}", f"{p:.2e}", f"{err_cell[i-1]/c:.2f}" if i else "-", f"{err_pt[i-1]/p:.2f}" if i else "-")
        for i, (a, c, p) in enumerate(zip(a_list, err_cell, err_pt))]
table(rows, ["a (nm)", "칸 평균 오차", "점 샘플링 오차", "칸 비율", "점 비율"])
print(f"\n|T + R - 1| 최대: {np.abs(T01 + R - 1).max():.1e}")
print(f"E = 0.1 eV: T = {rect_barrier_T(0.1, V0, L, m):.3e}  (e^(-2κL) = {np.exp(-2*np.sqrt(0.2*m/0.0381)*L):.3e})")
save_json(d, {"a": a_list, "err_cell": err_cell, "err_point": err_pt, "unitarity": float(np.abs(T01 + R - 1).max())})
