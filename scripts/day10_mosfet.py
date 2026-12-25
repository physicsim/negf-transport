"""1/22: 2D 2중 게이트 MOSFET 자기일관 (2D 포아송 + 모드 공간 NEGF)."""
import time
import numpy as np
from _common import outdir, plt, save_json, table

from negf.mosfet import DGMOSFET

d = outdir("day10")
dev = DGMOSFET()      # L_g 10, 소스·드레인 10, 실리콘 3, 산화막 1 nm, 1e20 cm⁻³
print(f"격자 {dev.Nx} × {dev.Ny} (포아송), 실리콘 안 y 점 {len(dev.jsi)}, 부대역 {dev.n_sub}")

cases, rows = {}, []
for VG, VD in [(0.0, 0.0), (0.5, 0.0), (0.5, 0.5)]:
    t0 = time.time()
    r = dev.solve(VG, VD)
    cases[(VG, VD)] = r
    E, _ = dev.subbands(r["phi"])
    I = dev.current(r["phi"], VD)
    rows.append((VG, VD, r["iterations"], f"{time.time()-t0:.1f}", f"{E[:,0].max()*1e3:.0f}", f"{I:.3g}"))
table(rows, ["V_G", "V_D", "반복", "시간 (s)", "장벽 꼭대기 E1 (meV)", "I (μA/μm)"])

r = cases[(0.0, 0.0)]
n = dev.charge(r["phi"], 0.0)
print(f"\n평형 소스·드레인 안쪽 전자 / 도핑: {n[4, dev.jsi].mean()/0.1:.4f}, {n[-5, dev.jsi].mean()/0.1:.4f} (전하 중성이면 1)")

# 격자 수렴 (V_G = 0.1, 0.5; V_D = 0.5)
rows = []
for dx, dy in [(0.25, 0.25), (0.2, 0.2), (0.25, 0.125)]:
    dd = DGMOSFET(dx=dx, dy=dy)
    vals = [dd.current(dd.solve(vg, 0.5)["phi"], 0.5) for vg in (0.1, 0.5)]
    rows.append((dx, dy, f"{vals[0]:.4g}", f"{vals[1]:.4g}"))
print("\n격자 수렴 (V_D = 0.5 V, μA/μm)")
table(rows, ["dx (nm)", "dy (nm)", "V_G = 0.1", "V_G = 0.5"])

fig, ax = plt.subplots(2, 2, figsize=(13, 8))
for k, ((VG, VD), rr) in enumerate([((0.0, 0.0), cases[(0.0, 0.0)]), ((0.5, 0.5), cases[(0.5, 0.5)])]):
    E, chi2 = dev.subbands(rr["phi"])
    a_ = ax[0, k]
    for j in range(dev.n_sub):
        a_.plot(dev.x, E[:, j], label=f"부대역 {j+1}")
    a_.axhline(0, color="k", ls=":", lw=0.8); a_.axhline(-VD, color="C3", ls=":", lw=0.8)
    a_.axvspan(dev.L_sd, dev.L_sd + dev.L_g, color="gray", alpha=0.1)
    a_.set_ylim(-0.7, 0.6); a_.set_xlabel("x (nm)"); a_.set_ylabel("E_n(x) (eV)"); a_.legend(fontsize=8)
    a_.set_title(f"부대역 (V_G = {VG}, V_D = {VD}), 회색 = 게이트")
    nn = dev.charge(rr["phi"], VD)
    im = ax[1, k].imshow(np.log10(nn.T + 1e-8), origin="lower", aspect="auto", vmin=-5, vmax=-0.7,
                         extent=[0, dev.Lx, 0, dev.Ly], cmap="viridis")
    ax[1, k].axhline(dev.t_ox, color="w", lw=0.5); ax[1, k].axhline(dev.t_ox + dev.T_si, color="w", lw=0.5)
    ax[1, k].set_xlabel("x (nm)"); ax[1, k].set_ylabel("y (nm)"); ax[1, k].set_title("log10 n (nm⁻³)")
    plt.colorbar(im, ax=ax[1, k])
plt.tight_layout(); plt.savefig(d / "mosfet_bands.png"); plt.close()

fig, ax = plt.subplots(figsize=(5, 3.5))
for (VG, VD), rr in cases.items():
    ax.semilogy(rr["history"], "o-", label=f"V_G = {VG}, V_D = {VD}")
ax.set_xlabel("반복"); ax.set_ylabel("max |Δφ| (V)"); ax.legend(); ax.set_title("2D 자기일관 수렴 (Anderson)")
plt.tight_layout(); plt.savefig(d / "mosfet_convergence.png"); plt.close()
save_json(d, {"grid": [list(map(str, r)) for r in rows]})
