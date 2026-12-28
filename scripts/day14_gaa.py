"""1/27: 자연 길이 λ 모형을 2D 결과로 검증한 뒤, GAA 나노와이어 vs 2중 게이트."""
import json
import numpy as np
from _common import ROOT, outdir, plt, save_json, table

from negf.mixing import AndersonMixer
from negf.scf1d import Wire1D

d = outdir("day14")


def lam_dg(t_si, t_ox, es=11.7, eo=3.9):
    """2중 게이트 (Yan 1992):  λ = sqrt(ε_si t_si t_ox / 2ε_ox)"""
    return np.sqrt(es * t_si * t_ox / (2 * eo))


def lam_gaa(dia, t_ox, es=11.7, eo=3.9):
    """원통 GAA (Auth & Plummer 1997): λ² = [2ε_si d² ln(1 + 2t_ox/d) + ε_ox d²] / (16 ε_ox)"""
    return np.sqrt((2 * es * dia ** 2 * np.log(1 + 2 * t_ox / dia) + eo * dia ** 2) / (16 * eo))


lD, lG = lam_dg(3.0, 1.0), lam_gaa(3.0, 1.0)
print(f"자연 길이: 2중 게이트 (3 nm 막, 1 nm 산화막) λ = {lD:.2f} nm,  GAA (지름 3 nm) λ = {lG:.2f} nm")


def run(lam, Lg):
    w = Wire1D(L_s=10.0, L_ch=Lg, L_d=10.0, a=0.25, lam=lam, phi_ms=0.4, n_energy=400)
    out = {}
    for VD in (0.05, 0.5):
        phi = None
        for VG in (0.0, 0.05, 0.1):
            r = w.solve(VD=VD, VG=VG, mixer=AndersonMixer(1.0, 5, restart=1.5), phi0=phi)
            phi = r["phi"]
            out[(VG, VD)] = (w.current(phi, VD), (-phi).max())
    I = np.array([out[(vg, 0.5)][0] for vg in (0.0, 0.05, 0.1)])
    ss = float(np.mean(0.05 / np.log10(I[1:] / I[:-1]))) * 1e3
    bl = (out[(0.0, 0.05)][1] - out[(0.0, 0.5)][1]) / 0.45 * 1e3
    return ss, bl


p12 = ROOT / "results" / "day12" / "summary.json"
two_d = json.loads(p12.read_text()) if p12.exists() else None
if two_d is None:
    print("(results/day12/summary.json 이 없어요: day12_scaling.py 를 먼저 돌리면 2D 비교가 표에 들어가요)")
Lgs = [20.0, 15.0, 10.0, 7.0, 5.0]
rows, R = [], {}
for Lg in Lgs:
    R[Lg] = (run(lD, Lg), run(lG, Lg))
    (sD, bD), (sG, bG) = R[Lg]
    s2 = f"{two_d[str(Lg)]['SS']:.1f}" if two_d else "-"
    b2 = f"{two_d[str(Lg)]['barrier_lowering']:.0f}" if two_d else "-"
    rows.append((Lg, f"{Lg/lD:.1f}", s2, f"{sD:.1f}", b2, f"{bD:.0f}", f"{sG:.1f}", f"{bG:.0f}"))
table(rows, ["L_g", "L_g/λ_DG", "SS 2D", "SS λ 모형 (DG)", "장벽↓ 2D (meV/V)", "장벽↓ λ (DG)", "SS GAA", "장벽↓ GAA"])

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
L = np.array(Lgs)
if two_d:
    ax[0].plot(L, [two_d[str(l)]["SS"] for l in Lgs], "ko-", label="2D NEGF (DG)")
    ax[1].plot(L, [two_d[str(l)]["barrier_lowering"] for l in Lgs], "ko-", label="2D NEGF (DG)")
ax[0].plot(L, [R[l][0][0] for l in Lgs], "s--", label=f"λ 모형 DG ({lD:.2f} nm)")
ax[0].plot(L, [R[l][1][0] for l in Lgs], "^--", label=f"λ 모형 GAA ({lG:.2f} nm)")
ax[0].axhline(59.5, color="gray", ls=":"); ax[0].set_xlabel("L_g (nm)"); ax[0].set_ylabel("SS (mV/dec)"); ax[0].legend()
ax[1].plot(L, [R[l][0][1] for l in Lgs], "s--", label="λ 모형 DG"); ax[1].plot(L, [R[l][1][1] for l in Lgs], "^--", label="λ 모형 GAA")
ax[1].set_xlabel("L_g (nm)"); ax[1].set_ylabel("장벽 낮아짐 (meV/V)"); ax[1].legend()
plt.tight_layout(); plt.savefig(d / "gaa_vs_dg.png"); plt.close()
save_json(d, {"lambda_dg": lD, "lambda_gaa": lG, "rows": [list(map(str, r)) for r in rows]})
