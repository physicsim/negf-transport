"""1/19: 자기일관 포아송-NEGF (1D n+/i/n+ 나노와이어). 왜 단순 반복이 안 되고 비선형 포아송이 되나."""
import time
import numpy as np
from _common import outdir, plt, save_json, table

from negf.mixing import SimpleMixer
from negf.scf1d import Wire1D

d = outdir("day07")
w = Wire1D()          # 소스 10 / 채널 20 / 드레인 10 nm, 1e20 cm⁻³, 단면 9 nm², 게이트 없음
print(f"격자 {w.N} 점, 소스 중성 전위 φ_S = {w.phi_S:.3f} V (E_F 가 전도대 위 {w.phi_S:.3f} eV: 축퇴)")

runs = {
    "선형 포아송 + 단순 혼합 α=0.1": dict(nonlinear=False, mixer=SimpleMixer(0.1)),
    "선형 포아송 + 단순 혼합 α=0.01": dict(nonlinear=False, mixer=SimpleMixer(0.01)),
    "비선형 (볼츠만 예측자)": dict(predictor="boltzmann"),
    "비선형 (페르미 예측자)": dict(predictor="fermi"),
}
rows, hist, res = [], {}, {}
for VD in (0.0, 0.3):
    for name, kw in runs.items():
        if VD > 0 and name.startswith("선형"):
            continue          # 선형 포아송은 끝 전위를 고정해야 해서 평형에서만 비교
        t0 = time.time()
        r = w.solve(VD=VD, max_iter=150, **kw)
        hist[(VD, name)] = r["history"]
        rows.append((VD, name, r["iterations"] if r["converged"] else f"실패 ({r['iterations']})",
                     f"{r['history'][-1]:.1e}", f"{time.time()-t0:.1f}"))
        if r["converged"]:
            res[VD] = r
table(rows, ["V_D", "방법", "반복", "마지막 |Δφ| (V)", "시간 (s)"])

I = w.current(res[0.3]["phi"], 0.3)
print(f"\nV_D = 0.3 V 전류 {I*1e6:.2f} μA (한계 G0·V = {7.748e-5*0.3*1e6:.1f} μA)")
print(f"V_D = 0 전류 {w.current(res[0.0]['phi'], 0.0):.1e} A (평형이면 0)")
mid = w.N // 2
print(f"채널 가운데 전자 밀도: {res[0.0]['n'][mid]:.2e} nm⁻³ (V_D=0), {res[0.3]['n'][mid]:.2e} (0.3 V)")

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for (VD, name), h in hist.items():
    if VD == 0.0:
        ax[0].semilogy(h, label=name)
ax[0].axhline(1e-5, color="k", ls=":"); ax[0].set_ylim(1e-6, 10)
ax[0].set_xlabel("반복"); ax[0].set_ylabel("max |G(φ) - φ| (V)"); ax[0].legend(fontsize=8); ax[0].set_title("수렴 (V_D = 0)")
for VD, r in res.items():
    ax[1].plot(w.x, -r["phi"], label=f"V_D = {VD}")
ax[1].axhline(0, color="k", ls=":", lw=0.8); ax[1].axhline(-0.3, color="C1", ls=":", lw=0.8)
ax[1].set_xlabel("x (nm)"); ax[1].set_ylabel("전도대 U = -φ (eV)"); ax[1].legend(); ax[1].set_title("자기일관 전도대 (점선 = μ_S, μ_D)")
for VD, r in res.items():
    ax[2].semilogy(w.x, r["n"], label=f"V_D = {VD}")
ax[2].semilogy(w.x, w.ND + 1e-8, "k:", label="도핑"); ax[2].set_ylim(1e-5, 0.3)
ax[2].set_xlabel("x (nm)"); ax[2].set_ylabel("n (nm⁻³)"); ax[2].legend(); ax[2].set_title("전자 밀도")
plt.tight_layout(); plt.savefig(d / "scf1d.png"); plt.close()
save_json(d, {"rows": [list(map(str, r)) for r in rows], "I_uA_0.3V": I * 1e6})
