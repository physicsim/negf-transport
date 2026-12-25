"""1/20: Anderson 혼합, 반고전 극한 확인, 게이트 달린 와이어의 I-V 와 장벽 꼭대기 모형."""
import time
import numpy as np
from _common import outdir, plt, save_json, table

from negf.constants import G0, fermi
from negf.fermi import fd_m12, transverse_factor
from negf.mixing import AndersonMixer, SimpleMixer
from negf.scf1d import Wire1D

d = outdir("day08")

# ① 혼합 비교 (게이트 없는 와이어, 비선형 포아송)
w = Wire1D()
rows, hist = [], {}
for VD in (0.1, 0.3, 0.5):
    for name, mk in [("단순 (α=1)", lambda: SimpleMixer(1.0)), ("단순 (α=0.5)", lambda: SimpleMixer(0.5)),
                     ("Anderson (β=1, m=5)", lambda: AndersonMixer(1.0, 5)),
                     ("Anderson + 재시작", lambda: AndersonMixer(1.0, 5, restart=1.5))]:
        r = w.solve(VD=VD, mixer=mk(), max_iter=200)
        hist[(VD, name)] = r["history"]
        rows.append((VD, name, r["iterations"] if r["converged"] else f"실패 ({r['iterations']})"))
print("① 바깥 반복 수 (|Δφ| < 1e-5 V)")
table(rows, ["V_D", "혼합", "반복"])

# ② 반고전 극한: 평형, 두꺼운 n+ 영역 안쪽의 NEGF 밀도 vs 1D 페르미-디랙 (F_{-1/2})
r0 = w.solve(VD=0.0)
i = 10                                      # 소스 안쪽 2 nm
eta = (0.0 - (-r0["phi"][i])) / w.kT
n_fd = 2 * transverse_factor(w.m, w.kT) * fd_m12(np.array([eta]))[0] / w.area
print(f"\n② 소스 안쪽: NEGF n = {r0['n'][i]:.5f}, 반고전 2·N1D·F_(-1/2)(η)/A = {n_fd:.5f} nm⁻³ (η = {eta:.1f}, 차이 {(r0['n'][i]/n_fd-1)*100:+.2f} %)")

# ③ 게이트 달린 와이어 (자연 길이 λ = 2.12 nm: 3 nm 막, 1 nm 산화막 2중 게이트에 해당)
g = Wire1D(L_ch=15.0, lam=2.12, phi_ms=0.4)
VGs = np.round(np.arange(0.0, 0.61, 0.05), 3)
IV, tob, its = {}, {}, {}
t0 = time.time()
for VD in (0.05, 0.3):
    phi, I, It, n_it = None, [], [], []
    for VG in VGs:
        r = g.solve(VD=VD, VG=VG, mixer=AndersonMixer(1.0, 5, restart=1.5), phi0=phi)
        phi = r["phi"]
        n_it.append(r["iterations"])
        I.append(g.current(phi, VD))
        Et = (-phi).max()                          # 장벽 꼭대기
        E = np.linspace(Et, Et + 0.8, 4000)        # 꼭대기 위로는 T = 1, 아래로는 0
        It.append(G0 * np.trapezoid(fermi(E, 0, g.kT) - fermi(E, -VD, g.kT), E))
    IV[VD], tob[VD], its[VD] = np.array(I), np.array(It), n_it
print(f"\n③ 게이트 와이어 I-V ({time.time()-t0:.0f} s). 반복 수: {its}")
I = IV[0.3]
ss = 0.05 / np.log10(I[1:5] / I[:4])
print(f"문턱 아래 기울기 (V_D = 0.3, V_G 0–0.2): {np.round(ss*1e3, 1)} mV/dec  (이상적 한계 {np.log(10)*g.kT*1e3:.1f})")
mix_rows = rows
rows = [(VG, f"{a*1e6:.3e}", f"{b*1e6:.3e}", f"{(a-b)/a*100:.0f} %") for VG, a, b in zip(VGs[::2], IV[0.3][::2], tob[0.3][::2])]
table(rows, ["V_G", "NEGF (μA)", "장벽 꼭대기 (μA)", "터널링 몫"])

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for (VD, name), h in hist.items():
    if VD == 0.3:
        ax[0].semilogy(h, label=name)
ax[0].set_xlabel("반복"); ax[0].set_ylabel("max |Δφ| (V)"); ax[0].legend(); ax[0].set_title("혼합 비교 (V_D = 0.3 V)")
for VD in IV:
    l, = ax[1].semilogy(VGs, IV[VD] * 1e6, "o-", ms=3, label=f"NEGF V_D = {VD}")
    ax[1].semilogy(VGs, tob[VD] * 1e6, "--", color=l.get_color(), label=f"장벽 꼭대기 V_D = {VD}")
ax[1].set_xlabel("V_G (V)"); ax[1].set_ylabel("I (μA)"); ax[1].legend(fontsize=8); ax[1].set_title("게이트 와이어 (L_ch = 15 nm)")
plt.tight_layout(); plt.savefig(d / "anderson_wire.png"); plt.close()
save_json(d, {"mixing": [list(map(str, r)) for r in mix_rows], "SS_mV": (ss * 1e3).tolist(),
              "VG": VGs.tolist(), "I_uA": {str(k): (v * 1e6).tolist() for k, v in IV.items()},
              "tob_uA": {str(k): (v * 1e6).tolist() for k, v in tob.items()}})
