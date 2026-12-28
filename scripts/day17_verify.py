"""1/30: 검증 총점검. 이번 주 숫자들이 격자·에너지 점·부대역 수에 얼마나 민감한가."""
import time
import numpy as np
from _common import outdir, save_json, table

from negf.mosfet import DGMOSFET
from negf.tfet import TFET1D
from negf.twoband import TwoBand1D

d = outdir("day17")
out = {}

rows = []
base = None
for label, kw in [("기준 (dx 0.25, dy 0.25, E 300, 부대역 3)", {}), ("에너지 점 600", dict(n_energy=600)),
                  ("부대역 4", dict(n_sub=4)), ("dx 0.2", dict(dx=0.2)), ("dy 0.125", dict(dy=0.125))]:
    t0 = time.time()
    dev = DGMOSFET(L_g=7.0, **kw)
    vals = [dev.current(dev.solve(vg, 0.5)["phi"], 0.5) for vg in (0.0, 0.5)]
    base = base or vals
    rows.append((label, f"{vals[0]:.4g}", f"{(vals[0]/base[0]-1)*100:+.1f} %", f"{vals[1]:.0f}",
                 f"{(vals[1]/base[1]-1)*100:+.1f} %", f"{time.time()-t0:.0f}"))
print("① MOSFET (L_g = 7 nm, V_D = 0.5)")
table(rows, ["설정", "I_off", "변화", "I_on", "변화", "시간 (s)"])
out["mosfet"] = [list(map(str, r)) for r in rows]

rows = []
ref = None
for label, kw, nE in [("기준 (a 0.2, E 500)", {}, 500), ("E 1000", {}, 1000), ("a 0.1", dict(a=0.1), 500)]:
    t = TFET1D(0.74, 0.041, **kw)
    vals = [t.current(vg, 0.3, nE=nE)[0] for vg in (0.25, 0.5)]
    ref = ref or vals
    rows.append((label, f"{vals[0]:.4g}", f"{(vals[0]/ref[0]-1)*100:+.1f} %", f"{vals[1]:.4g}", f"{(vals[1]/ref[1]-1)*100:+.1f} %"))
print("\n② TFET (InGaAs, V_D = 0.3)")
table(rows, ["설정", "I (V_G 0.25)", "변화", "I (V_G 0.5)", "변화"])
out["tfet"] = [list(map(str, r)) for r in rows]

t = TFET1D(0.74, 0.041, L_g=10.0, L_sd=4.0)
dev = TwoBand1D(t.profile(0.5, 0.3), 0.74, 0.041, 0.2)
worst = 0.0
for e in (-0.2, -0.1, 0.0):
    j = dev.bond_current(e, 1.0, 0.0)
    worst = max(worst, (j.max() - j.min()) / abs(j).max())
print(f"\n③ 두 밴드 TFET 전류 보존 (결합마다): 최대 상대 편차 {worst:.1e}")
out["twoband_conservation"] = worst
save_json(d, out)
