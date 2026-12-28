"""2/3: 계산 성능. 어디서 시간이 드나, 벡터화와 병렬화로 얼마나 빨라지나."""
import cProfile
import io
import os
import pstats
import time

import numpy as np
from _common import outdir, save_json, table

from negf import transport
from negf.mosfet import DGMOSFET
from negf.surrogate import make_dataset, sample

d = outdir("day20")
print(f"CPU 코어 {os.cpu_count()} 개")


def sweep():
    dev = DGMOSFET()
    phi, n_it = None, 0
    for VG in np.arange(0.0, 0.61, 0.1):
        r = dev.solve(VG, 0.5, phi0=phi)
        phi = r["phi"]; n_it += r["iterations"]
        dev.current(phi, 0.5)
    return n_it


rows, res = [], {}
for label, batch in (("에너지마다 따로 (scipy)", False), ("에너지 벡터화", True)):
    transport.BATCH = batch
    t0 = time.time(); n_it = sweep(); dt = time.time() - t0
    res[label] = dt
    rows.append((label, f"{dt:.1f}", n_it, f"{dt/n_it*1e3:.0f}"))
transport.BATCH = True
print("① I_D–V_G 7 점 (V_D = 0.5) 계산 시간")
table(rows, ["방식", "시간 (s)", "바깥 반복 합", "반복당 (ms)"])
print(f"   → {res['에너지마다 따로 (scipy)']/res['에너지 벡터화']:.1f} 배")

pr = cProfile.Profile(); pr.enable(); sweep(); pr.disable()
st = pstats.Stats(pr); tot = st.total_tt
want = {"density_weighted": "NEGF 전하 (에너지 적분)", "spectral_batch": "  그중 그린 함수 재귀", "poisson": "2D 포아송 (뉴턴)",
        "subbands": "부대역 (고유값)", "current": "전류 (투과율)", "spsolve": "  그중 희소 행렬 풀기"}
rows = []
for (fn, line, name), stat in st.stats.items():
    if name in want and "negf" in fn or (name == "spsolve" and "linalg" in fn):
        rows.append((want[name], f"{stat[3]:.2f}", f"{stat[3]/tot*100:.0f} %"))
print("\n② 벡터화 후 시간 분포 (같은 I_D–V_G)")
table(sorted(rows, key=lambda r: -float(r[1])), ["부분", "누적 시간 (s)", "비율"])

rows = []
P = sample(16, np.random.default_rng(1))
for w in (1, 2) + ((4,) if (os.cpu_count() or 1) >= 4 else ()):
    t0 = time.time(); make_dataset(P, workers=w); dt = time.time() - t0
    rows.append((w, f"{dt:.1f}", f"{rows and float(rows[0][1])/dt or 1.0:.2f}"))
print("\n③ 독립 계산 16 개 (데이터 생성) 프로세스 병렬")
table(rows, ["프로세스", "시간 (s)", "배"])
save_json(d, {"vectorize_speedup": res["에너지마다 따로 (scipy)"] / res["에너지 벡터화"]})
