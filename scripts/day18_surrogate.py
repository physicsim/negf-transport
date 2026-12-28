"""2/1: 대리모델 초기 전위 + 첫 반복 잔차로 오차 추정 (5 월 논문 예비 실험)."""
import time
import numpy as np
from scipy.stats import spearmanr
from _common import outdir, plt, save_json, table

from negf.mosfet import DGMOSFET
from negf.surrogate import PCARBF, make_dataset, sample

d = outdir("day18")
rng = np.random.default_rng(0)
t0 = time.time()
Ptr = sample(100, rng)
phis, its, ts, conv = make_dataset(Ptr, workers=2)
print(f"학습 데이터 100 개: {time.time()-t0:.0f} s (2 프로세스 병렬, 자기일관 평균 {its.mean():.1f} 번, 모두 수렴 {conv.all()})")
sur = PCARBF(n_modes=12).fit(Ptr, phis)
print(f"주성분 12 개가 설명하는 분산 {sur.explained*100:.5f} %")

sets = {
    "분포 안 (30)": sample(30, rng),
    "V_G 높음 0.65–0.8": sample(10, rng, {"VG": (0.65, 0.8), "VD": (0.05, 0.6), "N_sd": (0.06, 0.14)}),
    "도핑 높음 0.16–0.2": sample(10, rng, {"VG": (0.0, 0.6), "VD": (0.05, 0.6), "N_sd": (0.16, 0.2)}),
}


def nearest(p):
    """비교: 가장 가까운 학습 해를 그대로 (I-V 를 훑을 때 직전 해에서 시작하는 것과 비슷)."""
    i = np.argmin((((Ptr - p) / np.ptp(Ptr, 0)) ** 2).sum(1))
    return phis[i]


rows, R = [], {}
for name, P in sets.items():
    # 기본 초기값에서 (150 번 제한). 시간 비교가 공정하도록 대리모델 쪽과 같이 한 프로세스로 (병렬이면 코어를 나눠 느려짐)
    _, it_def, t_def, conv_def = make_dataset(P, workers=1)
    pred = sur.predict(P)
    rec = []
    for p, ph0, i0, td, c0 in zip(P, pred, it_def, t_def, conv_def):
        dev = DGMOSFET(N_sd=p[2])
        # 정답: 가장 가까운 학습 해에서 시작해 더 엄격하게 (기본 초기값은 V_G 가 높으면 수렴 못 할 수 있어서)
        rn = dev.solve(p[0], p[1], phi0=nearest(p))
        phs = dev.solve(p[0], p[1], phi0=rn["phi"], tol=1e-6)["phi"]
        s0 = time.time(); r = dev.solve(p[0], p[1], phi0=ph0); ts_ = time.time() - s0
        rec.append(dict(it_def=i0, conv_def=c0, it_sur=r["iterations"], conv_sur=r["converged"], it_near=rn["iterations"],
                        t_def=td, t_sur=ts_, err=np.abs(ph0 - phs).max(), rms=np.sqrt(((ph0 - phs) ** 2).mean()),
                        r1=r["history"][0], same=np.abs(r["phi"] - phs).max()))
    R[name] = rec
    g = lambda k: np.array([x[k] for x in rec])
    ok = g("conv_def")
    gain = f"{g('t_def')[ok].sum()/g('t_sur')[ok].sum():.1f}" if ok.any() else "-"
    rows.append((name, f"{np.median(g('rms'))*1e3:.2f}", f"{g('it_def')[ok].mean():.1f}" if ok.any() else "-",
                 f"{(~ok).sum()}/{len(ok)}", f"{g('it_near').mean():.1f}", f"{g('it_sur').mean():.1f}",
                 f"{(~g('conv_sur')).sum()}", gain, f"{g('same').max()*1e3:.3f}"))
table(rows, ["시험 세트", "대리모델 RMS (mV)", "반복: 기본 (수렴한 것)", "기본 실패", "가장 가까운 해",
             "대리모델", "대리모델 실패", "시간 이득 (배)", "최종 해 차이 (mV)"])

allr = [x for v in R.values() for x in v]
r1 = np.array([x["r1"] for x in allr]); er = np.array([x["err"] for x in allr])
rho = spearmanr(r1, er).statistic
print(f"\n오차 추정: 첫 반복 잔차 r1 vs 실제 최대 오차, 순위 상관 {rho:.3f}, r1/오차 중앙값 {np.median(r1/er):.2f} (전체 {len(allr)} 개)")
thr = 5e-3
fail = er > thr
def auroc(y, s):
    """Mann-Whitney: 실패 하나와 성공 하나를 뽑았을 때 실패의 점수가 더 클 확률."""
    pos, neg = s[y], s[~y]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg)))


auc = auroc(fail, r1)
print(f"실패 (최대 오차 > {thr*1e3:.0f} mV) {fail.sum()} 개, r1 로 감지 AUROC {auc:.3f}")

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for k, (name, rec) in enumerate(R.items()):
    ax[0].loglog([x["err"] * 1e3 for x in rec], [x["r1"] * 1e3 for x in rec], "o", ms=4, label=name)
lim = [1e-2, 1e3]
ax[0].plot(lim, lim, "k:"); ax[0].set_xlabel("실제 최대 오차 (mV)"); ax[0].set_ylabel("첫 반복 잔차 r1 (mV)"); ax[0].legend(fontsize=8)
ax[0].set_title(f"정답 없이 오차 추정 (순위 상관 {rho:.2f})")
w = 0.25
for k, (name, rec) in enumerate(R.items()):
    ax[1].bar(np.arange(3) + k * w, [np.mean([x[key] for x in rec]) for key in ("it_def", "it_near", "it_sur")], w, label=name)
ax[1].set_xticks(np.arange(3) + w); ax[1].set_xticklabels(["기본 초기값", "가장 가까운 해", "대리모델"])
ax[1].set_ylabel("바깥 반복 수"); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig(d / "surrogate.png"); plt.close()
save_json(d, {"rows": [list(map(str, r)) for r in rows], "spearman": rho, "ratio_median": float(np.median(r1 / er)), "auroc": auc})
