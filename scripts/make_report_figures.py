"""2/4: 대표 그림을 results/figures 로 모으고, 결과 요약표 results/master_table.md 를 만들어요.
날짜별 스크립트를 먼저 돌려야 해요 (없는 결과는 건너뜀)."""
import json
import shutil
from _common import ROOT

R = ROOT / "results"
F = R / "figures"
F.mkdir(exist_ok=True)
figs = [("day04/rtd.png", "fig01_rtd"), ("day07/scf1d.png", "fig02_scf1d"), ("day09/rgf.png", "fig03_rgf_modespace"),
        ("day10/mosfet_bands.png", "fig04_mosfet_bands"), ("day11/iv.png", "fig05_mosfet_iv"),
        ("day12/scaling.png", "fig06_scaling"), ("day14/gaa_vs_dg.png", "fig07_gaa"), ("day15/btbt.png", "fig08_btbt"),
        ("day16/tfet.png", "fig09_tfet"), ("day18/surrogate.png", "fig10_surrogate"), ("day19/scattering.png", "fig11_scattering")]
for src, dst in figs:
    p = R / src
    if p.exists():
        shutil.copy(p, F / f"{dst}.png")
        print("그림", dst)
    else:
        print("없음 (건너뜀)", src)


def j(day):
    p = R / day / "summary.json"
    return json.loads(p.read_text()) if p.exists() else None


rows = []
def add(area, what, val, note):
    rows.append(f"| {area} | {what} | {val} | {note} |")

s = j("day03")
if s: add("검증", "사각 장벽 vs 해석해 (a = 0.0625 nm)", f"{s['err_cell'][-1]:.1e}", "2 차 수렴, 점 샘플링은 1 차")
s = j("day04")
if s: add("검증", "RTD 공명 폭: 복소 고유값 / 반치폭", f"{s['Gamma_meV']:.3f} / {s['fwhm_meV']:.3f} meV", f"PVR {s['PVR']:.1f}")
s = j("day05")
if s: add("검증", "전류 보존 (결합마다)", f"{max(s['current_conservation'].values()):.0e}", "")
s = j("day09")
if s: add("검증", "RGF vs 직접 역행렬", f"{s['err_dense']:.0e}", f"QPC 모드 공간 오차: 매끈 {s['qpc_maxdiff']['15.0']:.2f}, 급격 {s['qpc_maxdiff']['1.5']:.2f}")
s = j("day11")
if s: add("MOSFET", "L_g 10 nm: SS / DIBL", f"{s['SS_mV']['0.5'][0]:.0f} mV/dec / {s['DIBL_mV_per_V']:.0f} mV/V", "탄도")
s = j("day12")
if s:
    for L in ("20.0", "10.0", "5.0"):
        add("축소", f"L_g {float(L):g} nm: SS, I_on/I_off, 꺼짐 터널링", f"{s[L]['SS']:.0f}, {s[L]['Ion']/s[L]['Ioff']:.1e}, {s[L]['tunnel_share']*100:.0f} %", "")
s = j("day14")
if s: add("구조", "자연 길이 DG / GAA", f"{s['lambda_dg']:.2f} / {s['lambda_gaa']:.2f} nm", "GAA 는 30 % 짧은 게이트로 같은 SS")
s = j("day15")
if s: add("BTBT", "Kane 대비 앞 계수 (Wilson 없음 / 있음)", f"{s['prefactor_w0']:.2f} / {s['prefactor_w5']:.2f}", f"P1 강결합 GaAs 2 밴드 m* = {s['m_fit']:.3f}")
s = j("day18")
if s: add("대리모델", "첫 반복 잔차로 오차 추정: 순위 상관 / AUROC", f"{s['spearman']:.3f} / {s['auroc']:.3f}", f"r1/오차 중앙값 {s['ratio_median']:.2f}")
s = j("day20")
if s: add("성능", "에너지 벡터화", f"{s['vectorize_speedup']:.1f} 배", "")
txt = "| 영역 | 항목 | 값 | 비고 |\n|---|---|---|---|\n" + "\n".join(rows) + "\n"
(R / "master_table.md").write_text(txt)
print("\n" + txt)
