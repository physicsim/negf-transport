# 2/12 — P3 공개, 회고, 그리고 5 월 논문 시작

## 1. 공개 체크리스트
- [ ] `python -m pytest -q` 55 개 통과, GitHub Actions 초록
- [ ] `results/figures/` 11 개와 `results/master_table.md` 커밋
- [ ] README 의 "진행" 줄을 "완료 (2027-01-12 ~ 02-12, 실제 2026-12-24 ~ )" 로
- [ ] 저장소 About: "NEGF quantum transport simulator from scratch: validated against analytic results; nanoscale MOSFET/TFET physics; ML-accelerated self-consistency" + 태그 `negf`, `quantum-transport`, `semiconductor`, `mosfet`, `tunnel-fet`, `computational-physics`
- [ ] Public 으로
- [ ] P1, P2, P3 README 끝에 서로 링크

## 2. 포트폴리오 카드
**한국어 (3 줄)**
> 비평형 그린 함수 양자 수송 시뮬레이터를 처음부터 만들고 층마다 해석해와 맞춤 (장벽 2 차 수렴, 전류 보존 10⁻¹⁰, Landau-Zener 대비 0.96). 2D 2중 게이트 MOSFET 으로 10 nm 이하에서 소스-드레인 터널링이 꺼짐 전류를 지배함을 정량화 (5 nm: 73 %), P1 DFT·강결합 모델로 실리콘 골짜기와 터널 FET 계산. 대리모델 초기값으로 자기일관 반복 절반, 첫 반복 잔차로 대리모델 오차를 정답 없이 감지 (AUROC 1.00).

**English (CV)**
> Built a validated NEGF quantum-transport simulator from scratch (2D Poisson–NEGF, recursive Green's functions, Büttiker scattering, two-band BTBT) and used it to quantify source–drain tunneling in sub-10 nm double-gate MOSFETs and the swing/current trade-off of tunnel FETs; showed that a data-driven initial guess halves self-consistent iterations and that the first-iteration residual detects surrogate failures without ground truth (AUROC 1.00).

## 3. P3 회고 (직접 쓰기)
| | |
|---|---|
| 가장 오래 걸린 곳 | |
| 검증이 잡은 오류 5 개 중 가장 무서웠던 것 | |
| P1 → P3 연결에서 아쉬운 점 | |
| 다시 한다면 처음부터 할 것 | |

## 4. 5 월 논문: 시작 계획
### 4.1 문헌 조사 (2/13–2/26, 2 주)
이미 확인한 관련 연구:
| 연구 | 한 일 | 우리와 겹치는 점 |
|---|---|---|
| Hong 외, SISPAD 2019 | 신경망 → 고전 포아송 뉴턴 초기 전위 (pn 다이오드) | 초기값 가속 (고전) |
| Solid-State Electronics 2023 (SISPAD 2022 확장) | 간이 전하 모형으로 초기값 | 초기값 가속 (고전) |
| Kim 외 (삼성), SISPAD 2024 | FNO 로 drift-diffusion 대체 | 신경 연산자 + 소자 |
| Aleksandrov 외 (Glasgow), SISPAD 2023 + 저널 | ML 로 나노시트 포아송-NEGF 자기일관 수렴 가속 | **초기값 가속 (양자 수송) — 가장 가까움** |
| Zou 외, DeePTB-NEGF (arXiv 2411.08800) | 딥러닝 강결합 해밀토니안 + NEGF | 다른 축 (해밀토니안 학습) |
| Luisier 외 (arXiv 2602.03438) | 원자 단위 NEGF 가속 총설 (알고리즘, 병렬, ML) | 배경 |

할 일: 위 논문들을 읽고 각각 **(a) 오차 추정·실패 감지를 했는가, (b) 기본 초기값이 실패하는 영역을 다뤘는가, (c) 분포 밖 시험을 했는가** 를 표로. 셋 다 "아니오" 면 그게 우리 기여.

### 4.2 연구 질문 (초안)
"신경 연산자 대리모델로 시작한 포아송-NEGF 자기일관 계산에서, 첫 반복 잔차는 대리모델 오차의 신뢰할 수 있는 추정인가? 그리고 이를 이용해 '대리모델을 믿을지, 정식으로 풀지' 를 자동으로 정하면 정확도를 잃지 않고 얼마나 빨라지는가?"
- 이론: 축소 사상 부등식 (1 − ρ)|e| ≤ r1 ≤ (1 + ρ)|e| — ρ 를 측정해서 보증 구간으로
- 실험: 2D MOSFET + (가능하면) 나노와이어, 형상·도핑 변화 → P2 의 FNO 를 대리모델로 (PCA-RBF 는 비교 기준)
- 비교: 기본 초기값, 바이어스 연속법, 가장 가까운 해, PCA-RBF, FNO, FNO 앙상블 (P2 에서 앙상블이 과신했던 것 재확인)

### 4.3 일정
| 기간 | 할 일 |
|---|---|
| 2/13–2/26 | 문헌 조사, 기여 확정 (안 되면 주제 수정) |
| 2/27–3/31 | 데이터 (형상 변화 포함), FNO 대리모델, 주 실험 |
| 4/1–4/30 | 보강 실험, 초고 |
| 5/1–5/31 | 스스로 검토, 투고 (저널), 코드 공개 |
