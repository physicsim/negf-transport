# 기술 보고서 (초안): 처음부터 만든 NEGF 양자 수송 시뮬레이터 — 검증, 나노 트랜지스터 물리, 그리고 대리모델 가속

작성: 2027-02 · 저장소: negf-transport · 숫자의 출처: `results/master_table.md`, `results/dayNN/summary.json` (그림은 `scripts/make_report_figures.py`)

> **Abstract.** We build a non-equilibrium Green's function (NEGF) quantum-transport simulator from scratch (NumPy/SciPy) and validate every layer against analytic or independent results: textbook barrier transmission (2nd-order convergence), Breit–Wigner widths from complex eigenvalues, current conservation to 10⁻¹⁰, recursive Green's functions against dense inversion (10⁻¹⁶), the semiclassical limit (0.6 %), Büttiker-probe mean free paths (λ = 2ħv/γ to 0.1 %), and band-to-band tunneling against the exact Landau–Zener/Kane result (prefactor 0.96 after removing a lattice fermion-doubling artifact that otherwise doubles the current). With a 2D double-gate MOSFET (2D Poisson + mode-space NEGF, six Si valleys with masses from our own DFT project) we quantify how source–drain tunneling dominates the off-current below 10 nm gate length (45 % at 10 nm, 73 % at 5 nm), validate a 1D natural-length model against the 2D solver (SS within 10 %), and show that tunnel FETs trade sub-60 mV/dec swing (29–42 mV/dec) for on-current or ambipolar leakage. Finally, a lightweight surrogate initial guess halves the self-consistent iterations, rescues convergence where the default start fails (9/10 cases at high gate bias), and its error is detected without ground truth from the first-iteration residual (Spearman 0.99, AUROC 1.00).

## 1. 목표
1. 양자 수송 시뮬레이터를 **블랙박스 없이** 만들고, 층마다 독립적인 정답과 맞춘다.
2. 그 도구로 10 nm 이하 트랜지스터의 핵심 물리 (터널링, 골짜기, 게이트 구조, 대역간 터널링) 를 정량화한다.
3. P1 (DFT, 강결합) 과 P2 (신경 연산자) 를 실제로 잇는다: P1 의 질량·강결합 모델을 입력으로, P2 의 아이디어 (대리모델 초기값, 정답 없는 오차 추정) 를 양자 수송에.

## 2. 방법
| 층 | 내용 | 코드 |
|---|---|---|
| 해밀토니안 | 유효질량 격자 (t = ħ²/2m*a²), 퍼텐셜은 칸 평균 | `chain.py` |
| 접촉 | 반무한 사슬 자기에너지 Σ = −t e^{ika}; 2D 는 모드 분해 (정확) 또는 Sancho-Rubio | `chain.py`, `rgf.py` |
| 그린 함수 | 1D: 첫·끝 열만 (O(N), 에너지 벡터화); 2D: 재귀 그린 함수 O(N M³) | `chain.py`, `rgf.py` |
| 전하·전류 | Gⁿ = GΣⁱⁿG†; 밴드 바닥 √E 격자; 폭 방향 해석적 적분 (F_{−1/2}) | `transport.py`, `fermi.py` |
| 자기일관 | 비선형 포아송 (페르미-디랙 / 2D 상태밀도 예측자) + Anderson 혼합 (재시작) | `scf1d.py`, `mosfet.py`, `mixing.py` |
| 2D MOSFET | 2D 유한 부피 포아송 + 모드 공간 (부대역마다 1D NEGF), 실리콘 6 골짜기 | `mosfet.py` |
| 대역간 터널링 | P1 sp3s* 복소 밴드 → 2 밴드 격자 모형 (Wilson 항) | `sp3s.py`, `twoband.py`, `tfet.py` |
| 산란 | 탄성 Büttiker 탐침 (에너지별 전류 0 조건) | `buttiker.py` |
| 대리모델 | 자기일관 해의 PCA + RBF 보간 | `surrogate.py` |

## 3. 검증 (모든 결과의 바탕)
| 대상 | 기준 | 결과 |
|---|---|---|
| 사각 장벽 투과율 | 교과서 해석해 | 2 차 수렴 (격자 절반에 오차 4.00 배↓); 점 샘플링은 1 차·100 배 나쁨 |
| 확률 보존 | T + R = 1 | 10⁻¹⁴ |
| 공명 폭 | 복소 고유값 vs T(E) 반치폭 | 4.773 vs 4.713 meV (Breit-Wigner 근사 차이) |
| 공명 폭의 장벽 의존 | e^{−2κL} | 기울기 −1.229 vs −1.220 /nm |
| 전자 밀도 | 격자 사슬 정확해 | √E 격자 25 점에 10⁻¹² (균일 격자 400 점: 17 %) |
| 전류 보존 | 결합마다 같아야 | 10⁻¹⁰ (2 밴드 10⁻¹⁴, 탐침 0) |
| RGF | 직접 역행렬 | 10⁻¹⁶ |
| 반고전 극한 | 1D F_{−1/2} | 0.6 % |
| 2D 포아송 | 층 유전체 (D 일정) | 잔차 10⁻¹² |
| 터널링 | WKB (장벽 아래 50–200 meV) | 0.8–1.2 배 |
| 산란 | λ = 2ħv/γ | 0.1 % |
| 대역간 터널링 | Kane = Landau-Zener (앞 계수 1) | 기울기 0.4 %, 앞 계수 0.96 |
| P1 연결 | P1 sp3s* 해밀토니안 | 차이 0.0 |

**검증이 잡은 오류 (중요한 순서):**
1. 퍼텐셜 점 샘플링 → 투과율 최대 100 % 오차 (칸 평균으로).
2. 밴드 바닥 적분 → 균일 에너지 격자의 전하 17 % 오차 (√E 격자로).
3. 바이어스에서 끝 전위 고정 → 소스에 비물리적 2 eV 우물 (노이만 경계로).
4. 골짜기 추가 후 자기일관 발산 → 예측자 상태밀도 과소 (모든 골짜기·부대역 합으로).
5. 2 밴드 BTBT 가 정확히 2 배 → 격자 페르미온 두 배 (Wilson 항으로).

## 4. 결과
### 4.1 자기일관 반복
선형 포아송 + 단순 혼합은 발산 (α = 0.1) 하거나 150 번에도 수렴하지 않아요 (α = 0.01). 비선형 포아송 예측자가 핵심: 볼츠만 예측자 134 번, 페르미-디랙 예측자 **5 번** (축퇴 영역의 dn/dφ 를 30 배 과대평가하느냐의 차이). Anderson 혼합은 추가로 1.4–1.6 배. 2D MOSFET 도 5–9 번.

### 4.2 2D 2중 게이트 MOSFET (L_g 10 nm, 실리콘 3 nm, 산화막 1 nm, 탄도)
SS 74 mV/dec, DIBL 93 mV/V, I_on/I_off 1.3 × 10⁵, 꺼짐 전류의 45 % 가 소스-드레인 터널링 (장벽 꼭대기 모형과 비교).

### 4.3 게이트 길이 축소
| L_g | SS | I_on/I_off | 꺼짐 터널링 |
|---|---|---|---|
| 20 nm | 61 | 9.9 × 10⁶ | 4 % |
| 10 nm | 75 | 1.3 × 10⁵ | 45 % |
| 7 nm | 105 | 2.1 × 10³ | 71 % |
| 5 nm | 204 | 60 | 73 % |
L_g/λ ≈ 5 (λ = 2.12 nm) 아래로 급격히 나빠지고, 5 nm 에서는 스위치로 쓸 수 없어요.

### 4.4 골짜기와 구조
- 실리콘 6 골짜기: 3 nm 막에서는 바닥 2 골짜기 근사가 1 % 안, 7 nm 에서는 전자의 44 % 가 다른 골짜기로 가서 전류가 10 % 줄어요 (수송 질량이 무거운 골짜기).
- 자연 길이 1D 모형은 2D NEGF 의 SS 를 10 % 안에서 재현. 이 모형으로 GAA (λ 1.51 nm) 는 2중 게이트 (2.12 nm) 보다 약 30 % 짧은 게이트로 같은 SS.

### 4.5 대역간 터널링과 터널 FET
- P1 sp3s* 의 GaAs 복소 밴드 κ(E) 는 2 밴드 Kane 형태와 7 % 안에서 맞고, 맞춘 질량 m* = 0.100.
- 터널 FET 최소 SS: GaAs 29, In0.53Ga0.47As 42, InAs 73 mV/dec. 갭이 크면 가파르지만 전류가 작고 (GaAs 0.07 μA), 작으면 양극성 누설로 꺼지지 않음 (InAs). 자연 길이 1.5 → 3 nm 에 InGaAs 최소 SS 30 → 65.

### 4.6 산란
채널에만 탄성 산란 (E = kT 에서 λ = 10 nm) 을 넣으면 탄도율 B = 0.72 (10 nm), 0.51 (20 nm), 0.33 (40 nm) at V_D = 0.3 V. 실효 평균 자유 행로 ≈ 20 nm: 켜짐 상태의 전자는 kT 보다 빨라 더 멀리 가요.

### 4.7 대리모델 초기 전위와 정답 없는 오차 추정
2D MOSFET 자기일관 해 100 개로 PCA (12 모드) + RBF 대리모델.
| 시험 세트 | 대리모델 RMS | 반복: 기본 → 대리모델 | 기본 초기값 실패 |
|---|---|---|---|
| 분포 안 (30) | 0.21 mV | 5.6 → 2.6 (시간 2.4 배) | 0/30 |
| V_G 0.65–0.8 (분포 밖) | 10.4 mV | 14.0 → 5.8 | **9/10** |
| 도핑 0.16–0.2 (분포 밖) | 7.1 mV | 6.0 → 4.2 | 0/10 |
- 자기일관의 고정점은 하나라 최종 해는 같아요 (0.24 mV 안).
- **첫 바깥 반복의 잔차 r1 = max|G(φ0) − φ0| 가 대리모델 오차를 정답 없이 추정**: 순위 상관 0.991, r1/오차 0.79, 5 mV 초과 실패 감지 AUROC 1.00.
- 기본 초기값이 높은 V_G 에서 수렴하지 못하는 경우를 대리모델이 살려요: 좋은 초기값은 속도뿐 아니라 **강건성**의 문제.

## 5. 한계
- 유효질량 (실리콘), 2 밴드 (BTBT) 근사; 원자 단위 강결합 NEGF 는 아님 (P1 sp3s* 는 복소 밴드에만 사용).
- 모드 공간: 단면이 일정한 UTB 에서만 정당 (QPC 검증: 급격한 변화에서 0.74 오차).
- 산란은 탄성 Büttiker 탐침 (에너지 이완 없음), 전위는 탄도 해를 그대로 (산란과 자기일관 아님).
- TFET 정전기는 채널 전하 무시 (자기일관 아님) → 켜짐 전류 낙관적.
- 꺼짐 전류는 두께 방향 격자에 16 % 민감 (y 점 11 개); 비교는 같은 격자끼리.
- 대리모델은 매개변수 3 개 (V_G, V_D, N_sd) 의 보간; 형상 변화에는 신경 연산자 (P2) 가 필요.

## 6. 관련 연구와 이 작업의 위치
- 신경망으로 고전 포아송의 뉴턴 초기 전위를 만드는 연구 (SISPAD 2019), FNO 로 drift-diffusion 을 대신하는 연구 (SISPAD 2024) 가 있어요.
- 양자 수송에서도 머신러닝으로 포아송-NEGF 자기일관 수렴을 빠르게 한 연구가 있어요 (Glasgow NESS, ML-NEGF: SISPAD 2023 과 후속 저널). 그래서 **"대리모델 초기값" 자체는 새롭지 않아요.**
- 이 작업에서 상대적으로 덜 다뤄진 부분 (문헌 확인 필요): ① 첫 반복 잔차를 대리모델의 **정답 없는 오차 추정·실패 감지**로 쓰는 것 (P2 의 뉴턴 한 걸음 추정과 같은 원리), ② 기본 초기값이 실패하는 영역에서 **수렴을 살리는** 효과의 정량화, ③ 분포 밖 입력에서의 행동. 5 월 논문의 출발점이에요.

## 7. 재현
`notebooks/reproduce_cpu.ipynb` (Colab·Kaggle CPU) 또는 Codespace 에서 `python -m pytest -q` (55 개) → `scripts/day01…day20` → `scripts/make_report_figures.py`. 전체 약 15–20 분 (CPU 2 코어).
