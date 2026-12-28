# negf-transport: 비평형 그린 함수(NEGF) 양자 수송 시뮬레이터

> 1D 유효질량 NEGF 부터 시작해 포아송과 자기일관으로 결합한 나노 트랜지스터(2중 게이트, GAA, 터널 FET)까지. 모든 단계를 해석해나 보존 법칙으로 검증해요.
> **English:** A from-scratch NEGF quantum-transport code (NumPy/SciPy), validated step by step against analytic results, building up to self-consistent Poisson–NEGF simulations of ultra-scaled MOSFETs and tunnel FETs.

**진행:** 4 주차까지 완료 (보고서 초안 `docs/report.md`, 결과 요약 `results/master_table.md`) · 계획 2027-01-12 ~ 02-12

## 1 주차 결과
| 확인 | 결과 | 노트 |
|---|---|---|
| 한 준위 모형: 결합을 세게 해도 전류 상한 (q²/h)·V | γ = 10 eV 에서 상한의 99.9 % (넓어짐 없는 식은 30 배 초과) | day01 |
| 반무한 접촉 자기에너지 Σ = −t e^{ika}, Γ = ħv/a | 10⁻¹² 일치 | day02 |
| 완전한 사슬의 투과율 | 밴드 안 T = 1 (10⁻¹²) | day02 |
| 사각 장벽 vs 해석해 | 2 차 수렴, a = 0.1 nm 에서 0.1 % 미만 (점 샘플링은 1 차, 100 배 나쁨) | day03 |
| 확률 보존 T + R = 1 | 10⁻¹⁴ | day03 |
| RTD 공명 폭: 복소 고유값 vs T(E) 반치폭 | 4.77 vs 4.71 meV (Breit-Wigner) | day04 |
| 공명 폭의 장벽 두께 의존성 | ln Γ 기울기 −1.229 /nm vs −2κ = −1.220 /nm | day04 |
| RTD I-V (Tsu-Esaki, 300 K) | 피크 0.13 V, PVR 6.6 | day04 |
| 전자 밀도 (sqrt 에너지 격자) | 25 점으로 10⁻¹² (균일 격자는 400 점에도 17 % 오차) | day05 |
| 전류 보존 (결합마다) | 10⁻¹⁰ | day05 |

## 2 주차 결과
| 확인 | 결과 | 노트 |
|---|---|---|
| 실리콘 3 nm 막: 가벼운 가둠 골짜기가 6.7 kT 위로 | 바닥 골짜기 2 개만 채워짐 | day06 |
| QPC 전도도 계단 (모드 공간, 4 K) | 1.012, 2.012, 2.995 × 2q²/h | day06 |
| 자기일관 포아송-NEGF: 선형 포아송 vs 비선형 (페르미 예측자) | 발산 vs 평형 5 번, 바이어스 16 번 | day07 |
| 볼츠만 예측자 (축퇴 영역에서 dn/dφ 과대평가) | 27 배 느림 | day07 |
| 반고전 극한 (n+ 안쪽 밀도 vs F_{−1/2}) | 0.6 % | day08 |
| RGF vs 직접 역행렬 / 시간 | 10⁻¹⁵ / 가로 40 점에서 91 배 빠름 | day09 |
| 모드 공간 vs 실공간 (QPC) | 매끈하면 평균 0.02, 급격하면 0.55 차이 | day09 |
| 2D 2중 게이트 MOSFET 자기일관 | 6–9 번 반복, 1–2 초 | day10 |
| L_g 10 nm: SS / DIBL / I_on/I_off | 74 mV/dec / 93 mV/V / 1.3 × 10⁵ | day11 |
| 꺼짐 전류 중 소스-드레인 터널링 | 45 % (장벽 꼭대기 모형과 비교) | day11 |

## 3 주차 결과
| 확인 | 결과 | 노트 |
|---|---|---|
| 게이트 길이 20 → 5 nm (2D NEGF) | SS 61 → 204 mV/dec, I_on/I_off 10⁷ → 60, 꺼짐 터널링 4 → 73 % | day12 |
| 터널링 NEGF vs WKB (5 nm, 장벽 아래 50–200 meV) | 0.8–1.2 배 | day12 |
| 실리콘 6 골짜기 (P1 질량 읽기) | 3 nm: 2 골짜기 근사 1 % 안, 7 nm: 다른 골짜기 전자 44 % | day13 |
| 자연 길이 1D 모형 vs 2D | SS 10 % 안 → GAA 는 30 % 짧은 게이트로 DG 와 같은 SS | day14 |
| P1 sp3s* 복소 밴드 → 2 밴드 질량 | GaAs m* = 0.100, κ 7 % 안 | day15 |
| 균일 전기장 대역간 터널링 vs Kane (Landau-Zener) | 기울기 0.4 %, 앞 계수 0.955 (Wilson 항 없으면 1.92: 격자 두 배 문제) | day15 |
| 터널 FET 최소 SS (GaAs / InGaAs / InAs) | 29 / 42 / 73 mV/dec, 켜짐 전류와 양극성의 맞교환 | day16 |

## 4 주차 결과
| 확인 | 결과 | 노트 |
|---|---|---|
| 대리모델 (PCA + RBF) 초기 전위: 바깥 반복 | 5.6 → 2.6 (분포 안), 기본 초기값 실패 9/10 → 0/10 (V_G 높음) | day18 |
| 첫 반복 잔차로 대리모델 오차 추정 (정답 없이) | 순위 상관 0.991, 실패 감지 AUROC 1.00 | day18 |
| Büttiker 탐침: 1/T = 1 + L/λ, λ = 2ħv/γ | 0.1 % 안, 전류 보존 0 | day19 |
| 게이트 와이어 탄도율 (채널 10 / 20 / 40 nm) | 0.72 / 0.51 / 0.33 | day19 |
| 에너지 벡터화 · 2 코어 병렬 | 2.5 배 · 1.9 배 | day20 |

## 실행
Codespace (CPU) 에서:
```bash
pip install -r requirements.txt      # Codespace 는 자동
python -m pytest -q                   # 55 개, 약 15 초
cd scripts && for d in day0*.py day1*.py; do python $d; done     # 2 주차 전체 약 6 분 (CPU 2 코어)
```
그림과 요약은 `results/dayNN/`.

## 구조
```
negf/constants.py   상수, 페르미 함수, t = ħ²/2m*a²
negf/onelevel.py    Datta 1장 한 준위 모형 (넓어짐, 충전 효과 자기일관)
negf/chain.py       1D 유효질량 소자: 자기에너지, G 의 첫·끝 열 (O(N)), T, R, 결합 전류, 준속박 상태
negf/analytic.py    연속 해석해: 사각 장벽, 전달 행렬 (조각별 일정 퍼텐셜)
negf/transport.py   적응 에너지 격자, Landauer, Tsu-Esaki, 전자 밀도 (sqrt 격자)
negf/devices.py     장벽, RTD 만들기
negf/fermi.py       페르미-디랙 적분 F_{-1/2}, 폭 방향 운동량 적분
negf/mixing.py      단순 혼합, Anderson 혼합 (재시작)
negf/scf1d.py       1D 자기일관 포아송-NEGF (비선형 포아송 예측자, 자연 길이 게이트)
negf/modes.py       부대역, 양자 점 접촉, 모드 공간 투과율
negf/rgf.py         재귀 그린 함수, 리드 자기에너지 (모드 분해, Sancho-Rubio), 2D 실공간 띠
negf/mosfet.py      2D 2중 게이트 MOSFET: 2D 포아송 (유한 부피) + 모드 공간 NEGF, 실리콘 6 골짜기
negf/sp3s.py        P1 의 sp3s* 강결합 (Vogl) → 복소 밴드구조
negf/twoband.py     2 밴드 격자 모형 (대역간 터널링), Kane 식
negf/tfet.py        터널 FET (2 밴드 NEGF, 자연 길이 정전기)
negf/buttiker.py    Büttiker 탐침 산란 (다단자 Landauer-Büttiker)
negf/surrogate.py   자기일관 해의 PCA + RBF 대리모델
params/             (선택) P1 의 si_effmass_model.json 을 두면 DFT 질량 사용
docs/report.md      기술 보고서 (초안)
notebooks/          Colab·Kaggle CPU 재현 노트북
scripts/            날짜별 실행 스크립트
tests/              해석해·보존 법칙 테스트
notes/              날짜별 유도 노트
```

## 참고
- S. Datta, *Quantum Transport: Atom to Transistor*, Cambridge (2005).
- R. Tsu, L. Esaki, *Tunneling in a finite superlattice*, Appl. Phys. Lett. 22, 562 (1973).
- Z. Ren et al., *nanoMOS 2.5: A two-dimensional simulator for quantum transport in double-gate MOSFETs*, IEEE TED 50, 1914 (2003).
- A. Trellakis et al., *Iteration scheme for the solution of the two-dimensional Schrödinger-Poisson equations in quantum structures*, J. Appl. Phys. 81, 7880 (1997).
- M. Lundstrom, J. Guo, *Nanoscale Transistors: Device Physics, Modeling and Simulation*, Springer (2006).
- E. O. Kane, *Zener tunneling in semiconductors*, J. Phys. Chem. Solids 12, 181 (1959).
- P. Vogl, H. P. Hjalmarson, J. D. Dow, J. Phys. Chem. Solids 44, 365 (1983).
- A. M. Ionescu, H. Riel, *Tunnel field-effect transistors as energy-efficient electronic switches*, Nature 479, 329 (2011).
- M. Lundstrom, *Elementary scattering theory of the Si MOSFET*, IEEE EDL 18, 361 (1997).
- P. Aleksandrov et al., *Fully convolutional generative machine learning method for accelerating NEGF simulations*, SISPAD 2023 (arXiv:2309.09374).
- R. Lake, G. Klimeck, R. C. Bowen, D. Jovanovic, *Single and multiband modeling of quantum electron transport through layered semiconductor devices*, J. Appl. Phys. 81, 7845 (1997).
