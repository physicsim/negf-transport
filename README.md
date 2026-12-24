# negf-transport: 비평형 그린 함수(NEGF) 양자 수송 시뮬레이터

> 1D 유효질량 NEGF 부터 시작해 포아송과 자기일관으로 결합한 나노 트랜지스터(2중 게이트, GAA, 터널 FET)까지. 모든 단계를 해석해나 보존 법칙으로 검증해요.
> **English:** A from-scratch NEGF quantum-transport code (NumPy/SciPy), validated step by step against analytic results, building up to self-consistent Poisson–NEGF simulations of ultra-scaled MOSFETs and tunnel FETs.

**진행:** 1 주차 (1D 기초) 완료 · 계획 2027-01-12 ~ 02-12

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

## 실행
Codespace (CPU) 에서:
```bash
pip install -r requirements.txt      # Codespace 는 자동
python -m pytest -q                   # 23 개, 2 초
cd scripts && for d in day01_onelevel day02_chain day03_barrier day04_rtd day05_density; do python $d.py; done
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
scripts/            날짜별 실행 스크립트
tests/              해석해·보존 법칙 테스트
notes/              날짜별 유도 노트
```

## 참고
- S. Datta, *Quantum Transport: Atom to Transistor*, Cambridge (2005).
- R. Tsu, L. Esaki, *Tunneling in a finite superlattice*, Appl. Phys. Lett. 22, 562 (1973).
- R. Lake, G. Klimeck, R. C. Bowen, D. Jovanovic, *Single and multiband modeling of quantum electron transport through layered semiconductor devices*, J. Appl. Phys. 81, 7845 (1997).
