# 2/6–2/11 — 보고서, README, 재현 (설 연휴 2/6–2/9 은 가볍게)

## 만든 것
| 파일 | 내용 |
|---|---|
| `docs/report.md` | 기술 보고서 초안: 영어 요약, 방법, 검증 표 (+ 검증이 잡은 오류 5 개), 결과 4.1–4.7, 한계, 관련 연구, 재현 |
| `notebooks/reproduce_cpu.ipynb` | Colab·Kaggle CPU 에서 클론 → 테스트 → 날짜별 스크립트 전부 → 그림·요약표 → zip |
| `scripts/make_report_figures.py` | 대표 그림 모으기, 결과 요약표 |

## 날짜별
| 날짜 | 할 일 | 시간 |
|---|---|---|
| 2/6 (설 연휴) | 보고서 초안 한 번 읽고 어색한 곳 표시 | 4 |
| 2/8 (설 연휴) | 보고서 4 절 숫자를 `master_table.md` 와 대조 | 4 |
| 2/9 (대체공휴일) | 영어 요약 다듬기 (본인 말투로) | 4 |
| 2/10 | README 를 결과 먼저로 정리 (그림 3 개), 한계 절 | 8 |
| 2/11 | Kaggle CPU 에서 재현 노트북 끝까지 돌려 보기 → 숫자 대조 | 8 |

## 재현 노트북 쓰는 법 (Kaggle CPU)
1. Kaggle → New Notebook → File → Import Notebook → `notebooks/reproduce_cpu.ipynb` 업로드
2. 오른쪽 Settings: Accelerator **None** (CPU 로 충분), Internet **On**
3. Save Version → Save & Run All. 15–20 분.
4. Codespace 에서 `kaggle kernels output 사용자이름/노트북이름 -p /tmp/kout` (P2 때 설정한 토큰 그대로)
5. `results/master_table.md` 숫자가 Codespace 결과와 같은지 확인 (계산 시간만 달라야 해요).

## README 체크
1. 첫 화면에 "무엇을 만들었고, 무엇으로 검증했고, 무엇을 찾았나" 가 다 보이나?
2. 숫자마다 출처 (노트 또는 그림) 가 있나?
3. 한계와 "새롭지 않은 것" 을 정직하게 썼나?
4. P1, P2 저장소로 가는 링크가 있나?
