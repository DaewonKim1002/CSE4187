# 대시보드

[app.py](app.py)는 Streamlit으로 만든 통합 대시보드이고 데이터 처리는 [src/dashboard_data.py](../src/dashboard_data.py)가 맡는다.
디자인 규칙은 [DESIGN.md](DESIGN.md)이고 [theme.css](theme.css)가 이를 Streamlit 화면에 입힌다.
실행 방법과 데이터 출처는 저장소 [README의 대시보드](../README.md#대시보드)에 있다.

```bash
python src/dashboard_data.py      # Release 파일을 results/dashboard/에 받고 SHA-256 확인
streamlit run dashboard/app.py --theme.base=light --theme.primaryColor=#3ecf8e
```

| 탭 | 내용 |
| --- | --- |
| 개요 | 평가 고객 수, 평균 이탈 확률, Persuadables 비율, 전략별 비용당 증분 결제액 |
| 이탈 위험 | 이탈 확률 분포, 미발송군의 예측과 실제 28일 무세션 비교 |
| Uplift 4분면 | p0 × p1 분포와 4분면 고객 수. 기준선은 미발송군의 실제 28일 구매율, p1 < p0이면 Sleeping Dogs |
| CLV | 실제 52주 매출 분포, 예측 CLV 10분위별 비교, 상위 고객 목록 |
| 예산 · ROI | 전략별 예산과 실현 비용, What-if(예산 50/100/200%), 세그먼트별 배분 |
| A/B 테스트 | 군별 28일 구매율, 주 비교 2건(Holm 보정)의 차이와 95% 신뢰구간, 검정력 |
| 대상 고객 | 예상 순가치 또는 Priority 순 고객 목록, 필터와 CSV 내려받기 |
| 세그먼트 · Priority | 세그먼트별 Priority(Uplift × 예측 CLV) 합계, 업무 세그먼트 6종 |

`?tab=번호`(0부터)를 주소에 붙이면 그 탭이 먼저 열린다.

[presentation/](presentation)은 최종 발표 자료다. 슬라이드와 다이어그램 HTML이 쓰는 디자인 토큰은 [presentation/styles.css](presentation/styles.css)에 있다.
