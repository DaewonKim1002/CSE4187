# 시드 42 구매 Uplift 모델

`562b16e`의 시뮬레이터로 만든 2만 명·104주 생성본으로 학습한 모델이다. 쿠폰 배정군 기준으로
층화해 14,000명을 학습하고 6,000명을 평가했다. 생성 시드는 42, 학습·평가 분할 시드는 0이다.
모델별 체크섬과 평가 지표는 [manifest.json](manifest.json)에 있다.

| 피처 | 모델 파일 |
| --- | --- |
| KIT36 | `kit36/tlearner.pkl`, `kit36/xlearner.pkl`, `kit36/hlearner.pkl` |
| 쇼핑 피처 v2 | `shopping-funnel-v2/xlearner.pkl` |

저장 환경은 CLV 번들과 같은 Python 3.12.3, numpy 2.5.5, pandas 2.3.3, scipy 1.18.1, pyarrow 26.0.1,
scikit-learn 1.9.1이다. 같은 scikit-learn 버전으로 불러온다. 다른 버전에서는 `InconsistentVersionWarning`이 난다.

## 홀드아웃 성능

평가 고객 6,000명(배정군별 3,000명)에서 관측한 평균 효과(ATE)는 +6.37%p다
(대조군 구매율 8.17%, 처치군 14.53%). 무작위 타기팅의 Qini 기준선은 0이다.
95% 구간은 배정군 내 2,000회 복원추출로 구했다.

| 모델 | 피처 | Qini | 10분위 Qini | 95% 구간 | 구매 ROC AUC |
| --- | --- | ---: | ---: | --- | ---: |
| H-learner | KIT36 | 0.00974 | 0.01005 | [0.00505, 0.01504] | 0.785 |
| X-learner | KIT36 | 0.00799 | 0.00790 | [0.00312, 0.01315] | 0.787 |
| X-learner | 쇼핑 피처 v2 | 0.00779 | 0.00788 | [0.00283, 0.01298] | 0.789 |
| T-learner | KIT36 | 0.00361 | 0.00336 | [-0.00185, 0.00909] | 0.788 |

점수 상위 일부에만 쿠폰을 보낼 때 얻는 증분 구매(평가 고객 1인당, 10분위 Qini 곡선)는 다음과 같다.
무작위 발송은 비율에 비례해 ATE를 얻는다.

| 상위 발송 비율 | 무작위 | H-learner | X-learner | X-learner 쇼핑 v2 | T-learner |
| --- | ---: | ---: | ---: | ---: | ---: |
| 10% | 0.0064 | 0.0147 (2.30배) | 0.0113 (1.78배) | 0.0133 (2.09배) | 0.0113 (1.78배) |
| 20% | 0.0127 | 0.0219 (1.72배) | 0.0220 (1.73배) | 0.0240 (1.88배) | 0.0203 (1.60배) |
| 30% | 0.0191 | 0.0337 (1.76배) | 0.0333 (1.75배) | 0.0300 (1.57배) | 0.0287 (1.50배) |
| 50% | 0.0318 | 0.0460 (1.45배) | 0.0433 (1.36배) | 0.0416 (1.31배) | 0.0373 (1.17배) |

같은 홀드아웃에서 비교한 탐색적 결과다. H와 X의 차이 구간은 0을 포함하며, H가 T보다 높은 것만
구간이 0을 넘는다(H − T 10분위 Qini 차이 [0.0017, 0.0112]). 실제 소매 성능이 아니라 생성 데이터의 결과다.

## 재현과 점검

`sim-data-5bbc3f3` Release의 이벤트·세션·주문·쿠폰·고객·라벨 표는 이 생성본과 내용이 같다.
비공개 진단 열 `coupon_return_probability_28d`(#29)와 파일 바이트만 달라 원장 SHA가 다르다.
Release를 `uplift/artifacts/sim-data-seed42/`에 풀었다면 다음처럼 저장된 H-Learner를 점검할 수 있다.
쇼핑 피처 v2의 X-Learner를 쓰려면 `--model` 경로만 바꾼다.

```bash
bundle=uplift/models/population-104w-n20000-seed42-562b16e
data=uplift/artifacts/sim-data-seed42
PYTHONPATH=simulator/src:. python -m uplift.predict \
  --model "$bundle/kit36/hlearner.pkl" \
  --features "$data/features" --ledger "$data/raw" \
  --output uplift/artifacts/seed42-hlearner-check \
  --allow-training-customers
```

생성부터 다시 하려면 [Uplift 실행](../../readme.md#실행)의 명령에 `--mode full --n-customers 20000 --weeks 104
--seed 42 --coupon-mode auto`를 준다. 이 환경에서 생성은 99분, 검증과 피처 생성은 16분, 모델 4개 학습은 2분이 걸렸다.

`--allow-training-customers`는 학습 코호트를 다시 읽는 개발 점검 옵션이다. 별도의 평가·의사결정 코호트에는
해당 코호트의 피처와 원장을 전달하고 기본 옵션으로 실행한다. 출력의 `p0`와 `p1`은 각각 미발송·발송 시
4주 구매 확률이며, `uplift_score`는 그 차이다.
