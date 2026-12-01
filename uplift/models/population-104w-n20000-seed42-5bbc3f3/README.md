# 시드 42 구매 Uplift 모델

[`5bbc3f3`의 2만 명·104주 생성본](https://github.com/HansDavidKim/CSE4187/releases/tag/sim-data-5bbc3f3)으로 학습한 모델이다. 쿠폰 배정군 기준으로 층화해 14,000명을 학습하고 6,000명을 평가했다. 생성 시드는 42, 학습·평가 분할 시드는 0이다. 모델별 체크섬과 평가 지표는 [manifest.json](manifest.json)에 있다.

| 피처 | 모델 파일 |
| --- | --- |
| KIT36 | `kit36/tlearner.pkl`, `kit36/xlearner.pkl`, `kit36/hlearner.pkl` |
| 쇼핑 피처 v2 | `shopping-funnel-v2/xlearner.pkl` |

저장소 루트에서 [Uplift 의존성](../../readme.md#실행)을 설치한다. 이 번들은 Python 3.10.12와 scikit-learn 1.7.2로 저장했다. 같은 버전의 scikit-learn을 사용하고, 학습 당시 나머지 패키지 버전은 manifest에서 확인한다.

Release를 `uplift/artifacts/sim-data-seed42/`에 풀었다면 다음 명령으로 저장된 H-Learner를 점검할 수 있다. 쇼핑 피처 v2의 X-Learner를 쓰려면 `--model` 경로만 바꾼다.

```bash
bundle=uplift/models/population-104w-n20000-seed42-5bbc3f3
data=uplift/artifacts/sim-data-seed42
PYTHONPATH=simulator/src:. python -m uplift.predict \
  --model "$bundle/kit36/hlearner.pkl" \
  --features "$data/features" --ledger "$data/raw" \
  --output uplift/artifacts/seed42-hlearner-check \
  --allow-training-customers
```

`--allow-training-customers`는 학습 코호트를 다시 읽는 개발 점검 옵션이다. 별도의 평가·의사결정 코호트에는 해당 코호트의 피처와 원장을 전달하고 기본 옵션으로 실행한다. 출력의 `p0`와 `p1`은 각각 미발송·발송 시 4주 구매 확률이며, `uplift_score`는 그 차이다.
