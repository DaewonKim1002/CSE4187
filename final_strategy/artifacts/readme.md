# Final Strategy V2 동결 아티팩트

이 디렉터리는 Weekly 계획에서 사용하는 공식 P0와 고객별 비용 아티팩트를 원본 바이트로 제공한다. 비용 번들의 고객 ID는 Simulator에서 생성한 가상 식별자다. 모델 추론에는 [Weekly 계획 인계](../weekly_plan_handoff.md)에 명시된 별도 팀 모델과 코호트가 필요하다.

| 파일 | 용도 |
| --- | --- |
| `policy/00-P0.json` | P0 정책 및 세그먼트 규칙 |
| `cost/frozen-cost-models.json` | 동결 비용 모델 번들. Weekly 계획은 `extended_linear`를 사용한다. |
| `cost/calibrators.json` | 조건부 기대 할인비용 보정표. 고정 발송비는 보정하지 않는다. |
| `SHA256SUMS` | 세 원본 파일의 SHA-256 |

P0 설정 지문은 `302e051dffcb1811c2f0917429a515029d4d342ead908864050966fcec8436db`이다. `extended_linear`의 모델 및 보정표 지문은 각각 `75a3ed6e148743ba3e7720927dd7b0b064961a5d76405df1fde671a8206baa27`와 `fdab55982115656ccad20075d1e491ac76d4368f64c379105f114dd92d203160`이다. 비용은 2025-12-29 00:00 KST에 동결했다.

저장소 루트에서 `(cd final_strategy/artifacts && sha256sum -c SHA256SUMS)`로 확인한다. 모델과 정책 JSON은 공백 정리나 재직렬화 없이 사용한다.
