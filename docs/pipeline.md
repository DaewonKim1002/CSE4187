# 세부 파이프라인과 시뮬레이터 EDA

저장소 루트 [README](../README.md)의 전체 구조를 단계별로 나눠 본 그림이다. 그림 원본(HTML)은 [dashboard/presentation/diagrams/](../dashboard/presentation/diagrams/)에 있다.

## 1. 시뮬레이터: 원천 데이터에서 고객 만들기

REES46 행동 로그에서 구매 단계별 고객 비율(Home Group), 행동 함수(IRL), 페르소나(GRU 임베딩 + K-means)를 학습한다. Tianchi O2O에서는 쿠폰 반응 유형(ST · P · SD · LC)을 얻는다. 시뮬레이터는 이 넷을 조합해 고객을 만든다.

![시뮬레이터 구조](../dashboard/presentation/SimulatorDiagram_abstract.png)

두 데이터를 이어 페르소나별 쿠폰 반응 확률을 정하는 과정:

![페르소나와 쿠폰 반응](../dashboard/presentation/PersonaPipeline_abstract.png)

자세한 설명: [simulator/README.md](../simulator/README.md)

## 2. 고객 Lifecycle

가입한 고객은 4주마다 재방문 판정 → 방문 계획 → 구매 세션 × N → 마무리를 반복한다. 고객별 행동 log는 이 루프가 만든다.

![고객 Lifecycle](../dashboard/presentation/SimulatorLifeCycleDiagram_abstract.png)

## 3. 최종 전략

세 모델의 예측으로 고객을 나누고, 비용을 추정하고, 예산 안에서 발송 고객을 고른다(Greedy · MILP). 고른 고객에게 시뮬레이터에서 쿠폰을 보내 28일 결과를 평가한다.

![최종 전략](../dashboard/presentation/StrategyPipeline_abstract.png)

자세한 설명: [final_strategy/readme.md](../final_strategy/readme.md), 모델별로는 [Retention](../retention/readme.md) · [Uplift](../uplift/readme.md) · [CLV](../clv/readme.md)

## 4. 시뮬레이터 EDA: 실제 고객과 비교

학습에 쓰지 않은 실제 고객과 시뮬레이터 고객의 행동 분포를 비교했다.

이벤트 종류 비율과 다음 행동 확률:

![이벤트 비율과 다음 행동 확률](../dashboard/presentation/SimulatorEDA1.png)

세션당 이벤트, 세션 간격, 주문당 수량, 퍼널 전환율(1차 Markov 기준선과 함께):

![구조 충실도](../dashboard/presentation/SimulatorEDA2.png)

페르소나 비율, 재방문 간격, 장바구니 세션의 결과:

![페르소나와 재방문](../dashboard/presentation/SimulatorEDA5.png)

쿠폰 효과와 반응 유형:

![쿠폰 효과](../dashboard/presentation/SimulatorCombined.png)

기존 시뮬레이터와의 비교:

![기존 시뮬레이터 비교](../dashboard/presentation/SimulatorDifference.png)
