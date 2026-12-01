# eCommerce-Sim

관측 로그를 학습해 고객 행동을 생성하는 이커머스 시뮬레이터다.
조회·장바구니 추가·제거·구매·쿠폰 사용·구매 상품별 별점을 생성하고,
세션 간 장바구니와 주문 금액을 유지한다. 검색·CS·리뷰 본문은 생성하지 않는다.

## 코드 구조

```text
src/
  cli.py                   # 공통 실행 진입점
  simulate/v4/
    configuration.py       # 설정과 자료 경로
    simulator/             # 행동·방문·생애주기·거래 원장
    irl/                   # 원자료 기반 모형 학습
    data/                  # 데이터 로딩·검증·주간/실험 집계
    features.py            # 시점 이전 이력의 39개 피처
    storage.py             # 피처 SQLite 저장
    validation.py          # 원장·정답·원자료 정합성 대조
    quality.py             # 생성 분포 비교
    config/                # 실행에 필요한 번들 YAML/JSON
  analysis/                # 기존 연구 분석
  models/                  # 기존 정책·학습 코드
  preprocessing/           # 원자료 전처리
  utils/                   # 공통 경로·이벤트 도구
scripts/                   # 기존 실행 진입점과 SQL 예시
tests/                     # 회귀 검사
```

Git에는 실행 코드·테스트와 합성 프로필 생성에 필요한 집계 설정을 둔다.
원자료, 원천 고객별 학습 파일, 생성 데이터와 로컬 연구 산출물은 Git에서 제외한다.

## 실행

Python 3.10 이상에서 저장소의 `simulator/` 디렉터리 기준으로 실행한다.

```bash
cd simulator
python -m pip install -r requirements.txt
ecommerce-sim v4 generate --config src/simulate/v4/config/population.yaml --mode small \
  --n-customers 500 --weeks 104 --seed 42 --output artifacts/small
ecommerce-sim v4 validate --data artifacts/small/raw.sqlite
ecommerce-sim v4 features --data artifacts/small --output artifacts/features
```

설치 전에는 `PYTHONPATH=src python -m cli v4 ...`를 사용할 수 있다.
저장소 루트에서 설치할 때는 `python -m pip install -e "./simulator[dev]"`를 사용한다.
두 설치 방식 모두 `pyproject.toml`의 pandas 2.3.3 고정을 적용한다.
[population.yaml](src/simulate/v4/config/population.yaml)은 같은 디렉터리의 집계
설정을 읽어 고객 프로필, 상품 카탈로그, 구매 바구니와 방문 일정을 생성한다.
학습된 쇼핑·재방문·리뷰 모형과 방문·가격·바구니·리뷰 지연의 집계 분포를 사용한다.
원천 고객별 관측 프로필을 쓰는 실행과 생성 분포 및 데이터셋 ID가 달라질 수 있다.

합성 프로필 설정은 이산 쇼핑 정책과 GMM 재방문 모형을 사용한다. 각 고객의 쇼핑
보상에 따른 재방문 오프셋을 GMM에서 한 번 뽑아 전체 이력에 적용한다. GMM의
학습 범위에서 벗어난 쇼핑 보상에는 이산 모형의 재방문 오프셋을 적용한다.
기본 `population.yaml`의 활동 창은 4주(28일)다. 재방문 GLM은 4·8주 집계와
주 단위 경과시간으로 다시 학습했으며, 조건부 방문 일정도 실제 4주 관측 창에서
추정했다. 쇼핑 IRL 정책·4개 행동 계수·혼합 비중은 유지하고 재방문 계수와
return-only GMM 분포를 4주 정답으로 다시 맞췄다. GMM의 분산은 L2로 수축한
고객별 MAP 추정치의 분산이며, 행동 축 공분산은 수치 계산용 고정 하한이다.
개별 고객의 무제약 이질성이나 쿠폰 인과효과를 식별한 분포는 아니다.
새 원장은 `source-shopping-v15`, `generation_time_spec=native_4w_v1`을 기록한다.
기존 표시 없는 원장·학습 자산은 30일 계약으로 읽으며 이름만 28일로 바꾸지 않는다.

방문 일정 schema 4는 최근 4주와 그 이전 4주 START 수의 `log1p`를 표준화하여,
양성 방문 수 여섯 구간(1·2·3–4·5–8·9–16·17회 이상)의 확률을 선형 변환 뒤 softmax로
계산한다. 학습은 고객 분리와 성숙한 관측 창을 적용하고 L2=0.001로 정규화한다.
구간 안에서는 원천의 공동 방문 수·시작 시각 분포를 사용한다. 과거 8주를 완전히 관측하지
못한 초기 창은 명시적으로 schema 3의 4주 횟수 분포를 사용한다. 방문 여부 GLM·GMM·
쇼핑 IRL·canonical 계수는 바꾸지 않는다. 학습에는 `--condition-on-count --count-memory`를
함께 지정한다. `scripts/validate_visit_memory.py`로 별도 보류 고객의 조건부 예측과 같은
1,000명의 실제 샘플링을 검증한다. 과거 실패 보고서는 새 검증으로 덮어쓰지 않는다.
구매 바구니의 상품은 같은 단가의 선호 SKU로만 바꿔, 가격 전이 모형이 선택한
주문의 금액과 수량을 보존한다.

이전 30일 모형에서 동일 단가 상품 교체 규칙 적용 전, 별도 시드 222·223으로 각 2,000명·6개월을
생성해 고객별 프로필 기반 v10과 비교했다.
방문 수·주문 수·28일 미방문율·행동 비중·행동 전이의 오차를 같은 가중치로 비교했을 때
평균 오차는 이산 모형 0.1136, 전체 GMM 0.0810, 결합 모형 0.0642였다.

학습 자료는 [REES46](https://rees46.com/en/datasets)의
[Cosmetics Shop 행동 기록](https://www.kaggle.com/datasets/mkechinov/ecommerce-events-history-in-cosmetics-shop),
[Tianchi CCF2016 O2O](https://tianchi.aliyun.com/competition/entrance/231593/information),
[Amazon Reviews 2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023),
[Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)다.

기존 학습 파일로 집계 모델을 다시 만들 때는 다음 명령을 사용한다.

```bash
PYTHONPATH=src python -m simulate.v4.irl.fit_checkout_spending \
  --source-model /path/to/assets/data/models/shopping_joint_latent_source_traits.json \
  --source-cache artifacts/source_sample.parquet --cart-expiry-weeks 4 \
  --output artifacts/checkout_spending.json
PYTHONPATH=src python -m simulate.v4.irl.export_population \
  --models /path/to/assets/data/models --reward-gmm /path/to/fitted-gmm.json \
  --checkout-spending artifacts/checkout_spending.json \
  --output artifacts/population/data/models
PYTHONPATH=src python -m simulate.v4.simulator.population_response \
  --shopping artifacts/population/data/models/population_shopping.json \
  --gmm artifacts/population/data/models/population_gmm.json \
  --output artifacts/population/data/models/population_canonical.json
```

이 파일들을 사용하려면 `generate --config src/simulate/v4/config/population.yaml`에
`--assets-root artifacts/population/data/models`를 추가한다.
canonical 적합은 저장된 IRL 성분–persona 교차빈도의 모델 바인딩을 검사한다.
IRL 성분을 새로 학습했다면 그 모델의 학습 표본에서 만든 교차빈도를
`population_response --persona-transport <집계 JSON>`으로 함께 지정한다.
새 Tianchi 조사 결과를 쓸 때는 `--p1-target <검증된 P1 타깃 JSON>`을 함께 지정한다.
기본값은 번들의 `population_p1_target.json`이며, 실패한 매칭 기준이나 바뀐 원천·기간은 거부한다.

현재 집계 설정(`source-shopping-v15`)은 구매 수량과 평균 단가의 개인 성향을 고객마다
한 번 뽑아 유지한다. 같은 성향 안에서도 원천 집계에 있는 장바구니를 변동하며 뽑는다.
학습 고객의 기준시각 이전 구매만으로 고객 간·고객 내 공분산을 분리하고, 공용
장바구니 빈도에 조건부/주변 밀도 비율을 적용한다. 기존 직전 단가 커널은 함께 적용하지
않는다. 원천의 5개월 기록은 104주 동안 같은 성향이 유지된다는 가정을 검증하지 않는다.
상품 선호 가격과 결제 가격은 같은 학습 고객의 관측 순위 관계로 연결한다.
각 그룹의 기존 선호 가격 분포와 구매 수량·단가 성향 분포는 유지한다. 관측된 고객 평균의
관계를 잠재 성향에 적용하는 근사이며, 행동·방문 성향과의 상관관계는 별도로 추정하지 않았다.
기존 생성 데이터와 CLV/Uplift 학습 결과는 자동으로 바뀌지 않으므로 새 데이터로 재학습한다.

개인별로 뽑은 원천 결제 템플릿의 수량·단가를 구매 구성의 기준으로 사용한다.
`checkout_policy_version=2`는 관측 장바구니 구매 비율을 뽑아 장바구니에서 충당할
수량을 정하고, 템플릿 각 줄의 단가에 가까운 상품을 우선한다. 가격이 같으면 개인 상품
선호를 사용한다. 구매 수량은 배정된 템플릿 줄의 수량과 보유 재고를 넘지 않으며,
충당하지 못한 템플릿 수량은 직접 구매한다. 따라서 장바구니가 있어도 `mixed`·`buy_now`
주문이 가능하고, 구매하지 않은 재고는 남는다. 직접 구매 상품과 보유 SKU가 같으면 실제
보유분을 먼저 차감하므로 관측 비율은 배분 목표이지 강제된 실현 비율이 아니다.
총 결제 수량은 샘플링한 템플릿과 같지만, 부분 충당으로 상품 줄이 나뉠 수 있고 카탈로그
가격·보유 상품의 제약 때문에 금액이 완전히 같지는 않다. A가 240개 있어도 템플릿에서
1개를 배정하면 A는 1개만 결제되고 239개가 남는다. 별도 고정 수량 상한은 두지 않는다.

원천에는 실제 수량·주문 ID가 없다. 담기·삭제·구매 행을 1단위 proxy로 복원하며,
같은 시각의 연속 구매 행만 결제 묶음으로 본다. 같은 고객이 같은 상품을 나중에 다시 담은
기록만으로 중복 오류를 단정하지 않는다. IRL과 원장 재현의 `cart += 1` 의미는 유지하고,
이전의 선택 SKU 전량 구매 가정을 원천 결제 단위에 맞는 부분 구매로 교체했다.
기본 장바구니 충당 비율은 학습 사용자 중 2020-01-29 이전 자료를 4주 만료로 재현해
다시 추정했다. 만료가 선언된 충당 모형과 실행의 만료 주수가 다르면 거부한다.
4주 만료 자체는 시뮬레이션 가정이며, 주문 수·재구매율을 이전 잘못된 결제 경로의
수치로 강제 보정하지 않는다.

이 규칙은 오프라인 생성기와 온라인 환경에 공통으로 적용한다. 쇼핑 IRL·재방문·개인
가격 성향과 canonical 계수는 유지한다. 변경된 구매와 잔여 재고는 이후 상태·리뷰 수에
영향을 주므로 새 데이터로 CLV/Uplift/Retention을 다시 학습해야 한다. 기존 쿠폰 비용·효과
보정은 새 실행 지문과 일치하지 않으며 재보정이 필요하다.
`remove_from_cart`는 별도의 고객 삭제 행동으로 기록하며 관측 재고는 누락된 최초 장바구니를
포함하지 않는 대리값이다.

분석·피처 엔지니어링의 기준시점, 집계창, 예측기간 및 장바구니 만료는 모두 주 단위를 사용한다.
주간 계약은 104주(과거 52주·미래 52주), 최근/비교/간격 집계창은 4/8/13주다.
기본 설정은 같은 상품을 마지막으로 담은 뒤 4주가 되면 그 상품의 장바구니 잔량을 자동 만료한다
(`source_simulation.cart_expiry_weeks`). 같은 상품을 다시 담으면 만료 기한을 갱신하며 조회·제거는
갱신하지 않는다. 자동 만료는 사용자 행동이 아니므로 `remove_from_cart` 이벤트나 새 세션을
생성하지 않는다. 런타임·피처·원시 검증은 메타데이터의 같은 만료 규칙으로 재고를 복원한다.
직접 복원할 때는 `cart_at(tables, uid, at, metadata=metadata)`처럼 만료 메타데이터도 전달한다.
이 규칙이 없는 과거 데이터는 기존처럼 만료 없이 읽고, 과거 일 단위 만료 메타데이터는 원래
기간으로 읽는다. 새 실행은 주 단위 만료 설정만 받는다. 4주는 원천에서 추정한 값이 아닌
시뮬레이션 가정이며 IRL/GMM 가중치는 바꾸지 않는다.
새 주간 산출물의 피처 버전은 `kit39-weekly-4-8-13w-v2`다. 집계 이름은 `_4w`·`_13w`를 쓰며
최근성·기간·이벤트 간격은 실제 주수로 출력한다. 기존 학습 모델에는 명시적인 호환 함수로
원래 이름과 단위를 전달한다. 과거 달력 기준 모델과 새 주간 집계창을 섞으면 오류로 중단한다.
쿠폰 보정 완료 여부는 가중치뿐 아니라 실행 설정과 동작 코드의 지문도 확인한다.
기존 보정 파일은 새 환경에서 다시 보정하기 전까지 보정 미완료로 취급한다.

### 원천 고객별 프로필 기반 실행

[simulator.yaml](src/simulate/v4/config/simulator.yaml)에는 원천 고객별 프로필을
사용하는 실행 설정이 있다. `--assets-root`에 `data/models`를 포함한 디렉터리를
지정한다. 실제 원자료를 준비하고 `generate --fit-missing`으로 누락 모형을
학습할 수 있다. 기존 출력·모형은 덮어쓰지 않는다.

v5 기본 설정은 이산 성분 정책(`source-shopping-v10`)을 사용한다. 고객마다 원천
행동에서 학습한 대표 성향 하나를 배정하고, 해당 성향의 보상 계수와 고객의 방문 이력,
장바구니 상태를 사용해 행동을 샘플링한다.

Gaussian 경로(`source-shopping-v11`)를 재현하려면 기본 YAML과 같은 디렉터리에
설정 복사본을 만들고 `source_simulation.gaussian_reward_model_path`를
`data/models/shopping_gaussian_rewards.json`으로 지정해 `generate --config`에 전달한다.
Gaussian은 고객별 쇼핑 보상 offset 4개와 재방문 logit offset 1개를 한 번 뽑는다.
학습은 `python -m simulate.v4.irl.fit_gaussian_rewards --help`에서 확인할 수 있다.

`source-shopping-v12`는 고객별 쇼핑과 재방문 기록의 우도에서 혼합 비중·평균·전체
공분산을 근사 EM으로 학습한 GMM이다. `python -m simulate.v4.irl.fit_joint_reward_gmm --help`에
재학습 인자가 있다. 설정 복사본의 `source_simulation.reward_gmm_model_path`에 학습한
`data/models/shopping_reward_gmm.json`을 지정하고 `gaussian_reward_model_path`는 `null`로 둔다.
이 복사본을 `generate --config`에 전달한다. `generate --fit-missing`은 모집단 사전확률을 쓰는
GMM을 적합한다. 합성용 donor 성분 확률까지 저장하려면 학습기에 `--with-donor-posteriors`를
전달한다. 2단계 MAP-GMM 비교는 `simulate.v4.irl.fit_reward_gmm`에서 재현할 수 있다.

v12는 고정된 전이를 미리 묶고 Newton 갱신으로 soft Bellman 정책을 계산한다.
Bellman 잔차가 기준을 충족하면 정책을 사용하고, 계산이 수렴하지 않으면 기존 반복법으로
계산한다. 이전 30일 적격성·쿠폰 조건으로 Apple M3에서 진행한 20,000명·24개월·seed42
비교의 원시 생성과 저장 CPU 시간은
원래 v12 1,866.67초에서 1,132.63초로 줄었다. SQLite와 Parquet 14개의 체크섬은
같았다. 같은 조건의 v10은 807.97초였다. Cosmetics 5개월 분포 검증에서 GMM
보완안은 독립 고객 표본을 바꿨을 때 행동 비중, 행동 전이, 세션 길이 오차의 허용
기준을 모두 충족하지 못했다. 현재 28일 조건의 5개월 전체 분포에서는 v12가 두
보류 표본의 세 지표를 개선했다. 배정 이후 28일 대조군의 행동 비중 오차는 두
표본 모두에서 v10이 낮았다. GMM 설정을 선택하면 최적화한 v12로 실행한다.

업무 기록은 `raw.sqlite`의 고객·상품·세션·이벤트·주문·주문상품·쿠폰 7개 관계에
저장한다. `features.sqlite`는 공개 이력의 39개 피처와 배정·정답·주간/실험 테이블을
분리한다. 주간 피처 이름과 순서는 [weekly_features.py](src/simulate/v4/weekly_features.py)의
`WEEKLY_FEATURES`와 파생 DB의 `feature_registry`를 따른다.
과거 자료는 등록된 기존 피처 버전을 유지한다.
조회 예시는 [query_v4.sql](scripts/query_v4.sql)에 있다.
새 산출물은 `raw.manifest.json`의 `session_completion`에 종료 기록+30분의 완료 확인
규칙과 중단 세션 ID를 보관한다. 이 선언의 해시를 데이터셋 ID에 묶어, 비공개 진단
파일 없이도 학습·추론의 완료 세션 기준을 재현한다. 선언이 없는 기존 산출물은
기존 진단 파일 또는 기록된 종료시각의 판정 방식을 유지한다.

기본 실험의 적격성은 배정 직전 28일 방문 여부이며, 쿠폰은 배정 때 한 번 발송해
28일 동안 유효하다. 미래 28일 미방문은 기본 이탈 정답이고, 28일 미구매 정답은
실험 출력에서 별도로 제공한다. 주간 자료의 공개 KIT39는 주 단위 열과
4·8·13주 집계 창을 사용한다. 기존 예측기의 `_30d`·`_90d` 입력은 명시적인
호환 경계에서 복원한다. 기본 원천 방문·재방문 모형도 이제 4주 창을 사용한다.
과거30일 적격성·쿠폰 산출물은 해당 manifest 기준으로 읽는다.
기본 auto는 고객별 1:1 고정 무작위 배정이며 실제 발송과 사용을 구분한다. 별점은
실제 구매한 상품별 최대 한 번이다. 금액은 원자료의 통화·단위를 유지한다.
잠재 성향과 미래 정답은 예측 피처에 포함하지 않는다.

### 쿠폰 배정 전 최소 고객 이력

두 YAML의 `source_simulation.min_customer_history_days`로 쿠폰 배정 전 최소 이력
일수를 지정한다. 주간104주 생성에서는 최소91일을 적용하고 더 큰 설정값은 그대로 쓴다.
명시적 `--months` 호환 경로에서 `0`은 제한 없음이며, `30`이면 첫 쇼핑 행동 기록부터 배정
시각까지30일 이상 지난 고객만 선정한다. 가입일이나 행동한 날짜 수가 아닌 경과
기간이며, 정확히 설정 일수에 도달한 고객도 포함한다. 기존 `eligibility_window_days`의
최근 방문 조건과 함께 처치·대조 1:1 배정 전에 적용한다.

값은 비음수 정수여야 하며 사전 관측 기간을 넘을 수 없다. 외부 입력 고객이 조건을
충족하지 않으면 오류로 알린다. 적용값은 manifest와 실험 로그에 기록하고, 검증·내보내기에도
같은 기준을 적용한다. 값을 높이면 신규 고객이 제외되고 적격 고객 모집 시간이 늘어날 수 있다.
기존 데이터에는 소급 적용하지 않으므로 설정 변경 후 새 출력 경로로 생성한다.

### 쿠폰 효과 보정

`population.yaml`은 고객 생성 시 실제 IRL 계수
`[view, cart, remove, purchase, return_logit]`를 표준화하고, 하나의 학습된 선형 변환
`p_i = softmax(W θ_i + b)`로 ST/P/SD/LC 확률을 만든다. 조건부 GMM에서 뽑은
재방문 계수를 포함하며, 이 확률로 고객마다 한 번 뽑은 타입을 전체 이력에 유지한다.
학습 목적함수는 persona별 평균 확률과 Tianchi 보고서 비율의 교차 엔트로피에
`λ ||W||² / 2`를 더한 것이다. persona별 추가 intercept나 고정 인원 할당은 없다.

학습 표본에서 추정해 둔 IRL 성분–persona 교차빈도를 사용해 P0/P1/P2/P3별
계수 분포를 구성한다. 초기 프로필 이름을 보고서 persona로 임의 대응하지 않는다.
보고서 비율, 교차빈도의 출처와 모델 바인딩, 계수, L2 선택, 적합 오차는
`src/simulate/v4/config/population_canonical.json`에 기록되어 있다. 번들 모델의
선택 L2는 `1e-5`, 별도 조건부 재방문 draw에서 persona 분포 RMSE는 2.697%p,
최대 셀 오차는 6.243%p다. 각 persona의 실제 오차도 자산에 저장한다. 현재 IRL 성분의
분포가 겹쳐 네 목표를 동시에 정확히 맞출 수 없다. 추가 persona 절편으로 이를 감추지 않는다.
P_LT 목표를 별도 모집단에 강제하지 않으며, P2의 원래 persona 표본은 71명이다.
이는 개별 인과유형의 식별이나 외부 고객 예측 정확도를 검증한 값이 아니다.

P1은 원 논문 §3.2의 제외 집단을 확장한 것이다. 고정 P1 학습 고객 중 같은 사전 4주
공통 행동으로 지원되는 조회 집단은 1,191/1,831명(65.0%)이며, 이 지원 집단에서는 사전
구매가 관측되지 않았다. Tianchi에서도 이 지원 조건을 적용한 뒤, 고정한 2016-05-01·08·15·22
기준 주차마다 과거 구매 여부를 일치시켜 성향점수로 1:1 무복원 매칭했다.
총 1,051 user-week 쌍에서 이후 2주 구매가 관측된 구간은 미수령 59개(5.61%), 수령 121개(11.51%)다.
반복 사용자의 상관관계를 반영해 매칭 사용자 그래프의 연결성분을 bootstrap했다.
독립 잠재결과 가정을 적용한 P1 목표 ST/P/SD/LC는 0.65%/10.87%/4.97%/83.52%다.
세부 출처·표본·불확실성은 `population_p1_target.json`에 보존한다. 행동 깊이의 도메인 차이와
추가 쿠폰 수령 차이가 남으므로 전체 P1의 동일성이나 단일 쿠폰의 인과효과로 해석하지 않는다.

초기 타입은 실제 구매 행동 오즈와 방문 확률에 연결된다. P는 양의 변화, SD는 음의 변화,
ST/LC는 효과 0을 사용한다. 감쇠는 원 `paper.pdf` §3.4 식 (4)의
`d(k)=max(0,1-floor(k/7)/5)^2`, 누적 노출량은 `E=sqrt(sum d)`를 그대로 사용한다.
한 번 수령했을 때 주차별 노출량은 1/.8/.6/.4/.2이며, 35일째(6주차 시작) 정확히 0이다.
모든 과거 수령을 합치며 할인 사용·만료로 기억효과를 끊지 않는다. 쿠폰 결제 유효기간은
별도로 4주를 유지한다. 구매 점수와 재방문 logit에 각각 노출량을 곱한 signed 보정항을 더한다.
12일·14일 전역 효과 종료 조건은 이 경로에서 사용하지 않는다.

효과 크기는 타입 샘플링 모형과 분리한다. `coupon_effect_model_path`의 구매·방문 head는
P/SD 각각에 대해 `softplus(a + uᵀ standardized_IRL5)`를 계산한다. P에는 양의 부호,
SD에는 음의 부호를 붙이고 ST/LC는 정확히 0이다. 이 값에 논문의 노출량 `E`를 곱하며,
기존 초기값 strength=4를 추가로 곱하지 않는다. 개별 고객의 처음 뽑은 타입·IRL 계수는 바꾸지 않는다.

Tianchi의 실제 구매/조회 기록과 4주 기록 활동으로 L2를 적용한 잠재 혼합 likelihood를 학습한다.
원천에 관측되지 않은 IRL·타입은 사전 행동의 soft persona–actor 분포와 고정 q로 적분한다.
원천 구매/조회 오즈를 시뮬레이터의 두 행동 간 오즈로 전이하는 데 softmax 가정을 사용하며,
4주 기록 활동을 세션 방문 확률에 연결하는 것은 도메인 간 전이 가정이다. 효과 head는 원천의
여러 쿠폰 조건을 합친 모형이며, 이를 실행 환경의 고정 10% 쿠폰에 적용하는 것도 시나리오 가정이다. 개별 인과효과나
다섯 행동 전체의 구매 확률을 원천에서 식별했다는 뜻은 아니다. 새 head의 사용자·시간 holdout도
기존에 추정한 q·persona 전이에 조건부인 검증이다. 과거 주간 방문율을 목표값으로 강제하지 않는다.

쿠폰이 없거나 효과가 0이면 두 보정항은 0이다. 실제로 발생한 구매에만 Tianchi 사용률·지연으로
쿠폰 사용을 기록한다. 기존 결제 사용 오즈 배율은 별도 시나리오 설정이며 새 head의 추정 계수가 아니다.
계수·확률·타입은 private state와 진단에만 저장한다.
아래 기존 전체 평균 uplift 검증치를 새 구조의 성능으로 쓰지 않는다.
고객 적격성 선별 이후의 타입 비율은 초기 모집단의 적합 비율과 달라질 수 있다.

`simulator.yaml`의 기존 경로는 발송에 따른 방문 효과, 10% 할인에 따른 추가
구매 효과, 발생한 구매에서의 쿠폰 사용을 각각 모의한다. 구매는 장바구니와 쇼핑 상태에
따른 행동 확률로 생성된다. 쿠폰 사용은 이 중 유효기간과 사용 가능 시점을 충족하는 구매에
기록한다. 아래는 기존 공통 효과 경로에서 보정·검증한 값이다.

- [Hillstrom 이메일 실험](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html?m=0)의
  발송군과 미발송군에서 14일 방문율 차이 +6.09%p와 구매율 차이 +0.50%p를 구했다.
  발송은 첫 방문 후보가 14일 안에 있는 경우의 방문 확률에만 직접 영향을 준다.
  발송으로 유도된 방문에서의 구매 확률을 보정해 발송군 전체의 구매율 차이를 맞췄다.
- [Gubela 외 실험 §4.1·표 2](https://doi.org/10.1007/s10796-022-10283-4)의
  할인 없는 뉴스레터 대비 10% 할인 뉴스레터의 12일 구매율 차이 +0.32%p를
  할인에 따른 추가 효과의 기준으로 썼다. 실제 실험의 할인은 장바구니에 적용됐다.
- [Gopalakrishnan·Park 실험 표 2](https://thearf-org-unified-admin.s3.amazonaws.com/MSI/2020/06/MSI_Report_19-106-1.pdf)의
  7일 구매자 중 사용 비중 16.4%(0.56% ÷ 3.42%)에 맞춰 Tianchi 사용 오즈를
  조정했다. Tianchi는 구매 이력별 상대 오즈와 사용 지연 분포를 제공한다. 비중의 기준이
  된 실험은 20달러 이상 구매에 7달러를 할인했다.

시드 310–313에서 각 2,000명·6개월을 생성했다. 같은 고객과 난수로 효과 없음,
발송 효과만, 발송과 할인 효과를 모두 켠 경우를 비교해 `coupon_effect_calibration`의
계수를 적합했다. 동일 단가 교체 규칙을 적용한 후 별도 시드 324–331에서 각
2,000명·6개월을 생성해 다시 평가했다. 14일 발송 방문 효과는 +5.89%p,
14일 발송 구매 효과는 +0.575%p, 12일 할인 추가 구매 효과는 +0.475%p였다.
같은 표본에서 7일 구매자 129명 중 26명(20.2%)이 쿠폰을 사용했다.
이 기준들을 다른 상품과 발송 조건에 옮겨 적용했으므로 28일 효과와 고객별 효과는
시뮬레이션 추정치다.

평가 전용 반응 결과는 업무 기록과 다른 경로로 내보낸다.

```bash
ecommerce-sim v4 export-experiment --data artifacts/small \
  --output artifacts/experiment --evaluation-output artifacts/evaluation_only/small
```

쌍대 평가는 조건부 재방문 확률을 비교한다. Uplift의 28일 구매 학습 정답은
`no_purchase_labels.parquet`의 실제 주문에서 계산한 값을 사용한다.
기존 `run`·Starbucks·`campaign` 환경은 별도 연구 경로로 보존한다.

### 쿠폰 수령 = 방문 (raw schema 6)

이 시뮬레이터는 e-commerce를 가정하므로 쿠폰 수령과 방문이 함께 일어난다.
쿠폰은 `sent_at`(as-of 시각 t0)에 발송되고, 고객은 첫날 안의 수령 시각에 받는다.
수령 시각은 적합된 세션 시작 시각 분포에서 고객별 독립 난수(`seed`, 내부 고객 ID,
`coupon_receipt_time`)로 뽑으며 `metadata.coupon_receipt_timing`에 정책과 시간대 확률을 기록한다.
그 시각에 진행 중인 세션이 없으면 수령 세션을 새로 시작하고, 있으면 그 세션에 붙인다.
`coupons.received_session_id`가 그 세션을 가리킨다(raw schema 6, 5 이하 데이터도 그대로 읽는다).

- 4주 활동 구간은 t0 기준으로 유지하고 첫 구간의 재방문 확률은 t0 직전 이력으로 계산한다.
  수령 세션 때문에 최근 방문 경과 시간이 몇 분으로 바뀌어 재방문이 부풀려지지 않는다.
  같은 구간의 자연 세션은 수령 세션이 끝난 뒤에만 시작한다.
- 쿠폰은 수령 후 유효기간(28일) 안의 첫 주문에 자동 적용되고 한 번만 쓰인다
  (`metadata.coupon_redemption_policy = first_eligible_order_v1`). 원장 검증이 같은 규칙을 재현한다.
- 이탈·재방문 라벨(`labels.churn`, `experiment_log.factual_no_session` 등)은 수령 세션을 세지 않는다
  (`retention_session_scope`). 수령 세션은 원장, 활동 피처, 매출에는 그대로 남는다.
  쿠폰을 받은 것만으로 처치군이 "잔존"으로 바뀌지 않는다.
- 쿠폰 효과 강도는 `paper.pdf` §3.4 방식(같은 가상 고객의 발송·미발송 14일 구매율 비교)으로 맞췄다.
  페르소나 그룹별 목표를 모두 허용오차 안에 맞추지는 못했고, 전체 효과가 목표와 같아 사용자 결정으로 채택했다.
  기록과 한계는 로컬 `artifacts/coupon_effect_v5_paper_20261201/`(`adoption.json`)에 있다.
  목표 비율은 수령 정의 수정(사용된 쿠폰의 Action 1 행 포함) 이전 값이며 후속 갱신 대상이다.

### Retention 입력

v5의 공통 입력 `kit39-review-cart-v3`는 v4 사전의 39개 컬럼과 순서를
따른다. F21–24는 기준시점 전에 끝난 마지막 세션을 전체 관측 이력에서 찾는다.
30일 집계, 두 30일 창의 차이, 90일 방문 간격은 각자 필요한 구간이 관측된
경우만 계산한다. 가입 이후 장바구니 이력이 일부 빠지면 현재 장바구니는
결측으로 둔다. 미방문 정답은 배정 직전 28일 적격 고객의 배정 후 28일을
관측해서 계산한다. `kit39-review-cart-v2` 산출물도 이 적격성과 정답 정의를
기록한 경우 Retention 로더로 읽을 수 있다. 30일 적격성을 사용한 과거 자료는
현재 설정으로 다시 생성해야 한다.

```python
from simulate.v4.data.loader import load_retention_inputs

snapshots, X, y = load_retention_inputs("artifacts/features")
```

`X`는 등록 순서대로 KIT39만 담는다. `y=1`은 28일 미방문이다. 같은
고객·기준시각·snapshot의 피처와 라벨을 연결하고 성숙한 결과만 반환한다.
`snapshots.policy_id`는 관측된 실험 정책이다. 단일 실험 snapshot은
입력 점검에 사용할 수 있고 시간순 학습에는 서로 다른 기준시점의 성숙한
샘플이 필요하다.

추가 분석은 [기준 시점 이전 세션·주문 조회](scripts/query_v4.sql)에서 시작한다.
raw DB의 UTC 시각은 `2025-01-05T15:00:00.000000000+00:00` 형식으로 바인딩한다.
조회 전용 장바구니 전환율은 최근 4주 완료 세션 중 담기가 있었던 세션을 분모로
하고, 첫 담기 뒤 같은 세션에서 주문한 비율이다. 관측 창이 불완전하거나 분모가
0이면 NULL이다. 장바구니 이후 구매라는 구성개념은
[Esmeli와 Gokce (2025)](https://www.mdpi.com/0718-1876/20/1/28)를 참고했다.
4주 집계는 프로젝트의 산식이며 모델 피처 채택에는 별도 검증이 필요하다.

### Uplift 입력

`features` 명령이 생성한 디렉터리에서 실험 고객, 주간 합계, 배정 시 장바구니를 읽는다.

```python
from simulate.v4.data.loader import load_uplift_inputs

customers, weekly, cart = load_uplift_inputs("artifacts/features")
```

`w0`는 서울 월요일 00시의 배정 시점이다. 새 주간 입력의 체류 시간은 `session_weeks`로
제공하고, `net_revenue`와 장바구니 금액은 원천 최소 단위로 유지한다. 과거 입력의
`session_minutes`는 기존 계약대로 읽는다. 각 입력의
`attrs`에는 dataset ID, seed, 통화와 금액 단위가 있다.
Retention과 Uplift 로더는 피처 디렉터리의 manifest 체크섬으로 각 입력 파일을
검증한다.
`weekly_panel.session_weeks`는 관측을 마친 뒤의 주간 합계다. 배정 시점에
열려 있던 세션이 있다면 종료 확인 여부가 과거 주간값에 영향을 줄 수 있다.
검증한 v5 1,000명 자료에서 배정 시점을 가로지르는 세션은 0건이었다.

## 보정한 원천 모형의 주간 실행

기본 `population.yaml`은 Git에 포함된 집계 설정만으로 실행된다. 별도로 학습한
Cosmetics/Electronics 모형과 Tianchi 일별 모형은 로컬 학습 파일과 보정된 설정을
준비해 다음 API로 내보낸다. 이 원천별 학습 파일과 연구 결과는 Git에 포함하지 않는다.
Tianchi는 날짜별 클릭/구매를 유지하며 미관측 주문·금액을 만들지 않는다.

```bash
cfg=/path/to/calibrated/config.json
PYTHONPATH=src:. python scripts/export_main_campaign_dataset.py \
  --config "$cfg" --domain cosmetics --customers 128 --seed 42 --output artifacts/campaign
```

`--domain`은 `cosmetics`, `electronics`, `tianchi` 중 하나다. 104주 내보내기는
해당 환경의 쿠폰 보정 완료를 요구한다. RL 실행기는
`scripts/run_main_world_benchmark.py`이며, source·coupon·104주 근거와 정확한
입력 SHA를 묶은 manifest 없이는 학습하지 않는다. `--plan`은 학습하지 않는다.
인자와 동결 조건은 각 스크립트의 `--help`에서 확인할 수 있다.

정책 비용 민감도 실험에는 `--conversion-value 1000 --coupon-cost 500`처럼
구매 가치와 단위 비용을 명시한다. S는 발송, D는 사용에 비용을 적용하며
학습 보상·평가 점수·통제군 요약에 같은 계수를 사용한다. 기본값은1000/100이다.
이 계수는 모의 사업 가치이며 쿠폰 할인율·반응 모형·원천의 현금 기록을 바꾸지 않는다.
계수가 다른 정책은 별도 출력 경로와 동결 manifest에서 새로 학습한다.

### 데이터 생성 시 쿠폰 발송 모드

오프라인 `v4 generate`에 `--customer-id-prefix COST-FIT`을 붙이면 `COST-FIT-0000001`처럼 코호트별 공개 ID를 만든다.
`COST-EVAL`, `POLICY-DEV`, `FINAL-EVAL` 등 서로 다른 접두어와 seed를 사용해 독립 표본의 ID 충돌을 피한다.
접두어는 영문 대문자로 시작하는 대문자·숫자·하이픈 조합(최대32자)이며 `--customers`와 함께 쓸 수 없다.
명시 쿠폰 배정에도 공개 ID를 사용한다(예: `--coupon-customer-ids COST-FIT-0000002`).
내부 ID와 난수 키는 유지하므로 같은 설정·seed의 행동은 접두어와 무관하고, 생략하면 기존 `U0000001` 형식을 유지한다.
따라서 접두어만 바꾸고 seed를 같게 두면 행동이 똑같은 복제 코호트가 된다. 독립 코호트에는 반드시 다른 seed를 쓴다.
`event_id` 같은 정수 키는 데이터셋마다 1부터 시작하므로, 코호트를 합칠 때는 (`dataset_id`, `event_id`)처럼
데이터셋 식별자와 함께 키를 만든다.

`v4 generate`와 `scripts/export_main_campaign_dataset.py`는 같은 세 모드를 지원한다.
`auto`(기본값)는 기존 seed·1:1 무작위 배정을 유지한다. `none`은 전원 미발송,
`assign`은 명시 고객 ID 또는 무작위 고객 수·비율로 고객 단위 고정 배정을 한다.
배정된 고객에게 t0에 한 번 보내며 이후 재발송하지 않는다. 주간 RL 정책의
매주 의사결정과는 별도다. 최소 이력13주, 적격성4주, 유효기간4주를 적용한다.

```bash
PYTHONPATH=src python -m cli v4 generate --config src/simulate/v4/config/population.yaml --n-customers 128 --weeks 104 --seed 42 --coupon-mode none --output artifacts/population_none
PYTHONPATH=src python -m cli v4 generate --config src/simulate/v4/config/population.yaml --n-customers 128 --weeks 104 --seed 42 --coupon-mode assign --coupon-ratio .25 --coupon-assignment-seed 7 --output artifacts/population_quarter
PYTHONPATH=src python -m cli v4 generate --config src/simulate/v4/config/population.yaml --n-customers 128 --weeks 104 --seed 42 --coupon-mode assign --coupon-customer-ids U0000002 U0000005 --output artifacts/population_selected
```

`--coupon-count`는 비율 대신 인원을 지정한다. ID·인원·비율은 하나만 사용한다.
비율은 `floor(고객 수×비율)`명을 복원 없이 뽑고 실제 배정확률 k/n을 기록한다.
지정 ID는 정확히 일치해야 하며 중복·없는 ID·잘못된 비율은 거절한다.
campaign의 ID는 `env.customer_id_for_seed(_seed(seed, domain, index))` 형식이며,
같은 seed의 기존 export에서 고객 ID를 골라 다시 지정할 수 있다.
고객 선택은 행동 생성 RNG를 소모하지 않는 별도 seed를 사용한다.
배정과 실행은 `treatments.parquet`·manifest에 기록하며39개 예측 특징에는 넣지 않는다.
config에서는 `source_simulation.coupon_assignment: {mode: assign, ratio: 0.25, seed: 7}`로 지정한다.

기본 생성 기간은 정확히104주(과거52주+미래52주)다. 과거 config의 시간대 없는
`start_at`은 이 주간 모드에서 서울 시각으로 명시적으로 해석한다. 새 config에는
월요일 자정의 `+09:00` 시각을 권장한다. `--months`를 명시한 기존 월간 실험은
이전 관측 달력과30/60/90일 특징을 유지하는 호환 경로다. 주간 CLV는
과거13주 입력과 미래52주(364일)의 쿠폰 할인 후 실결제액을 사용한다.
`future_revenue_12m`은 이52주 정답의 기존 필드명이다. 전원 발송 자료에는
미발송 CLV 학습 정답이 없으므로 loader가 명확히 거절한다. Tianchi의 금액은
미관측으로 남기며 별도 구매일수 proxy를 화폐 CLV로 바꾸지 않는다.

## 검증

생성 검증은 고객 1,000명·고정 시드 하나로 수행하고 같은 원장을 재사용한다.
GMM·IRL 혼합 비율과 페르소나별 행동을 확인할 때는 최초 모집단과 활동 조건을
통과한 고객을 구분한다. 개인별 확률의 합과 실제 배정 수를 대조하여 모형의 근사 오차와
유한 표본의 샘플링 변동을 분리한다. 필요한 검사에서 발생한 실패·판정 유보는 그대로 기록한다.

```bash
PYTHONPATH=src python -m pytest -q
```

기존 정책의 로컬 학습 파일이 필요한 테스트는 파일이 없을 때 사유를 표시하고
건너뛴다. 원자료 대조와 생성 품질 비교는 각각 `simulate.v4.validation`,
`simulate.v4.quality`의 `--help`에서 실행 인자를 확인할 수 있다.
