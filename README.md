### 규칙
- 각자의 기능은 feat/기능명 브랜치에서 개발
    - 고장은 fix/기능명
- conflict 없을 시 메인에 병합알아서. conflict 나면 카톡방에 보고
- 웬만하면 자신의 디렉토리에서 작업. 
- docs, common은 필요하다 싶으면 추가 가능.
- 라이브러리는 루트 `requirements.txt`에만 추가하고, 확인한 버전을 `requirements-lock.txt`에 적는다. 모듈 폴더에 requirements 파일을 따로 두지 않는다.
- 설정값(경로, 하이퍼파라미터, 임계값)은 `config/config.yaml`의 자기 섹션에만 추가한다.

### 설치

Python 3.12에서 저장소 루트에 가상환경을 만들고 한 번에 설치한다. 시뮬레이터, Uplift, Retention, CLV, 최종 전략이 같은 환경을 쓴다.

```bash
python -m venv .venv
. .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt -c requirements-lock.txt
```

- [requirements.txt](requirements.txt)는 프로젝트가 직접 쓰는 라이브러리와 허용 범위다.
- [requirements-lock.txt](requirements-lock.txt)는 정확한 버전이다. Retention, Uplift, CLV, 최종 전략을 함께 실행해 확인한 환경(Ubuntu 22.04 WSL2, Python 3.12.3)의 버전에, 시뮬레이터 패키지와 pytest가 더 설치하는 패키지를 더했다. `-c`로 주면 이 버전으로 설치된다.
- PyTorch는 확인한 환경과 같은 CPU 버전으로 설치된다. `requirements.txt`가 PyTorch의 CPU 패키지 주소를 지정하므로 옵션을 따로 붙이지 않는다. CI도 같은 명령으로 설치한다.
- 최종 전략의 선택적 HiGHS backend만 [final_strategy/requirements-highspy.txt](final_strategy/requirements-highspy.txt)로 따로 설치한다.

### 설정

설정은 [config/config.yaml](config/config.yaml) 한 파일에 있다. 데이터 생성 조건(`simulator`), 데이터 위치(`data`), 결과 폴더(`outputs`)와 Uplift, Retention, CLV의 값이 섹션으로 나뉘어 있다. 데이터 위치를 한 번 적으면 세 모듈이 같은 데이터를 읽는다.

아래 [실행](#실행)의 `src/main.py`가 이 파일을 읽는다. 모듈을 따로 실행할 때도 같은 파일을 넘긴다.

```bash
python -m uplift.train    --config config/config.yaml
python -m retention train --config config/config.yaml
python -m clv run         --config config/config.yaml
```

- 명령행 인자를 주면 파일의 값보다 우선한다. 파일 안의 경로는 저장소 루트 기준이다.
- 섹션별 항목과 최종 전략의 설정 위치는 [config/readme.md](config/readme.md)에 있다.

### 실행

[src/main.py](src/main.py) 하나로 데이터 생성부터 세 모델의 학습, 모니터링, 최종 전략의 예산 계획까지 실행한다. `config/config.yaml`을 읽어 각 모듈의 명령을 저장소 루트에서 실행하고, 모듈이 만든 파일을 `models/`와 `results/`에 모은다.

```bash
python src/main.py --mode simulate    # 시뮬레이터 데이터 생성, 검증, 피처
python src/main.py --mode train       # Retention(이탈 예측) 학습
python src/main.py --mode uplift      # Uplift 학습과 4분면 분류
python src/main.py --mode clv         # CLV 학습, 평가, 예측
python src/main.py --mode monitor     # 독립 실행으로 Retention 평가, 분포 변화(PSI/KS) 점검
python src/main.py --mode optimize    # 계획 코호트 생성, 학습한 세 모델로 최종 전략의 예산 계획
python src/main.py --mode all         # 위 여섯 단계를 순서대로(예산 항목이 없으면 optimize를 뺀 다섯 단계)
python src/main.py --mode optimize --budget 50000000   # 총예산을 직접 줄 때(설정의 예산보다 우선)
```

| 모드 | 실행하는 모듈 명령 | 결과 |
| --- | --- | --- |
| `simulate` | `python -m cli v4 generate`, `validate`, `features` | `data/dataset/`, `data/features/` |
| `train` | `python -m retention train` | `models/retention/<버전>/`의 `bundle.joblib`과 `run_status.json`, `results/retention_metrics.json`(모델별 ROC-AUC), `results/retention_comparison.md`, `results/shap_summary.png`, `results/shap_importance.csv` |
| `uplift` | `python -m uplift.train` | `models/uplift/<버전>/`의 T/X/H 모델, `results/uplift_predictions.csv`(고객·모델별 `p0`, `p1`, `uplift_score`, 4분면 `segment`), `results/uplift_evaluation.csv`, `results/uplift_qini_curve.csv`, `results/uplift_qini_decile_curve.csv` |
| `clv` | `python -m clv run` | `models/clv/<버전>/`의 번들, `results/clv_predictions.csv`(고객별 CLV와 상위 20% 표시), `results/clv/`(CLV 작업 폴더. 평가 리포트는 `reports/`) |
| `monitor` | `python -m cli v4 generate`, `validate`, `features`(다른 seed), `python -m retention evaluate` | `data/monitor/`, `results/monitoring_report.json`(피처별 PSI·KS와 임계값 초과 알림), `results/retention_independent_evaluation.json`, `results/ab_test_report.json`, `results/ab_test_report.md` |
| `optimize` | `python -m cli v4 generate`, `validate`, `features`(계획 코호트), `python src/model_versions.py`, `python -m final_strategy weekly-plan` | `data/plan/`, `results/strategy/`(계획 입력 `planning.json`, `model_declaration.json`과 weekly-plan의 결과 폴더 `weekly_plan/`), `results/segments_6plus.csv`(고객별 6+ 세그먼트, `priority_score`, `priority_rank`), `results/segments_6plus_summary.csv`(세그먼트별 고객 수와 우선순위 점수), `results/strategy_segment_summary.csv`(업무 세그먼트별 고객 수와 발송 수), `results/strategy_budget_summary.json`(예산, 계획 한도, 발송 수, 예상 비용, 예상 순가치, 예상 ROI), `results/strategy_budget_what_if.csv`(예산 50%, 100%, 200%의 발송 수와 예상 ROI) |

- 값은 `config/config.yaml`에서 바꾼다. 고객 수와 seed는 `simulator`, 결과 폴더는 `outputs`, 모델 설정은 각 모듈의 섹션이다. `--customers`, `--seed`, `--models-dir`, `--results-dir`, `--budget`을 주면 파일의 값보다 우선하고, `--config`로 다른 설정 파일을 쓸 수 있다.
- 기본값은 팀 표준 실행(20,000명, 104주, seed 42)이다. 기본 설정의 `all`은 시뮬레이터 데이터를 세 번 만든다. 학습 20,000명(`simulator`), monitor 10,000명(`monitor`), 계획 10,000명(`optimize`)이다. 20,000명의 생성은 99분, 검증과 피처 생성은 16분이 걸린 [기록](uplift/models/population-104w-n20000-seed42-562b16e/README.md)이 있어, 10,000명을 그 절반으로 잡으면 데이터를 만드는 데만 4시간 가까이 걸린다(이 기록에서 어림한 값이고 기본 크기로 재지 않았다). 모델 학습과 계획은 이 밖이다. `--customers`는 학습 데이터의 고객 수만 줄이고, monitor와 계획 코호트의 고객 수와 Retention의 모델 탐색은 그대로다.
- 연결만 빨리 확인하려면 `config/config.yaml`을 복사해 아래처럼 바꾼 파일을 `--config`로 준다. CI는 이렇게 줄인 자체 설정(300명, Retention 탐색 1회)으로 실행한다([smoke.yml](.github/workflows/smoke.yml)).
  1. `clv.final_model`과 `clv.gross_4w_final_model`을 `auto`로 둔다. 기본 설정이 고정한 두 모델은 학습 분할에 구매 고객이 20명 이상 있어야 학습되고, 수백 명에서는 CLV가 멈춘다.
  2. `simulator.customers`, `monitor.customers`, `optimize.customers`를 줄인다.
  3. `optimize.budget_per_customer`(와 적었다면 `optimize.budget`)를 지운다. `all`은 다섯 단계를 마치고 `optimize`를 실행하지 않았다고 한 줄로 알린다.
  4. `retention`의 `trials`, `iterations`, `epochs`, `bootstrap_repeats`를 낮추고 `ablation: false`로 둔다.

  `optimize`까지 확인하려면 1과 3은 하지 않고 세 고객 수를 2,000명 이상으로 둔다. 300명에서는 CLV가 4주 구매액 모델을 학습하지 못해 `optimize`가 할 일을 알려 주고 멈춘다. 2,000명은 이 구성으로 `optimize`까지 끝나는 것을 확인한 크기다.
- `train`, `uplift`, `clv`는 `data`의 데이터가 있어야 한다. `simulate`로 만들거나 이미 있는 데이터의 위치를 `data`에 적는다. `train`과 `monitor`는 설정 파일에 `retention` 섹션, `clv`는 `clv` 섹션이 있어야 한다.
- `monitor`는 `train`이 만든 Retention 모델을, 학습에 쓰지 않은 새 실행(`monitor` 섹션: seed 43, 10,000명)으로 평가한다. `monitor.seed`는 학습 데이터의 생성 seed와 달라야 한다. 같은 실행에서 데이터를 만들면 `simulator.seed`와, 아니면 `data.dataset_dir`의 `raw.manifest.json`에 적힌 seed와 비교한다.
- 이미 결과가 있으면 아무것도 실행하지 않고 멈춘다. `--resume`을 붙이면 끝난 단계는 건너뛰고, 끝나지 않은 단계부터 뒤 단계까지 다시 만든다. 중간에 멈춘 `all`을 이어서 할 때 쓴다. 끝나지 않은 첫 단계에서도 끝난 데이터셋과 피처, 학습이 끝난 Retention 작업 폴더(`run_status.json`이 `complete`)는 그대로 둔다. 데이터셋만 있으면 `validate`와 `features`부터, Retention 학습이 끝났으면 복사만 한다. Uplift, CLV, Retention 평가는 마지막 파일을 끝까지 썼는지 파일로 알 수 없어 다시 만든다.
- `--overwrite`를 붙이면 그 모드의 이전 결과(모듈의 작업 폴더, `models/<모듈>/`, `results/`의 해당 파일)를 지우고 다시 만든다. 이전 결과로 보이지 않는 폴더, 링크, 소스 코드나 `.git`이 있는 폴더는 지우지 않는다. 폴더 자체를 지울 수 없는 마운트 지점(Docker의 bind mount)은 안만 비우고 그대로 쓴다. 이전 결과를 남기려면 설정의 경로를 바꾼다.
- 단계가 끝날 때마다 그 단계를 무엇으로 만들었는지 `results/pipeline_state.json`에 적는다. `simulate`는 `simulator` 설정, `train`, `uplift`, `clv`는 학습 데이터(`raw.manifest.json`의 `database_sha256`)와 `data`, 자기 섹션, `monitor`는 `monitor` 설정, seed와 고객 수를 뺀 `simulator` 설정, 평가한 Retention 모델 버전이다. `optimize`는 예산을 뺀 `optimize` 설정, `simulator`의 `config`, `mode`, `weeks`, 실제로 쓴 예산(설정이나 `--budget`), 세 모델의 버전(Retention 모델 버전, Uplift `hlearner.pkl`의 SHA-256, CLV 모델 버전)이다. `--resume`은 끝난 단계의 이 값이 지금과 다르면 그 단계를 다시 만들지 않고, 아무것도 실행하기 전에 바뀐 단계와 항목(simulator 설정, 학습 데이터 등)을 보여 주고 멈춘다. 그 모드를 `--overwrite`로 다시 만들거나 설정을 되돌린다. 기록이 없는 결과(이 파일이 생기기 전의 결과, 직접 넣은 데이터, 따로 학습한 Retention 결과)는 그대로 쓴다.
- `main.py`가 쓰는 폴더(`data`, `monitor`, `optimize`의 폴더, `retention.output_dir`, `uplift.output_dir`, `outputs`의 두 폴더)는 서로 같거나 한 폴더가 다른 폴더 안에 있으면 안 되고, 저장소 루트나 소스 폴더(`src`, `config`, 모듈 폴더 등)와 그 상위 폴더도 안 된다. `retention.output_dir`와 `monitor.output_dir`는 `retention/` 안이어야 한다. 설정을 읽을 때 확인한다.
- Retention 학습이 중간에 멈추면 잠금 파일 `<retention.output_dir>.lock`이 남는다. 이 파일이 있으면 `train`은 실행하지 않고 멈춘다. 다른 학습이 실행 중이 아니면 이 파일을 지운다.
- 모델 폴더의 이름은 모듈이 자기 결과에 적은 모델 버전이다. `models/`와 `results/`에는 마지막 실행의 결과만 있다.
- `--dry-run`은 설정만 검사하고(폴더 배치, 모드에 필요한 섹션, monitor와 optimize의 seed, optimize의 예산) 실행할 명령과 결과 위치를 보여 준다. weekly-plan 명령의 선언 SHA-256은 실행할 때 정해지므로 `<모델 선언의 SHA-256>`으로 보인다. 입력 데이터가 있는지, 이미 결과가 있는지는 확인하지 않는다. 모듈 명령이 실패하면 그 명령을 보여 주고 멈춘다.
- 종료 코드는 0 완료, 1 `main.py`가 멈춤(설정 오류, 이미 있는 결과, 없는 입력, 설정이 바뀐 결과, `optimize`에 쓸 수 없는 모델), 2 명령행 사용 오류(`--resume`과 `--overwrite`를 함께 준 경우, `optimize`와 `all`이 아닌 모드에 준 `--budget` 등)다. 모듈 명령이 실패하면 그 명령의 종료 코드로 끝난다. weekly-plan이 계획을 보류하면 그 종료 코드 2로 끝난다.
- 모듈의 명령은 지금처럼 따로 실행해도 된다. `main.py`는 같은 명령을 `PYTHONPATH`(`simulator/src`와 저장소 루트)를 맞춰 실행하고 파일을 복사하므로 결과가 같다. 모듈은 자기 작업 폴더(`retention.output_dir`, `monitor.output_dir`, `uplift.output_dir`, `results/clv`, `results/strategy`)에 쓴다.
- `data/`, `models/`, `results/`는 Git에 올리지 않는다.

#### 최종 전략 계획(`optimize`)

`optimize`는 이 실행이 학습한 세 모델로 [최종 전략](final_strategy/readme.md)의 주간 계획 명령 `python -m final_strategy weekly-plan`을 실행한다([인계 문서](final_strategy/weekly_plan_handoff.md)). 공식 모델과 공식 자료로 하는 실행(`weekly-v2`)과는 다른 명령이다.

- 계획 코호트: 학습과 monitor에 쓰지 않은 고객을 새로 만든다(`optimize` 섹션: seed 49, 10,000명, 고객 ID 접두어 `PLAN`, 2026-01-05 서울 0시 시작, 104주, 쿠폰 미발송). seed 49는 Retention의 기존 대표 모델이 학습과 독립 평가에 쓴 seed(42~48, [retention/readme.md](retention/readme.md))를 피한 값이다. 나머지 생성 조건은 `simulator`와 같다. 시뮬레이터는 시작 시각을 설정 파일에서만 읽으므로 `simulator.config`의 사본(`results/strategy/planning_simulator.yaml`)에 시작 시각만 바꿔 쓴다. 계획 기준 시점은 시작의 52주 뒤(기본 2027-01-04)다. 이 시점이 학습 데이터의 관측 종료 시각(기본 설정으로 2025-12-29)이나 최종 전략의 비용 동결 시각(2025-12-29)보다 앞서면 멈춘다. `optimize.seed`는 학습 데이터의 seed, `monitor.seed`, 이미 있는 monitor 데이터의 seed와 달라야 한다.
- 계획 코호트 크기: 기본 10,000명이다. weekly-plan은 코호트 전체를 MILP 하나로 풀고, 예산 시나리오마다 120초 제한(`final_strategy/weekly_v2.py`의 `SOLVER`) 안에 최적임을 증명하지 못하면 계획을 보류한다(상태 `limit_feasible`이나 `limit_no_incumbent`, `accepted_for_planning: false`, 종료 코드 2). [최종 전략](final_strategy/readme.md)이 확인한 크기가 10,000명이고(MILP 11~20초), 그보다 큰 코호트는 확인하지 않아 제한 안에 끝나지 않을 수 있다. 이 이유로 보류되면 `main.py`가 알려 준다. 그때는 `optimize.customers`를 줄이고 `python src/main.py --mode optimize --overwrite`로 다시 만든다.
- 예산: 기본은 고객 1명당 예산 `optimize.budget_per_customer: "27.60238"`(최종 전략이 Weekly V2에서 확인한 값)에 계획 코호트 고객 수를 곱한 총예산이다. 10,000명이면 276023.8, 2,000명이면 55204.76이고, 고객 수에 비례한다. 총예산을 직접 정하려면 설정의 `optimize.budget`(주석 처리된 줄)이나 `--budget`을 쓴다. 우선순위는 `--budget` > `optimize.budget` > `budget_per_customer` x `customers`이고, 실행할 때 쓴 총예산과 출처를 한 줄로 보여 준다. 금액은 시뮬레이터 금액의 최소 단위(minor, 단위 0.01, 통화 `SOURCE_UNSPECIFIED`)라 `--budget 50000000`은 표시 단위로 500,000이다. `planning.json`에는 반올림 없이 지수 표기 없는 십진수 문자열로 넘긴다(`5e7`은 `50000000`). weekly-plan은 예산의 45%를 예비분으로 남기고(최종 전략 코드의 고정값) 나머지 계획 한도 안에서 발송 고객을 고른다.
- 모델: `models/`에 내보낸 Retention 번들(`bundle.joblib`), Uplift H-learner(`hlearner.pkl`), CLV 폴더를 쓴다. 아무것도 만들기 전에 세 모델이 있는지, CLV에 4주 구매액 모델이 학습됐는지(`model_card.json`의 `gross_4w.status: trained`), CLV의 학습 모집단이 `control_no_coupon`인지, 모델 카드가 적은 파일이 모두 있는지 확인하고, 아니면 할 일을 알려 주고 멈춘다.
- 모델 선언: `src/model_versions.py`가 인계 문서의 방법(새 프로세스에서 Retention 번들을 먼저 읽고, 계획 코호트로 Uplift 공개 API를 부른다)으로 Retention과 Uplift의 버전을 읽는다. `main.py`는 그 버전과 모델 파일의 SHA-256으로 모델 선언(`results/strategy/model_declaration.json`)을, 계획 코호트와 예산으로 `planning.json`을 쓰고, 선언의 SHA-256을 weekly-plan에 넘긴다. 보호 코호트(계획 고객과 겹치면 안 되는 고객)는 학습 데이터와, 있으면 monitor 데이터다. 정책과 비용 모형은 저장소에 고정된 파일(`final_strategy/artifacts/`)을 쓴다.
- 이 SHA-256은 계획이 어떤 모델 파일을 썼는지 기록할 뿐, 독립된 승인이 아니다. 같은 `main.py`가 자기가 학습한 모델로 선언을 쓰고 그 값을 스스로 넘기기 때문이다. 선언을 따로 검토해 승인한 SHA-256으로 계획해야 하면 `python -m final_strategy weekly-plan`을 직접 실행한다(인계 문서의 절차).
- weekly-plan이 계획을 승인하면(`budget_summary.json`의 `accepted_for_planning: true`) 위 표의 파일을 `results/`에 복사하고 계획을 한 줄로 요약한 뒤, 모델 선언은 이 실행이 쓴 것이라 독립된 승인이 아니고 계획이 발송을 승인하지 않는다는 줄을 출력한다. 보류하면 종료 코드 2로 끝나고 결과는 `results/strategy/weekly_plan/`에만 남는다. 어느 쪽이든 실제 발송을 승인하지는 않는다(`dispatch_authorized: false`).
- 고객 수를 줄인 실행의 계획(발송 고객, 예상 비용, 예상 ROI)은 단계가 이어지는지 확인한 결과이고 전략 결과가 아니다.
- `--resume`은 승인된 계획이 있으면 건너뛰고, 계획이 없으면 끝난 계획 코호트(데이터셋, 피처)를 그대로 쓴다. 기록한 값(위의 `pipeline_state.json` 항목)이 바뀌었으면 아무것도 바꾸지 않고 멈춘다. 예산은 두 예산 항목이나 `--budget` 중 무엇을 바꿔도 "예산(총액)"으로, `optimize.customers`를 바꾸면 계획 코호트와 총예산이 함께 바뀌어 둘 다 알린다. 예산만 바꿔 다시 계획하려면 `results/strategy/weekly_plan/`을 지우고 `python src/main.py --mode optimize --resume --budget <예산>`을 실행한다. 계획 코호트는 그대로 쓰고 모델 버전 읽기와 계획만 다시 한다. `--overwrite`는 계획 코호트부터 다시 만든다.

### Docker

Docker와 Docker Compose가 있으면 [설치](#설치) 없이 저장소 루트에서 한 명령으로 `python src/main.py --mode all`을 실행한다. 기본 설정에는 고객 1명당 예산(`optimize.budget_per_customer`)이 있어 마지막 단계로 `optimize`까지 실행한다.

```bash
docker-compose up        # Compose v2: docker compose up
```

- 이미지는 [Dockerfile](Dockerfile)로 만든다. Python 3.12.3 이미지에 [설치](#설치)와 같은 명령으로 라이브러리를 설치하고, 시스템 패키지는 LightGBM이 쓰는 OpenMP 런타임(`libgomp1`)만 더한다. 이미지는 첫 실행에서 만든다. 코드를 바꾼 뒤에는 `docker-compose up --build`로 다시 만든다.
- [docker-compose.yml](docker-compose.yml)의 서비스는 `pipeline` 하나다. 컨테이너에서 `python src/main.py --mode all --resume`을 실행하고, 여섯 단계(예산 항목이 없으면 다섯 단계)가 끝나면 종료한다.
- 결과는 저장소 폴더에 남는다. `data/`, `models/`, `results/`와 모듈 작업 폴더 `retention/artifacts/`, `uplift/artifacts/`를 컨테이너에 연결하므로 파일 위치는 [실행](#실행)의 표와 같다. `optimize`가 쓰는 `data/plan/`, `results/strategy/`와 `results/`의 계획 파일도 이 안이다. `optimize`가 읽는 정책과 비용 모형(`final_strategy/artifacts/`의 Git이 추적하는 파일)은 이미지에 들어 있다.
- 설정은 저장소의 `config/config.yaml`을 읽기 전용으로 연결해 읽는다. 값을 바꿔도 이미지를 다시 만들지 않는다. 경로(`data`, `monitor`, `optimize`, `outputs`, `retention.output_dir`, `uplift.output_dir`)는 기본값으로 둔다. 연결한 폴더 밖을 가리키면 결과가 컨테이너에만 남는다.
- 기본 설정은 세 번의 데이터 생성(학습 20,000명, monitor 10,000명, 계획 10,000명)을 포함해 몇 시간이 걸린다. 데이터를 만드는 데만 4시간 가까이 걸린다고 어림한다([실행](#실행)). 연결만 확인하려면 [실행](#실행)의 목록대로 `config/config.yaml`을 바꾼다(CLV 두 값 `auto`, 세 고객 수 줄이기, `optimize.budget_per_customer` 지우기). CI의 `docker` 작업은 300명에 Retention 탐색 횟수도 줄여 실행하고, `optimize`는 실행하지 않는다.
- 다시 `docker-compose up`을 실행하면 끝난 단계는 건너뛰고(`[simulate] 이미 끝나 건너뛴다`) 끝나지 않은 단계부터 실행한다. 끝난 단계의 설정이나 학습 데이터가 바뀌었으면 실행하지 않고 바뀐 것을 알려 주며 멈춘다([실행](#실행)의 `--resume`). 고객 수나 모델 설정을 바꿔 다시 만들려면 `docker-compose run --rm pipeline python src/main.py --mode all --overwrite`를 실행하거나 아래처럼 결과를 지운다.
- 실행 중에 멈추면(Ctrl+C) Compose는 10초 뒤 컨테이너를 강제 종료한다. Retention 학습 중이었다면 잠금 파일 `retention/artifacts/simulator_run_001.lock`이 남고, 다음 실행은 이 파일을 알려 주며 멈춘다. 이 파일을 지우고 다시 실행한다.
- 컨테이너는 root로 실행된다. Linux에서는 위 폴더에 생긴 파일의 주인이 root이고, `data/`의 데이터와 Retention 작업 폴더는 root만 읽을 수 있다. 직접 열거나 지우려면 `sudo chown -R "$(id -u):$(id -g)" data models results retention/artifacts uplift/artifacts`로 주인을 바꾼다.
- `optimize`만 실행하려면(예: 예산 항목을 지운 설정으로 다섯 단계를 마친 뒤) `docker-compose run --rm pipeline python src/main.py --mode optimize --budget <총예산>`을 실행한다. 예산은 minor 단위다([최종 전략 계획](#최종-전략-계획optimize)). 이미 계획이 있으면 멈추므로, 다른 예산으로 다시 계획하려면 그 절의 방법대로 `results/strategy/weekly_plan/`을 지우고 `--resume`을 붙이거나 `--overwrite`를 붙인다.

처음부터 다시 만들려면 결과를 지우고 실행한다(Linux에서는 `sudo rm -rf ...`).

```bash
rm -rf data/dataset data/features data/monitor data/plan models results retention/artifacts uplift/artifacts
docker-compose up
```

#### 대시보드 추가

과제의 통합 대시보드(http://localhost:8501)는 아직 없다. 라이브러리(Streamlit, Dash, Gradio 중 하나)를 정하고 앱이 준비되면 대시보드 담당자가 아래 세 가지를 한다.

1. 라이브러리를 루트 [requirements.txt](requirements.txt)에 추가하고, 깨끗한 가상환경에 설치해 확인한 버전을 [requirements-lock.txt](requirements-lock.txt)에 적는다([규칙](#규칙)). 이미지는 이 두 파일로만 설치하므로 Dockerfile은 바꾸지 않는다.
2. 앱을 `dashboard/`에 둔다. 앱은 `results/`(필요하면 `models/`)의 파일을 읽는다. 컨테이너는 저장소 루트(`/app`)에서 실행하므로 경로는 `results/uplift_predictions.csv`처럼 루트 기준으로 쓴다.
3. 아래 블록 중 하나를 `docker-compose.yml`의 `services:` 아래에 `pipeline`과 같은 들여쓰기로 붙인다. 블록의 서비스는 파이프라인과 같은 Dockerfile로 만든 이미지(`build: .`, 설치 단계는 빌드 캐시를 쓴다)로 실행하고, `pipeline`이 성공해 끝난 뒤 시작하며, `results/`를 읽기 전용으로 연결하고, 8501 포트를 연다. `docker-compose up` 한 번으로 파이프라인을 마친 뒤 대시보드가 뜬다.

아래 블록은 각 라이브러리 문서의 실행 방법을 옮긴 예시이고, 이 저장소에서 실행해 보지 않았다. 앱 파일 이름 `dashboard/app.py`는 예로 든 것이다. 컨테이너 밖에서 접속하려면 서버가 `0.0.0.0`에서 받아야 해서 주소를 함께 준다. `models/`가 필요하면 `volumes`에 `- ./models:/app/models:ro`를 더한다.

Streamlit:

```yaml
  dashboard:
    build: .
    command: ["streamlit", "run", "dashboard/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
    ports:
      - "8501:8501"
    volumes:
      - ./results:/app/results:ro
    depends_on:
      pipeline:
        condition: service_completed_successfully
```

Dash: 앱은 `app.run()`으로 서버를 시작한다. 주소와 포트를 인자로 주지 않으면 환경 변수 `HOST`, `PORT`를 읽는다.

```yaml
  dashboard:
    build: .
    command: ["python", "dashboard/app.py"]
    environment:
      HOST: "0.0.0.0"
      PORT: "8501"
    ports:
      - "8501:8501"
    volumes:
      - ./results:/app/results:ro
    depends_on:
      pipeline:
        condition: service_completed_successfully
```

Gradio: 앱은 `demo.launch()`로 서버를 시작한다. 주소와 포트를 인자로 주지 않으면 환경 변수 `GRADIO_SERVER_NAME`, `GRADIO_SERVER_PORT`를 읽는다.

```yaml
  dashboard:
    build: .
    command: ["python", "dashboard/app.py"]
    environment:
      GRADIO_SERVER_NAME: "0.0.0.0"
      GRADIO_SERVER_PORT: "8501"
    ports:
      - "8501:8501"
    volumes:
      - ./results:/app/results:ro
    depends_on:
      pipeline:
        condition: service_completed_successfully
```

### 시뮬레이터

시뮬레이터 코드·설정·테스트는 [simulator/](simulator/README.md)에서 관리한다.
기존 `simulator_etc/`의 실행 코드는 이 디렉터리로 통합했다.

위 설치에 시뮬레이터 패키지가 들어 있다.

```bash
cd simulator
PYTHONPATH=src python -m pytest -q
```

### 주 단위 모델 연결

기본 생성은 104주(기준 시점 이전 52주 + 이후 52주)다. 최소 고객 이력은
13주이며, 최근 방문·쿠폰 유효기간·Uplift 결과는 4주다. 최근 특징은
4/8/13주로 집계하고 CLV는 과거 13주에서 미래 52주를 예측한다.
`--months`를 명시한 기존 월간 생성은 해당 manifest의 기간을 유지한다.

- [시뮬레이터](simulator/README.md): `auto`는 기존 1:1 무작위 배정,
  `none`은 미발송, `assign`은 고객 ID·인원·비율 지정이다. 데이터 생성 모드는
  t0에 한 번 발송하며 주간 RL 정책과 구별한다.
- [Uplift](uplift/readme.md): 4주 구매확률 `p0`, `p1`과 `p1-p0`를 제공한다.
- [Retention](retention/readme.md): 같은 고객·스냅샷의 4주 미방문 확률을 제공한다.
- [CLV](clv/readme.md): 미발송 학습 모집단과 52주 예측 범위를 확인한다.
- [최종 전략](final_strategy/readme.md): 모델별 예측 시점·결과 기간·금액 단위를
  검증한 뒤 고객 10필드, 6세그먼트 요약, 예산별 분석과 그래프를 생성한다.

확률 예측은 실제 모델 출력을 연결한다. 금액 예측이나 무작위 실험의 관측 결과가
없으면 예상 이득·ROI·전략 평가를 계산할 수 없는 사유를 기록한다.
원자료와 원천별 학습 모형, 생성 산출물은 로컬에 보관한다.

[설치](#설치)를 마친 환경에서 저장소 루트의 전체 계약 검사를 실행한다.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=simulator:simulator/src:simulator/tests:. \
  python -m pytest -q --import-mode=importlib \
  tests simulator/tests clv/tests retention/tests uplift/tests final_strategy/tests
```

macOS에서는 트리 모델과 신경망을 함께 검증한 PyTorch 2.8.0을 사용한다.
루트 requirements.txt와 requirements-lock.txt에 이 버전을 반영했고, 학습기는 호출자의
1스레드 제한을 유지한다. 원천별 로컬 학습 파일이 없는 기존 검사는 사유를 표시한다.
