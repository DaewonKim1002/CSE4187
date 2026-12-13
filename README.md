# KIT! Keep IN Touch — 리텐션 쿠폰 전략

이커머스 고객 가운데 **누구에게 쿠폰을 보내야 예산 대비 효과가 가장 큰지** 정하는 프로젝트다.

실제 쇼핑·쿠폰 데이터로 고객 시뮬레이터를 만들고, 세 모델을 학습한다.
- Retention: 이탈 위험
- Uplift: 쿠폰 반응
- CLV: 고객 가치

세 모델의 예측으로 예산 안에서 발송 고객을 고르고, 그 결과를 시뮬레이터에서 실험해 평가한다.

## 전체 파이프라인

![전체 파이프라인](dashboard/presentation/ProjectPipeline_abstract.png)

1. **데이터**
   - REES46 이커머스 로그: 조회 · 장바구니 · 구매
   - Tianchi 쿠폰 데이터: 쿠폰 수령 · 사용
   - Amazon Review: 리뷰
2. **시뮬레이터**
   - 학습용: 쿠폰을 무작위로 배정, 20,000명 · 104주
   - 실시간 반응용: 전략이 고른 고객에게 쿠폰을 보내고 반응을 돌려줌
3. **고객별 행동 log → Feature Store**
   - 고객 Lifecycle(가입 → 재방문 판정 → 방문 → 구매)을 4주 단위로 기록
   - 4 · 8 · 13주 피처로 집계
4. **모델**
   - [Retention](retention/readme.md): 4주 미방문 확률
   - [Uplift](uplift/readme.md): 쿠폰에 따른 4주 구매 확률 변화
   - [CLV](clv/readme.md): 4주 · 52주 예상 결제액
5. **[최종 전략](final_strategy/readme.md)**
   - 고객 세그먼테이션과 마케팅 비용 예측
   - 예산 최적화(Greedy · MILP)와 예산별 What-if
   - 평가 고객 50,000명에게 5개 전략을 실험해 비교
6. **[대시보드](dashboard/readme.md)**: 실험 결과를 Streamlit으로 보여 줌

더 보기:
- [세부 파이프라인과 시뮬레이터 EDA](docs/pipeline.md): 시뮬레이터 구조, 고객 Lifecycle, 최종 전략, 실제 고객과의 분포 비교
- [개발 문서 목록](docs/readme.md)

## 빠른 시작

Python 3.12가 필요하다.

```bash
python -m venv .venv
. .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt -c requirements-lock.txt

python src/main.py --mode all  # 데이터 생성 → 모델 3개 학습 → 모니터링 → 예산 계획
```

기본 설정(학습 고객 20,000명)은 **몇 시간** 걸린다. 빨리 확인하려면 [작게 실행하기](docs/run_guide.md#작게-실행하기)를 본다. 결과는 `results/`, 모델은 `models/`에 모인다.

Docker가 있으면 설치 없이 `docker-compose up` 한 줄로 실행한다([Docker](docs/run_guide.md#docker)).

### 설치

모든 모듈이 위의 환경 하나를 쓰고, CI도 같은 명령으로 설치한다. 라이브러리는 [requirements.txt](requirements.txt)에, 확인한 버전은 [requirements-lock.txt](requirements-lock.txt)에 있다.

### 단계별 실행

| 모드 | 하는 일 | 주요 결과 |
| --- | --- | --- |
| `simulate` | 시뮬레이터 데이터 생성, 검증, 피처 | `data/dataset/`, `data/features/` |
| `train` | Retention 학습 | `results/retention_metrics.json`, `results/shap_summary.png` |
| `uplift` | Uplift 학습과 4분면 분류 | `results/uplift_predictions.csv` |
| `clv` | CLV 학습, 평가, 예측 | `results/clv_predictions.csv` |
| `monitor` | 학습에 쓰지 않은 데이터로 Retention 평가, 분포 변화 점검 | `results/monitoring_report.json` |
| `optimize` | 세 모델로 예산 계획 | `results/segments_6plus.csv`, `results/strategy_budget_summary.json` |

```bash
python src/main.py --mode simulate   # 모드 하나만 실행
```

- 이미 결과가 있으면 멈춘다. 이어서 하려면 `--resume`, 새로 만들려면 `--overwrite`를 붙인다.
- 설정은 [config/config.yaml](config/config.yaml) 한 파일에 있다.
- 옵션, 결과 파일 전체, 예산 계획의 동작은 [실행 가이드](docs/run_guide.md)에 있다.

### 대시보드

최종 전략 실험 결과(Release [`final-strategy-datasets-v1`](https://github.com/DaewonKim1002/CSE4187/releases/tag/final-strategy-datasets-v1))를 받아 http://localhost:8501 에 띄운다.

```bash
docker compose up dashboard
# 또는
python src/dashboard_data.py
streamlit run dashboard/app.py --theme.base=light --theme.primaryColor=#3ecf8e
```

### 테스트

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=simulator:simulator/src:simulator/tests:. \
  python -m pytest -q --import-mode=importlib \
  tests simulator/tests clv/tests retention/tests uplift/tests final_strategy/tests
```

## 저장소 구조

| 폴더 | 내용 |
| --- | --- |
| [simulator/](simulator/README.md) | 고객 시뮬레이터 |
| [retention/](retention/readme.md) · [uplift/](uplift/readme.md) · [clv/](clv/readme.md) | 세 모델 |
| [final_strategy/](final_strategy/readme.md) | 세그먼트, 비용, 예산 최적화, 전략 실험 |
| [dashboard/](dashboard/readme.md) | Streamlit 대시보드와 발표 자료 |
| [src/main.py](src/main.py) | 전체 파이프라인 진입점 |
| [config/](config/readme.md) | 실행 설정 |
| [docs/](docs/readme.md) | 설계·실험 문서 |

## 개발 규칙

- 기능은 `feat/기능명`, 수정은 `fix/기능명` 브랜치에서 개발한다. 충돌이 없으면 main에 병합하고, 충돌이 나면 카톡방에 알린다.
- 되도록 자기 모듈 폴더에서 작업한다. `docs`, `common`은 필요하면 추가한다.
- 라이브러리는 루트 `requirements.txt`에만 추가하고, 확인한 버전을 `requirements-lock.txt`에 적는다.
- 설정값(경로, 하이퍼파라미터, 임계값)은 `config/config.yaml`의 자기 섹션에만 추가한다.
