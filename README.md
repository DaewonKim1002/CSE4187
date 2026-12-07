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
- GPU가 없는 Linux에서는 명령 끝에 `--extra-index-url https://download.pytorch.org/whl/cpu`를 붙이면 PyTorch를 CPU 버전으로 받아 설치가 가볍다. CI도 이렇게 설치한다.
- 최종 전략의 선택적 HiGHS backend만 [final_strategy/requirements-highspy.txt](final_strategy/requirements-highspy.txt)로 따로 설치한다.

### 설정

Uplift, Retention, CLV의 설정은 [config/config.yaml](config/config.yaml) 한 파일에 있다. 시뮬레이터로 만든 데이터 위치(`data`)를 한 번 적으면 세 모듈이 같은 데이터를 읽는다.

```bash
python -m uplift.train    --config config/config.yaml
python -m retention train --config config/config.yaml
python -m clv run         --config config/config.yaml
```

- 명령행 인자를 주면 파일의 값보다 우선한다. 파일 안의 경로는 저장소 루트 기준이다.
- 섹션별 항목, 그리고 시뮬레이터와 최종 전략의 설정 위치는 [config/readme.md](config/readme.md)에 있다.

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
  simulator/tests clv/tests retention/tests uplift/tests final_strategy/tests
```

macOS에서는 트리 모델과 신경망을 함께 검증한 PyTorch 2.8.0을 사용한다.
루트 requirements.txt와 requirements-lock.txt에 이 버전을 반영했고, 학습기는 호출자의
1스레드 제한을 유지한다. 원천별 로컬 학습 파일이 없는 기존 검사는 사유를 표시한다.
