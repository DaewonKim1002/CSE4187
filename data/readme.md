시뮬레이터로 생성된 공통 데이터. `python src/main.py --mode simulate`가 아래 두 폴더를 만든다.

- `dataset/`: `python -m cli v4 generate ... --output data/dataset`의 출력(`raw.sqlite`, `raw.manifest.json` 등)
- `features/`: `python -m cli v4 features --data data/dataset --output data/features`의 출력

- `monitor/`: `python src/main.py --mode monitor`가 만드는 독립 실행(`dataset/`, `features/`)
- `plan/`: `python src/main.py --mode optimize`가 만드는 계획 코호트(`dataset/`, `features/`). 학습과 monitor에 쓰지 않은 seed, 고객 ID 접두어 `PLAN`, 쿠폰 미발송으로 만든다

위 폴더는 [config/config.yaml](../config/config.yaml)의 `data`, `monitor`, `optimize` 기본 경로이고 Git에 올리지 않는다.
