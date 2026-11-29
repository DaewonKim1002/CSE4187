#!/usr/bin/env bash
# 시뮬레이터가 바뀌면 같은 조건(population.yaml, 20,000명, 104주, 쿠폰 없음)으로 seed 42(학습)·43(평가) 데이터를
# 다시 만들고, CLV 확장 피처(38개) 번들과 기본 17개 비교 번들을 새 경로에 학습·평가한다.
# 저장소의 기존 전달 번들(clv/artifacts)은 읽지도 바꾸지도 않는다.
#
# 사용: clv/scripts/retrain_on_simulator.sh <시뮬레이터 checkout의 simulator 디렉터리> <출력 루트>
#   예: clv/scripts/retrain_on_simulator.sh ../CSE4187-sim/simulator results/retrain
#   PYTHON 환경 변수로 인터프리터를 바꿀 수 있다(기본 python). 완료된 단계는 건너뛴다(이어 달리기).
#   데이터 생성에 시드당 30분 안팎이 걸리므로 tmux 안에서 실행한다.
set -euo pipefail
[ $# -eq 2 ] || { sed -n '2,9p' "$0"; exit 2; }
py=${PYTHON:-python}
sim=$(cd "$1" && pwd)
repo=$(cd "$(dirname "$0")/../.." && pwd)
mkdir -p "$2"; root=$(cd "$2" && pwd)
rev=$(git -C "$sim" rev-parse --short HEAD)
data=$root/simulator-$rev
out=$root/clv-$rev
log() { echo "[$(date -Is)] $*"; }

make_data() {
  local seed=$1 d=$data/population-104w-n20000-seed$1-none
  mkdir -p "$d"
  if [ ! -f "$d/dataset/manifest.json" ]; then
    rm -rf "$d/dataset"
    log "seed $seed generate"
    (cd "$sim" && PYTHONPATH=src "$py" -m cli v4 generate --config src/simulate/v4/config/population.yaml \
      --mode full --n-customers 20000 --weeks 104 --seed "$seed" --coupon-mode none --output "$d/dataset")
  fi
  if [ ! -f "$d/validate.json" ]; then
    (cd "$sim" && PYTHONPATH=src "$py" -m cli v4 validate --data "$d/dataset/raw.sqlite") > "$d/validate.json.tmp"
    mv "$d/validate.json.tmp" "$d/validate.json"
  fi
  grep -q '"valid": true' "$d/validate.json" || { log "seed $seed validation failed: $d/validate.json"; return 1; }
  if [ ! -f "$d/features/manifest.json" ]; then
    rm -rf "$d/features"
    (cd "$sim" && PYTHONPATH=src "$py" -m cli v4 features --data "$d/dataset" --output "$d/features") > /dev/null
  fi
  log "seed $seed data ready"
}

log "simulator $rev -> $root"
make_data 42 & first=$!
make_data 43 & second=$!
wait "$first"; wait "$second"

train=$data/population-104w-n20000-seed42-none
holdout=$data/population-104w-n20000-seed43-none
mkdir -p "$out"
cd "$repo"
for set in extended base; do
  bundle=$out/bundle-$set
  config=()
  [ "$set" = base ] && config=(--config clv/configs/base_features.json)
  if [ ! -f "$bundle/model_card.json" ]; then
    log "train $set"
    "$py" -m clv train --weekly "$train/features" --ledger "$train/dataset" --output "$bundle" --require-gross-4w \
      ${config[@]+"${config[@]}"} > "$out/train_$set.json"
  fi
  cutoff=$("$py" -c "import json, sys; print(json.load(open(sys.argv[1]))['reference_week'][:10])" "$bundle/registry.json")
  if [ ! -f "$out/evaluate_${set}_seed43.json" ]; then
    log "evaluate $set on seed 43 (cutoff $cutoff)"
    "$py" -m clv evaluate --weekly "$holdout/features" --ledger "$holdout/dataset" --model-dir "$bundle" \
      --cutoff "$cutoff" --population all --output "$out/evaluate_${set}_seed43.json" > /dev/null
  fi
done
if [ ! -f "$out/compare_base_vs_extended_seed43.json" ]; then
  log "compare base vs extended on seed 43"
  "$py" -m clv.scripts.compare_bundles "$holdout/features" "$holdout/dataset" "$cutoff" "$out/bundle-base" \
    "$out/bundle-extended" "$out/compare_base_vs_extended_seed43.json" > /dev/null
fi
"$py" - "$out" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
for name in ("extended", "base"):
    registry = json.loads((out / f"bundle-{name}" / "registry.json").read_text())
    report = json.loads((out / f"evaluate_{name}_seed43.json").read_text())
    final = registry["final_model"]
    metrics = report["models"][final]
    gross = registry.get("gross_4w") or {}
    print(f"{name:8s} predictors {len(registry['predictors'])} skipped {registry['skipped_feature_groups']} "
          f"final {final}: seed43 RMSE {metrics['rmse']:.1f} MAE {metrics['mae']:.1f} Spearman {metrics.get('spearman')}"
          f" | 4w default {gross.get('model')}")
print("details:", out)
PY
log "done"
