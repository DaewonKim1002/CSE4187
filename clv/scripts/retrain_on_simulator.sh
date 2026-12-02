#!/usr/bin/env bash
# 시뮬레이터가 바뀌면 같은 조건(population.yaml, 20,000명, 104주, 쿠폰 없음)으로 seed 42(학습)·43(평가) 데이터를
# 다시 만들고, CLV 확장 피처(38개) 번들과 기본 17개 비교 번들을 새 경로에 학습·평가한 뒤, 확장 번들을
# clv/artifacts/population-104w-n20000-seed42-none-<시뮬레이터 커밋>에 후보 번들로 패키징한다
# (clv/scripts/package_bundle.py). 기존 번들과 전달 번들(HANDOFF_BUNDLE)은 바꾸지 않는다.
#
# 사용: clv/scripts/retrain_on_simulator.sh <시뮬레이터 checkout의 simulator 디렉터리> <출력 루트>
#   예: clv/scripts/retrain_on_simulator.sh ../CSE4187-sim/simulator results/retrain
#   PYTHON 환경 변수로 인터프리터를 바꿀 수 있다(기본 python). PACKAGE=0이면 패키징을 건너뛴다.
#   끝난 단계는 건너뛴다(이어 달리기). 데이터 생성이 오래 걸리므로(5bbc3f3에서 두 seed 동시 실행에 4시간 40분쯤) tmux 안에서 실행한다.
set -euo pipefail
[ $# -eq 2 ] || { sed -n '2,10p' "$0"; exit 2; }
py=$(command -v "${PYTHON:-python}") || { echo "python not found: ${PYTHON:-python}" >&2; exit 2; }
case $py in /*) ;; *) py=$(cd "$(dirname "$py")" && pwd)/$(basename "$py") ;; esac  # 아래에서 cd해도 쓰도록 절대 경로
sim=$(cd "$1" && pwd)
repo=$(cd "$(dirname "$0")/../.." && pwd)
mkdir -p "$2"; root=$(cd "$2" && pwd)
rev=$(git -C "$sim" rev-parse --short HEAD)
commit=$(git -C "$sim" rev-parse HEAD)
# 추적 파일에 커밋하지 않은 수정이 있으면 출처에 표시한다(그 커밋의 코드와 다를 수 있음).
[ -z "$(git -C "$sim" status --porcelain --untracked-files=no)" ] || commit=$commit-dirty
data=$root/simulator-$rev
out=$root/clv-$rev
artifact=$repo/clv/artifacts/population-104w-n20000-seed42-none-$rev
log() { echo "[$(date -Is)] $*"; }
# $1이 있고 나머지 파일보다 새로우면 참(번들이나 평가 데이터를 다시 만들면 그 평가·비교 결과도 다시 만든다).
fresh() { local file=$1; shift; [ -f "$file" ] || return 1; for dep; do [ "$file" -nt "$dep" ] || return 1; done; }

# 같은 이름으로 패키징된 번들이 이번 학습 결과와 다르면 몇 시간짜리 생성을 시작하기 전에 멈춘다.
if [ "${PACKAGE:-1}" != 0 ] && [ -d "$artifact" ] \
   && ! cmp -s "$out/bundle-extended/model_card.json" "$artifact/model_card.json"; then
  log "$artifact already holds another bundle; remove it yourself or run with PACKAGE=0"; exit 1
fi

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
# 한쪽이 실패해도 다른 쪽이 끝날 때까지 기다린다(남은 생성이 다음 실행과 겹치지 않게).
failed=0
wait "$first" || failed=1
wait "$second" || failed=1
[ "$failed" = 0 ] || { log "data generation failed"; exit 1; }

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
  if ! fresh "$out/evaluate_${set}_seed43.json" "$bundle/model_card.json" "$holdout/features/manifest.json"; then
    log "evaluate $set on seed 43 (cutoff $cutoff)"
    "$py" -m clv evaluate --weekly "$holdout/features" --ledger "$holdout/dataset" --model-dir "$bundle" \
      --cutoff "$cutoff" --population all --output "$out/evaluate_${set}_seed43.json" > /dev/null
  fi
done
if ! fresh "$out/compare_base_vs_extended_seed43.json" "$out/evaluate_extended_seed43.json" \
     "$out/evaluate_base_seed43.json"; then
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
if [ "${PACKAGE:-1}" = 0 ]; then
  log "PACKAGE=0: skip packaging"
elif [ -d "$artifact" ]; then
  log "already packaged: $artifact"  # 같은 번들임은 시작할 때 확인했다
else
  log "package bundle-extended -> $artifact"
  "$py" -m clv.scripts.package_bundle "$out/bundle-extended" "$artifact" \
    --simulator-commit "$commit" --data "학습=$train" --data "평가=$holdout" \
    --holdout-eval "$out/evaluate_extended_seed43.json" --base-eval "$out/evaluate_base_seed43.json" \
    --compare "$out/compare_base_vs_extended_seed43.json" > /dev/null
fi
log "done"
