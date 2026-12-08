"""계획 모델 선언에 적을 Retention과 Uplift의 버전을 읽는다. src/main.py --mode optimize가 저장소 루트에서 실행한다.

    python src/model_versions.py --retention-bundle <bundle.joblib> --uplift-model <hlearner.pkl> \\
        --features <계획 피처 폴더> --ledger <계획 데이터셋 폴더> --output <model_versions.json>

Uplift의 버전은 공개 API(uplift.api.predict_for_strategy)가 모델을 다시 직렬화해 계산하므로, 같은 파일이라도 한
프로세스에서 Retention 번들을 먼저 읽었는지에 따라 달라진다. weekly-plan은 Retention 번들을 읽은 뒤 Uplift 모델을
읽는다. 그래서 final_strategy/weekly_plan_handoff.md의 방법대로 새 프로세스에서 Retention 번들을 먼저 읽고, Uplift
모델은 미리 읽지 않은 채 학습에 쓰지 않은 계획 코호트로 공개 API를 한 번 부른다.
Retention의 버전과 정책 조건은 weekly-plan이 확인하는 번들의 값(model_version, config.policy_condition)을 그대로 적는다.
"""
import argparse
import json
from pathlib import Path


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(prog="python src/model_versions.py", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--retention-bundle", type=Path, required=True)
    parser.add_argument("--uplift-model", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    import joblib

    bundle = joblib.load(args.retention_bundle)   # Uplift 모델보다 먼저 읽는다(위 설명)
    from uplift.api import predict_for_strategy

    prediction = predict_for_strategy(args.uplift_model, args.features, ledger=args.ledger,
                                      allow_training_customers=False)
    versions = {
        "retention": {"version": bundle["model_version"],
                      "policy_condition": bundle["config"].get("policy_condition", "observed_experiment_mix")},
        "uplift": {"version": prediction.metadata["model_version"], "model": prediction.producer_metadata["model"]},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(versions, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(versions, ensure_ascii=False))
    return versions


if __name__ == "__main__":
    main()
