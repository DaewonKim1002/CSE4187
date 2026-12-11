"""계획 모델 선언에 적을 Retention과 Uplift의 버전을 읽는다. src/main.py --mode optimize가 저장소 루트에서 실행한다.

    python src/model_versions.py --retention-bundle <bundle.joblib> --uplift-model <hlearner.pkl> \\
        --features <계획 피처 폴더> --ledger <계획 데이터셋 폴더> --output <model_versions.json>

Uplift의 버전은 공개 API(uplift.api.predict_for_strategy)에 모델 파일의 SHA-256을 주고 읽는다. 그러면 버전이 그 파일의
SHA-256 앞 16자리로 정해져, 같은 파일이면 어느 프로세스에서 읽어도 같다. weekly-plan도 선언에 적힌 같은 SHA-256을
API에 주므로 두 값이 일치한다(final_strategy/weekly_plan_handoff.md). 학습에 쓰지 않은 계획 코호트로 한 번 부른다.
Retention의 버전과 정책 조건은 weekly-plan이 확인하는 번들의 값(model_version, config.policy_condition)을 그대로 적는다.
"""
import argparse
import hashlib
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

    bundle = joblib.load(args.retention_bundle)
    from uplift.api import predict_for_strategy

    uplift_sha256 = hashlib.sha256(args.uplift_model.read_bytes()).hexdigest()
    prediction = predict_for_strategy(args.uplift_model, args.features, ledger=args.ledger,
                                      allow_training_customers=False, model_file_sha256=uplift_sha256)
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
