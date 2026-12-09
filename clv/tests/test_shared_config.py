"""공용 설정 파일(config/config.yaml)의 clv·data 섹션 읽기, 기존 설정 파일 호환, 명령행 우선순위."""
import json
from pathlib import Path

import pytest
import yaml

from clv import pipeline
from clv.cli import main
from clv.config import CLVConfig, load_config, load_data_paths

ROOT = Path(__file__).resolve().parents[2]
SHARED = ROOT / "config" / "config.yaml"


def _same(left: CLVConfig, right: CLVConfig) -> bool:
    # registry.json에 적히는 모양(1과 1.0 구분)까지 같은지 본다.
    return json.dumps(left.to_dict(), sort_keys=True) == json.dumps(right.to_dict(), sort_keys=True)


# 공용 설정이 코드 기본값(auto) 대신 고정한 모델. 최종 전략의 계획이 쓰는 계열이다(config/readme.md).
PINNED_MODELS = {"final_model": "xgboost_two_part", "gross_4w_final_model": "xgboost_gross_4w"}


def test_repository_config_lists_every_setting_at_the_code_default_except_the_pinned_models():
    section = yaml.safe_load(SHARED.read_text(encoding="utf-8"))["clv"]
    assert set(section) == set(CLVConfig.__dataclass_fields__)
    assert {key: section[key] for key in PINNED_MODELS} == PINNED_MODELS
    assert _same(load_config(SHARED), CLVConfig(**PINNED_MODELS))
    # 두 항목을 auto로 되돌리면 코드 기본값과 같다.
    assert _same(CLVConfig.from_dict({**section, "final_model": "auto", "gross_4w_final_model": "auto"}), CLVConfig())


def test_section_files_and_flat_files_load_the_same_settings(tmp_path):
    values = {"feature_set": "base", "seed": 7}
    flat_json, flat_yaml, section, shared = (tmp_path / name for name in ("a.json", "b.yaml", "c.yaml", "d.yaml"))
    flat_json.write_text(json.dumps(values))
    flat_yaml.write_text(yaml.safe_dump(values))
    section.write_text(yaml.safe_dump({"clv": values}))
    shared.write_text(yaml.safe_dump({"data": {"dataset_dir": "d", "feature_dir": "f"}, "uplift": {"seed": 1},
                                      "retention": {"seed": 2}, "clv": values}))
    expected = CLVConfig.from_dict(values)
    assert all(_same(load_config(path), expected) for path in (flat_json, flat_yaml, section, shared))
    # clv 섹션이 빈 mapping이면 기본값이다(다른 섹션을 CLV 설정으로 읽지 않는다).
    shared.write_text("data:\n  dataset_dir: d\nclv: {}\n")
    assert _same(load_config(shared), CLVConfig())
    flat_yaml.write_text(yaml.safe_dump({**values, "unknown_setting": 1}))
    with pytest.raises(ValueError, match="unknown CLV settings"):
        load_config(flat_yaml)
    # 미리 만든 설정 파일은 그대로 읽힌다.
    assert load_config(ROOT / "clv" / "configs" / "base_features.json").feature_set == "base"
    assert load_config(ROOT / "clv" / "configs" / "observed_experiment_mix.json").population_policy == "observed_experiment_mix"
    assert load_config(ROOT / "clv" / "configs" / "complete_history_only.json").require_complete_history is True


def test_a_clv_key_that_is_not_a_mapping_is_rejected(tmp_path):
    path = tmp_path / "config.yaml"
    for document in ("clv:\nseed: 1\n", "clv: null\n", "clv: x\n", "clv: [1, 2]\n", "data: {}\nclv: 3\n"):
        path.write_text(document)
        with pytest.raises(ValueError, match="clv section must be a mapping"):
            load_config(path)
    (tmp_path / "config.json").write_text(json.dumps({"clv": None, "seed": 1}))
    with pytest.raises(ValueError, match="clv section must be a mapping"):
        load_config(tmp_path / "config.json")
    # 빈 mapping은 기본값이고, 섹션 파일의 다른 키는 다른 모듈의 섹션이라 읽지 않는다.
    path.write_text(yaml.safe_dump({"clv": {}, "seed": 1, "uplift": {"seed": 3}}))
    assert _same(load_config(path), CLVConfig())


def test_data_paths_come_from_the_shared_file_only(tmp_path):
    assert load_data_paths(None) == {}
    assert load_data_paths(SHARED) == {"dataset_dir": Path("data/dataset"), "feature_dir": Path("data/features")}
    assert load_data_paths(ROOT / "clv" / "configs" / "base_features.json") == {}
    partial = tmp_path / "partial.yaml"
    partial.write_text(yaml.safe_dump({"data": {"feature_dir": "f"}, "clv": {}}))
    assert load_data_paths(partial) == {"feature_dir": Path("f")}


def test_cli_fills_omitted_inputs_from_the_config_and_explicit_arguments_win(tmp_path, monkeypatch, capsys):
    shared = tmp_path / "config.yaml"
    shared.write_text(yaml.safe_dump({"data": {"dataset_dir": "run/dataset", "feature_dir": "run/features"},
                                      "clv": {"seed": 7}}))
    calls = []

    def train(weekly, ledger, output, config, cutoff, **options):
        calls.append((weekly, ledger, config.seed))
        return {**{key: None for key in ("reference_week", "population", "dataset", "split_counts", "model_status",
                                         "final_model", "test_metrics")},
                "gross_4w": {key: None for key in ("model", "status", "split_counts", "test_metrics", "candidate_status")}}

    def run(weekly, ledger, output, predictions, config, cutoff, reference_week, **options):
        calls.append((weekly, ledger, config.seed))
        return {"registry": {key: None for key in ("reference_week", "final_model", "model_status", "test_metrics")}}

    monkeypatch.setattr(pipeline, "train", train)
    monkeypatch.setattr(pipeline, "run", run)
    main(["train", "--config", str(shared), "--output", str(tmp_path / "out")])
    main(["run", "--config", str(shared), "--output", str(tmp_path / "out")])
    main(["train", "--config", str(shared), "--weekly", "other/features", "--ledger", "other/raw.sqlite"])
    main(["train", "--weekly", "other/features"])   # 설정 파일 없이: 기존 동작(원장 없음, 기본 설정)
    assert calls == [(Path("run/features"), Path("run/dataset"), 7), (Path("run/features"), Path("run/dataset"), 7),
                     (Path("other/features"), Path("other/raw.sqlite"), 7), (Path("other/features"), None, 42)]
    for arguments in (["train"], ["run"], ["train", "--config", str(ROOT / "clv" / "configs" / "base_features.json")]):
        with pytest.raises(SystemExit) as error:
            main(arguments)
        assert error.value.code == 2
    assert "--weekly" in capsys.readouterr().err


def _stub_pipeline(monkeypatch):
    calls = []

    def train(weekly, ledger, output, config, cutoff, **options):
        calls.append(("train", weekly, ledger))
        return {**{key: None for key in ("reference_week", "population", "dataset", "split_counts", "model_status",
                                         "final_model", "test_metrics")},
                "gross_4w": {key: None for key in ("model", "status", "split_counts", "test_metrics", "candidate_status")}}

    def run(weekly, ledger, output, predictions, config, cutoff, reference_week, **options):
        calls.append(("run", weekly, ledger))
        return {"registry": {key: None for key in ("reference_week", "final_model", "model_status", "test_metrics")}}

    monkeypatch.setattr(pipeline, "train", train)
    monkeypatch.setattr(pipeline, "run", run)
    return calls


def test_cli_uses_the_data_section_as_a_pair(tmp_path, monkeypatch, capsys):
    shared = tmp_path / "config.yaml"
    shared.write_text(yaml.safe_dump({"data": {"dataset_dir": "run/dataset", "feature_dir": "run/features"}, "clv": {}}))
    calls = _stub_pipeline(monkeypatch)
    # 피처 경로를 명령행에 주면 원장을 설정 파일에서 가져오지 않는다(설정 파일 없이 실행한 것과 같다).
    main(["train", "--config", str(shared), "--weekly", "other/features"])
    main(["run", "--config", str(shared), "--weekly", "other/features"])
    # 피처 경로를 설정 파일에서 가져오면 원장도 설정 파일에서 가져오되 --ledger가 우선한다.
    main(["train", "--config", str(shared), "--ledger", "other/raw.sqlite"])
    main(["run", "--config", str(shared)])
    capsys.readouterr()
    assert calls == [("train", Path("other/features"), None), ("run", Path("other/features"), None),
                     ("train", Path("run/features"), Path("other/raw.sqlite")),
                     ("run", Path("run/features"), Path("run/dataset"))]


def test_cli_reports_an_unreadable_config_as_a_usage_error(tmp_path, monkeypatch, capsys):
    calls = _stub_pipeline(monkeypatch)
    missing = tmp_path / "missing.yaml"
    for arguments in (["train", "--config", str(missing)], ["run", "--config", str(missing), "--ledger", "l"],
                      ["train", "--config", str(tmp_path)]):
        with pytest.raises(SystemExit) as error:
            main(arguments)
        assert error.value.code == 2
        assert f"argument --config: cannot read '{arguments[2]}'" in capsys.readouterr().err
    # --weekly를 주면 설정 파일 오류는 기존과 같이 설정을 읽을 때 난다.
    with pytest.raises(FileNotFoundError):
        main(["train", "--config", str(missing), "--weekly", "w"])
    assert calls == []
