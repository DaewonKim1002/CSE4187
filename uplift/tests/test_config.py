"""공용 설정 파일(config/config.yaml)의 uplift 섹션: 코드 기본값과의 일치, 우선순위, 모델까지 전달."""
import inspect
import pickle
from pathlib import Path

import pytest
import yaml

from uplift import train as T
from uplift.common.base import _GBM
from uplift.common.synthetic import make_synthetic
from uplift.Hlearner import HLearner

ROOT = Path(__file__).resolve().parents[2]
SHARED = ROOT / "config" / "config.yaml"


def _write(path, **sections):
    path.write_text(yaml.safe_dump(sections), encoding="utf-8")
    return path


def _settings(*argv):
    return T.resolve_settings(T.build_parser().parse_args(list(argv)))


def test_repository_config_equals_the_code_defaults():
    data, section = T.read_config(SHARED)
    assert {key: section[key] for key in T.DEFAULTS} == T.DEFAULTS
    assert section["base_model"] == _GBM
    signature = inspect.signature(HLearner.__init__).parameters
    assert set(section["hlearner"]) == set(T.HLEARNER_SETTINGS)
    assert all(signature[name].default == (tuple(value) if name == "lambdas" else value)
               for name, value in section["hlearner"].items())
    # 기본값 그대로면 learner는 설정 파일 없이 만든 것과 같다(base model 함수도 그대로).
    params = T.learner_params(section)
    assert params["tlearner"] == {} and params["xlearner"] == {}
    assert vars(HLearner(**params["hlearner"])) == vars(HLearner())
    assert data == {"dataset_dir": "data/dataset", "feature_dir": "data/features"}


def test_command_line_wins_over_config_and_config_over_defaults(tmp_path):
    config = _write(tmp_path / "config.yaml", data={"dataset_dir": "run/dataset", "feature_dir": "run/features"},
                    uplift={"seed": 5, "output_dir": "from/config", "feature_set": "shopping-funnel-v2",
                            "test_size": 0.2})
    default = _settings()
    assert {key: default[key] for key in ("feature_set", "seed", "test_size")} == {
        "feature_set": "kit36", "seed": 0, "test_size": 0.3}
    assert default["output_dir"] == Path("uplift/artifacts") and default["data"] is None and default["ledger"] is None
    assert default["learner_params"] == {"tlearner": {}, "xlearner": {}, "hlearner": {}}

    from_config = _settings("--config", str(config))
    assert (from_config["seed"], from_config["feature_set"], from_config["test_size"]) == (5, "shopping-funnel-v2", 0.2)
    assert (from_config["output_dir"], from_config["data"], from_config["ledger"]) == (
        Path("from/config"), Path("run/features"), Path("run/dataset"))

    explicit = _settings("--config", str(config), "--seed", "9", "--out", "from/cli", "--feature-set", "kit36",
                         "--data", "cli/features", "--ledger", "cli/raw")
    assert (explicit["seed"], explicit["feature_set"], explicit["test_size"]) == (9, "kit36", 0.2)
    assert (explicit["output_dir"], explicit["data"], explicit["ledger"]) == (
        Path("from/cli"), Path("cli/features"), Path("cli/raw"))


def test_the_data_section_is_used_as_a_pair(tmp_path):
    config = _write(tmp_path / "config.yaml", data={"dataset_dir": "run/dataset", "feature_dir": "run/features"})
    # 피처 경로를 명령행에 주면 원장은 --ledger로만 받는다(설정 파일 없이 실행한 것과 같다).
    cli_data = _settings("--config", str(config), "--data", "cli/features")
    assert (cli_data["data"], cli_data["ledger"]) == (Path("cli/features"), None)
    assert _settings("--data", "cli/features")["ledger"] is None
    # 피처 경로를 설정 파일에서 가져오면 원장도 설정 파일에서 가져오되 --ledger가 우선한다.
    file_data = _settings("--config", str(config), "--ledger", "cli/raw")
    assert (file_data["data"], file_data["ledger"]) == (Path("run/features"), Path("cli/raw"))
    only_features = _settings("--config", str(_write(tmp_path / "features.yaml", data={"feature_dir": "run/features"})))
    assert (only_features["data"], only_features["ledger"]) == (Path("run/features"), None)


def test_config_without_a_feature_dir_does_not_fall_back_to_the_synthetic_example(tmp_path):
    misspelled = _write(tmp_path / "misspelled.yaml", data={"dataset_dir": "run/dataset", "features_dir": "run/features"})
    with pytest.raises(ValueError, match=r"data 설정: \['features_dir'\]"):
        _settings("--config", str(misspelled))
    with pytest.raises(ValueError, match=r"data 설정: \['features_dir'\]"):
        _settings("--config", str(misspelled), "--data", "cli/features")
    for config in (_write(tmp_path / "no_data.yaml", uplift={"seed": 1}),
                   _write(tmp_path / "dataset_only.yaml", data={"dataset_dir": "run/dataset"}),
                   _write(tmp_path / "empty.yaml")):
        with pytest.raises(ValueError, match=r"data\.feature_dir"):
            _settings("--config", str(config))
        # --data를 주면 설정 파일의 data가 없어도 된다.
        assert _settings("--config", str(config), "--data", "cli/features")["data"] == Path("cli/features")
    # 합성 예제는 --config 없이 실행할 때만 쓴다(기존 동작).
    assert _settings()["data"] is None


def test_unknown_settings_are_rejected(tmp_path):
    for section in ({"sead": 1}, {"base_model": {"depth": 3}}, {"hlearner": {"make_model": "x"}}):
        with pytest.raises(ValueError, match="uplift"):
            T.read_config(_write(tmp_path / "config.yaml", uplift=section))
    with pytest.raises(ValueError, match="feature_set"):
        _settings("--config", str(_write(tmp_path / "config.yaml", uplift={"feature_set": "kit99"})))


def test_configured_hyperparameters_reach_the_saved_models(tmp_path, capsys, monkeypatch):
    config = _write(tmp_path / "config.yaml", data={"feature_dir": "run/features"}, uplift={
        "seed": 3, "output_dir": str(tmp_path / "out"), "test_size": 0.4,
        "base_model": {"max_iter": 4, "early_stopping": False},
        "hlearner": {"lambdas": [0.5], "n_rounds": 6}})
    # --config로는 합성 예제를 쓰지 않으므로 data.feature_dir 대신 합성 예제를 넣는다.
    load, inputs = T.load_training_input, []
    monkeypatch.setattr(T, "load_training_input",
                        lambda path, n, seed, **options: inputs.append(path) or load(None, n, seed))
    T.main(["--config", str(config), "--n", "400"])
    capsys.readouterr()
    assert inputs == [Path("run/features")]
    models = {key: pickle.loads((tmp_path / "out" / f"{key}.pkl").read_bytes()) for key in T.LEARNERS}
    for model in models.values():
        assert model.mu0_[-1].max_iter == 4 and model.mu0_[-1].early_stopping is False
    assert models["xlearner"].tau1_[-1].max_iter == 4
    assert (models["hlearner"].lambdas, models["hlearner"].n_rounds_) == ((0.5,), 6)
    # 그 밖의 base model 값은 기본값 그대로다.
    assert models["tlearner"].mu0_[-1].learning_rate == _GBM["learning_rate"]


def test_default_config_reproduces_a_run_without_config(tmp_path):
    _, section = T.read_config(SHARED)
    raw, _ = make_synthetic(400, 0)
    data = T.build_dataset(raw)
    data["dataset_id"] = raw.metadata.get("dataset_id")
    data.attrs = {"dataset_id": raw.metadata.get("dataset_id"), "assignment_probability": 0.5,
                  "input_contract": {"feature_version": "kit39-review-cart-v3", "time_spec": "legacy_calendar"}}
    T.train_and_export(data, tmp_path / "plain", T.DEFAULTS["seed"])
    T.train_and_export(data, tmp_path / "configured", section["seed"], learner_params=T.learner_params(section),
                       test_size=section["test_size"])
    for name in ("uplift_predictions.csv", "evaluation.csv", "tlearner.pkl", "xlearner.pkl", "hlearner.pkl"):
        assert (tmp_path / "plain" / name).read_bytes() == (tmp_path / "configured" / name).read_bytes(), name
