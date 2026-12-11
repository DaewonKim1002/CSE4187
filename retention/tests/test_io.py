from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import yaml
from retention.data import load_canonical
from retention.pipeline import read_config, local_output


def test_csv_contract_projection_and_leading_zero_ids(tmp_path, records):
    for name, source in records.tables.items():
        frame = source.copy()
        frame["internal_future_gap"] = 12345
        # Both CSV and Parquet preserve string IDs; test the CSV spelling explicitly.
        for col in frame:
            if col.endswith("_id"):
                frame[col] = "000" + frame[col]
        frame.to_csv(tmp_path / (name + ".csv"), index=False)
    records = load_canonical(tmp_path)
    assert records["customers"].customer_id.str.startswith("000").all()
    assert all("internal_future_gap" not in t for t in records.tables.values())
    assert records.metadata["validation"]["counts"]["orders"] > 0


def test_training_requires_collection_assumption(tmp_path):
    config = tmp_path / "legacy.yaml"
    config.write_text(
        "input_dir: input\noutput_dir: output\nfirst_as_of: 2024-01-01\n"
        "last_as_of: 2024-04-01\nobservation_end: 2024-05-01\n"
        "test_start: 2024-03-01\nobservation_assumption: REPLACE\n", encoding="utf-8")
    with pytest.raises(ValueError, match="observation_assumption"):
        read_config(config)


def test_shared_config_supplies_the_retention_section_and_data_paths(tmp_path):
    flat = {"input_mode": "simulator", "input_dir": "run/dataset", "feature_dir": "run/features",
            "output_dir": "retention/artifacts/run", "trials": 2}
    section = {key: value for key, value in flat.items() if key not in ("input_dir", "feature_dir")}
    shared, legacy = tmp_path / "config.yaml", tmp_path / "flat.yaml"
    shared.write_text(yaml.safe_dump({"data": {"dataset_dir": "run/dataset", "feature_dir": "run/features"},
                                      "retention": section, "clv": {"seed": 1}}), encoding="utf-8")
    legacy.write_text(yaml.safe_dump(flat), encoding="utf-8")
    assert read_config(shared) == read_config(legacy)
    # Input paths written in the section win over the shared data paths.
    shared.write_text(yaml.safe_dump({"data": {"dataset_dir": "run/dataset", "feature_dir": "run/features"},
                                      "retention": {**section, "input_dir": "other/dataset"}}), encoding="utf-8")
    assert read_config(shared)["input_dir"] == "other/dataset"
    assert read_config(shared)["feature_dir"] == "run/features"
    shared.write_text(yaml.safe_dump({"retention": section}), encoding="utf-8")
    with pytest.raises(ValueError, match="Missing config"):
        read_config(shared)


def test_repository_config_is_a_valid_simulator_training_config():
    path = Path(__file__).resolve().parents[2] / "config" / "config.yaml"
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    config = read_config(path)
    assert config["input_mode"] == "simulator" and config["horizon_weeks"] == 4
    assert (config["input_dir"], config["feature_dir"]) == (document["data"]["dataset_dir"], document["data"]["feature_dir"])
    assert set(config) == set(document["retention"]) | {"input_dir", "feature_dir"}


def test_output_cannot_escape_retention(tmp_path):
    with pytest.raises(ValueError, match="inside retention"):
        local_output(tmp_path / "output")


def test_inference_model_is_logistic_regression_unless_configured():
    from retention.pipeline import choose_final, validate_config
    scores = {name: {"log_loss": .5} for name in ("linear", "catboost", "stack")}
    ranking = {"linear": .79, "catboost": .78, "stack": .80}
    assert choose_final({}, ranking, scores) == ("linear", "stack")
    assert choose_final({"final_model": "auto"}, ranking, scores) == ("stack", "stack")
    assert choose_final({"final_model": "catboost"}, ranking, scores) == ("catboost", "stack")
    with pytest.raises(ValueError, match="was not fitted"):
        choose_final({"final_model": "gru"}, ranking, scores)
    with pytest.raises(ValueError, match="final_model must be one of"):
        validate_config({"final_model": "forest"})
