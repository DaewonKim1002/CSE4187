"""Hand off maintained T/X/H purchase probabilities to the weekly final strategy."""
from dataclasses import dataclass
import hashlib
from pathlib import Path
import pickle
import re

import numpy as np
import pandas as pd

from .common import schema as S
from .common.base import BaseUpliftLearner
from .common.weekly import load_features


def model_features(model, features):
    """Restore v1 magnitudes only for an explicitly declared weekly-v1 fit."""
    from simulate.v4.time_spec import WEEKLY_FEATURE_VERSION, LEGACY_WEEKLY_FEATURE_VERSION, weekly_metadata
    from simulate.v4.weekly_features import legacy_model_feature_frame
    source = features.attrs["input_contract"]
    fitted = getattr(model, "uplift_input_contract_", None)
    declared = getattr(model, "uplift_input_features_", None)
    source_names = S.features_for_contract(source)
    if fitted == source and declared == source_names:
        return features[source_names], None
    legacy = {key: value for key, value in weekly_metadata().items()
              if key in ("time_spec", "feature_version", "time_windows_days")}
    legacy["feature_version"] = LEGACY_WEEKLY_FEATURE_VERSION
    if (source == weekly_metadata() and fitted == legacy
            and declared == S.features_for_version(LEGACY_WEEKLY_FEATURE_VERSION)):
        return legacy_model_feature_frame(features)[declared], "kit39-weekly-v2-to-fitted-v1"
    raise ValueError("Model input contract differs from the weekly predictors; refit through the maintained Uplift API")


@dataclass(frozen=True)
class StrategyPredictions:
    frame: pd.DataFrame
    metadata: dict
    producer_metadata: dict


def bind_training_contract(model, training_data, *, selected_customers=()):
    """Record the actual input clock and development users; never relabel a legacy fit."""
    contract = training_data.attrs.get("input_contract")
    if contract is None:
        raise ValueError("Training data must declare its feature/time contract")
    model.uplift_input_contract_ = dict(contract)
    model.uplift_input_features_ = S.features_for_contract(contract)
    model.uplift_training_ = {
        "dataset_id": training_data.attrs.get("dataset_id"),
        "raw_database_sha256": (training_data.raw_database_sha256.iloc[0]
            if "raw_database_sha256" in training_data and training_data.raw_database_sha256.nunique() == 1 else None),
        "training_customers": training_data[S.CUSTOMER_ID].tolist(),
        "selection_customers": list(selected_customers),
    }
    return model


def predict_for_strategy(model, feature_directory, *, ledger=None, allow_training_customers=False,
                         model_file_sha256=None):
    """Predict the exact decision cohort without reading assignment or future outcomes.

    model_file_sha256 is the SHA-256 of the saved model file. When given, the returned model_version
    is built from it, so the same file always has the same version. A model path is then checked
    against it before it is read; for an already loaded model the caller has verified the file.
    Without it the version is the legacy digest of the re-serialized model, which can differ between
    processes for one file. Official weekly-v2 releases are pinned to that legacy version.
    """
    if model_file_sha256 is not None and not (isinstance(model_file_sha256, str)
                                              and re.fullmatch(r"[0-9a-f]{64}", model_file_sha256)):
        raise ValueError("model_file_sha256 must be a lowercase SHA-256 hex digest")
    if not isinstance(model, BaseUpliftLearner):
        if model_file_sha256 is None:
            model = BaseUpliftLearner.load(model)
        else:
            content = Path(model).read_bytes()
            if hashlib.sha256(content).hexdigest() != model_file_sha256:
                raise ValueError("Uplift model file differs from model_file_sha256")
            model = pickle.loads(content)
            if not isinstance(model, BaseUpliftLearner):
                raise ValueError("Uplift model file does not contain a maintained learner")
    fitted = getattr(model, "uplift_input_contract_", None) or {}
    feature_set = fitted.get("uplift_feature_set")
    features = load_features(feature_directory, ledger=ledger, feature_set=feature_set)
    predictors, adapter = model_features(model, features)
    training = model.uplift_training_
    overlap = []
    if training["dataset_id"] == features.dataset_id.iloc[0]:
        recorded = training.get("raw_database_sha256")
        if recorded is not None and not features.raw_database_sha256.eq(recorded).all():
            raise ValueError("Model training dataset identity was reused with a different source ledger")
        development = set(training["training_customers"]) | set(training["selection_customers"])
        overlap = features.loc[features.customer_id.isin(development), "customer_id"].tolist()
    if overlap and not allow_training_customers:
        raise ValueError("Decision cohort includes Uplift training/selection customers; use a fresh cohort or explicitly allow development checks")
    prediction = model.predict(predictors)
    if not prediction.index.equals(features.index) or list(prediction) != ["p0", "p1", "uplift_score"]:
        raise ValueError("Uplift predictions changed customer row order or output schema")
    values = prediction[["p0", "p1"]].to_numpy(float)
    if not np.isfinite(values).all() or not ((0 <= values) & (values <= 1)).all():
        raise ValueError("Uplift purchase probabilities must be finite and in [0,1]")
    if not np.allclose(prediction.uplift_score, prediction.p1-prediction.p0, rtol=0, atol=1e-12):
        raise ValueError("Uplift score must equal purchase p1-p0")
    identity = [name for name in ["dataset_id", "customer_id", "as_of_at", "snapshot_id", "reference_week",
        "raw_database_sha256", "currency", "amount_unit"] if name in features]
    frame = features[identity].join(prediction)
    frame["input_cutoff_at"] = frame.as_of_at
    frame["prediction_end_at"] = frame.as_of_at + pd.Timedelta(weeks=4)
    digest = model_file_sha256 or hashlib.sha256(pickle.dumps(model)).hexdigest()
    version = f"{feature_set or 'kit36'}-purchase28d:" + digest[:16]
    metadata = {"model_version": version, "target_definition_id": "purchase_28d_randomized_coupon_v1",
                "horizon_value": 4, "horizon_unit": "weeks", "value_semantics": "probability_pair"}
    producer = {"component": "uplift", "model": model.name, "training": training,
                "input_contract": {key: value for key, value in features.attrs["input_contract"].items()
                                   if key != "uplift_feature_set"}, "training_overlap_customers": overlap,
                "fitted_input_contract": model.uplift_input_contract_, "feature_compatibility_adapter": adapter,
                "development_overlap_allowed": bool(allow_training_customers),
                "source_ledger_verified": features.attrs["raw_database_sha256_verified"],
                "scope": "Fitted purchase probability pair; no individual canonical type or real-world causal effect is identified"}
    return StrategyPredictions(frame, metadata, producer)
