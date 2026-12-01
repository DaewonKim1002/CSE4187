"""Exact-world helpers only; the withdrawn target optimizer is archived."""
from copy import deepcopy
import numpy as np
import pytest
from simulate.v4.simulator.population_calibration import calibration_world, effect_parameters


@pytest.mark.parametrize("bad", [None, {}, {"purchase_strength": 1},
    {"purchase_strength": True, "return_strength": 0, "redemption_odds_multiplier": 0},
    {"purchase_strength": -1, "return_strength": 0, "redemption_odds_multiplier": 0},
    {"purchase_strength": 1, "return_strength": np.nan, "redemption_odds_multiplier": 0}])
def test_private_override_rejects_malformed_or_nonfinite_values(bad):
    with pytest.raises(ValueError):
        effect_parameters(bad)


def test_zero_override_is_copied():
    values = dict(purchase_strength=0., return_strength=0., redemption_odds_multiplier=0.)
    assert effect_parameters(values) == values
    assert effect_parameters(values) is not values


def test_world_binds_model_bytes_and_leaves_config_unchanged(tmp_path):
    asset = tmp_path / "model.json"
    asset.write_text('{"value":1}')
    config = {"simulation": {"seed": 42}, "source_simulation": {"model_path": str(asset)}}
    original = deepcopy(config)
    first = calibration_world(config)
    assert config == original
    config['source_simulation']['coupon_effect_calibration'] = {"redemption_odds_multiplier": 0}
    assert calibration_world(config) == first
    asset.write_text('{"value":2}')
    assert calibration_world(config)['configuration_sha256'] != first['configuration_sha256']


def test_new_effect_asset_is_bound_separately(tmp_path):
    effect = tmp_path / "effect.json"
    effect.write_text('{}')
    config = {"source_simulation": {}}
    before = calibration_world(config)
    config['source_simulation']['coupon_effect_model_path'] = str(effect)
    assert calibration_world(config)['configuration_sha256'] != before['configuration_sha256']
