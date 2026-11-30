import copy
import json
from pathlib import Path
import shutil

import pytest

from simulate.v4.simulator import canonical_response as response
from simulate.v4.simulator.canonical_campaign import make_campaign_env
from test_v4_canonical_response import fixture_model
from test_v4_main_campaign import factory as main_factory
from test_v4_tianchi_campaign import factory as daily_factory
from test_v4_tianchi_daily import source,model


@pytest.fixture
def calibrated_assets(main_factory, tmp_path):
    native = main_factory(choice=True, gmm={}, horizon_days=14,
        edit=lambda model: model['latent_shopping'].update(persona_labels=['0', '1']))
    config = copy.deepcopy(native.config)
    config['source_simulation']['cart_expiry_weeks'] = 4
    model, bank, _ = fixture_model('retail_choice_logit', native.model_shas)
    bank_path = tmp_path / 'canonical_bank.parquet'
    bank.to_parquet(bank_path, index=False)
    model.update(new_world_calibrated=True, latent_bank_file=str(bank_path),
                 latent_bank_sha256=response.file_sha(bank_path))
    path = tmp_path / 'canonical_calibrated.json'
    config['source_simulation']['canonical_response_model_path'] = str(path)

    def write(*, bound=True):
        current = copy.deepcopy(model)
        if bound:
            current['calibration_world'] = response.calibration_world(config)
        path.write_text(json.dumps(current))
        return copy.deepcopy(config)
    return config, write


def build(config, require_calibrated):
    return make_campaign_env(config, domain='cosmetics', require_calibrated=require_calibrated,
                             warmup_days=30, min_history_days=0, horizon_days=14)


def test_old_unbound_calibration_cannot_claim_current_world(calibrated_assets):
    _, write = calibrated_assets
    config = write(bound=False)
    with pytest.raises(ValueError, match='fresh-world coupon calibration'):
        build(config, True)


def test_unbound_legacy_assets_remain_usable_as_uncalibrated_scenario(calibrated_assets):
    _, write = calibrated_assets
    env = build(write(bound=False), False)
    assert env.canonical_calibration_current is False
    env.reset(5)
    assert env.records['_metadata']['canonical_response']['new_world_calibrated'] is False


def test_matching_world_accepts_the_existing_frozen_weights(calibrated_assets):
    _, write = calibrated_assets
    env = build(write(), True)
    assert env.canonical_calibration_current is True
    for name, digest in env.canonical_adapter._model['behavior_sha256'].items():
        assert env.model_shas[name] == digest


def test_changed_expiry_invalidates_calibration_with_identical_weights(calibrated_assets):
    _, write = calibrated_assets
    config = write()
    config['source_simulation']['cart_expiry_weeks'] = 5
    with pytest.raises(ValueError, match='fresh-world coupon calibration'):
        build(config, True)
    assert build(config, False).canonical_calibration_current is False


@pytest.mark.parametrize('filename', ['cart_expiry.py', 'population_profiles.py', 'fit_checkout_spending.py'])
def test_changed_behavior_code_invalidates_calibration(calibrated_assets, monkeypatch, filename):
    _, write = calibrated_assets
    config = write()
    original = response.file_sha
    monkeypatch.setattr(response, 'file_sha', lambda path:
        'f' * 64 if Path(path).name == filename else original(path))
    with pytest.raises(ValueError, match='fresh-world coupon calibration'):
        build(config, True)


def test_asset_and_output_path_relocation_keeps_the_same_world(calibrated_assets, tmp_path):
    _, write = calibrated_assets
    config = write()
    relocated = copy.deepcopy(config)
    moved = tmp_path / 'moved'
    moved.mkdir()
    for key, value in relocated['source_simulation'].items():
        if key.endswith('_path') and value:
            target = moved / (key + Path(value).suffix)
            shutil.copyfile(value, target)
            relocated['source_simulation'][key] = str(target)
    assert response.calibration_world(config) == response.calibration_world(relocated)
    assert build(relocated, True).canonical_calibration_current is True


def test_calibration_input_lock_includes_cart_expiry_code(calibrated_assets):
    from scripts.calibrate_main_response import lock_inputs
    _, write = calibrated_assets
    config = write(bound=False)
    locks = lock_inputs(config)
    assert any(Path(path).name == 'cart_expiry.py' for path in locks)


def test_daily_relative_actor_paths_bind_to_the_loaded_asset_bytes(daily_factory, tmp_path):
    native=daily_factory(horizon_days=14)
    spec,bank,_=fixture_model('tianchi_daily',native.model_shas)
    bank_path=tmp_path/'daily_bank.parquet';bank.to_parquet(bank_path,index=False)
    spec.update(new_world_calibrated=True,calibration_world=response.calibration_world(native.config),
        latent_bank_file=str(bank_path),latent_bank_sha256=response.file_sha(bank_path))
    model_path=tmp_path/'daily_canonical.json';model_path.write_text(json.dumps(spec))
    config=copy.deepcopy(native.config)
    config['source_simulation']['canonical_response_model_path']=str(model_path)
    config['source_simulation']['daily_actor_model_paths']={
        label:Path(path).name for label,path in config['source_simulation']['daily_actor_model_paths'].items()}
    config_path=tmp_path/'daily_config.json';config_path.write_text(json.dumps(config))
    env=make_campaign_env(config_path,domain='tianchi',require_calibrated=True,
        warmup_days=30,min_history_days=0,horizon_days=14)
    assert env.canonical_calibration_current is True


def test_publication_requires_original_pre_run_world_evidence(calibrated_assets, tmp_path):
    _, write = calibrated_assets
    current = response.calibration_world(write(bound=False))
    protocol = tmp_path / 'protocol.json'
    protocol.write_text(json.dumps({'calibration_world': current}))
    result = {'calibration_world': copy.deepcopy(current), 'protocol_sha256': response.file_sha(protocol)}
    assert response.recorded_calibration_world(protocol, result, current) == current
    with pytest.raises(ValueError, match='pre-run world evidence'):
        response.recorded_calibration_world(protocol, {}, current)
    changed = copy.deepcopy(current)
    changed['config_sha256'] = 'f' * 64
    with pytest.raises(ValueError, match='pre-run world evidence'):
        response.recorded_calibration_world(protocol, result, changed)
    protocol.write_text(json.dumps({'calibration_world': changed}))
    result['calibration_world'] = changed
    with pytest.raises(ValueError, match='pre-run world evidence'):
        response.recorded_calibration_world(protocol, result, changed)


@pytest.mark.parametrize('publisher', ['publish_fitted_main_response', 'finalize_main_response'])
def test_publisher_cannot_relabel_old_results_with_current_world(calibrated_assets, tmp_path, publisher):
    import importlib
    _, write = calibrated_assets
    config = write(bound=False)
    config_path = tmp_path / 'config.json'
    config_path.write_text(json.dumps(config))
    results = tmp_path / 'results'
    role = sorted(json.loads(Path(config['source_simulation']['canonical_response_model_path']).read_text())['personas'])[0]
    fit = results / f'{role}_fit'
    fit.mkdir(parents=True)
    (fit / 'protocol.json').write_text(json.dumps({'input_sha256': {}}))
    (fit / 'result.json').write_text('{}')
    validation = results / f'{role}_validation'
    validation.mkdir()
    (validation / 'protocol.json').write_text('{}')
    (validation / 'result.json').write_text('{}')
    module = importlib.import_module('scripts.' + publisher)
    operation = module.publish if publisher.startswith('publish') else module.finalize
    with pytest.raises(ValueError, match='pre-run world evidence'):
        operation(config_path, results, tmp_path / 'published')
    assert not (tmp_path / 'published').exists()
