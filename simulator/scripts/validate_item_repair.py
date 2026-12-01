"""One-shot fresh101 validation of the fixed-nuisance conditional item repair."""
from copy import deepcopy
import argparse
import ast
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

_spec = importlib.util.spec_from_file_location('item_repair_cart', Path(__file__).with_name('validate_cart_price.py'))
cart = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cart)
v = cart.v


def reserved101(uid):
    return all(v.hashlib.sha256(f'{seed}:{uid}'.encode()).digest()[0] < 205 for seed in (42, 97)) and v.hashlib.sha256(f'101:{uid}'.encode()).digest()[0] >= 205


def fixed_parameters(before, after):
    """Only the item kernel and explicit checksum links may change."""
    old, new = deepcopy(before), deepcopy(after)
    old['population'].pop('item_choice')
    new['population'].pop('item_choice')
    if old != new:
        raise ValueError('shopping actor, profiles, checkout/spending or source nuisance changed')


def check_reused_reports(protocol, folder, root):
    old_path = Path(protocol['opened_failure']['report'])
    if v.sha(old_path) != protocol['opened_failure']['sha256']:
        raise ValueError('the opened failed item97 report was changed')
    report = json.loads(old_path.read_text())
    freeze = json.loads(old_path.with_name('freeze.json').read_text())
    math_manifest = json.loads((folder / 'frozen_math_manifest.json').read_text())
    if math_manifest['old_evaluation_freeze_sha256'] != v.sha(old_path.with_name('freeze.json')):
        raise ValueError('the preserved evaluator math belongs to another old evaluation')
    for name, digest in math_manifest['files_sha256'].items():
        if v.sha(root / name) != digest or v.sha(folder / 'frozen_math' / name) != digest:
            raise ValueError('the preserved action/checkout replay math changed: ' + name)
    if report['passed'] is not False or report['source_item']['passed'] is not False:
        raise ValueError('the old item97 failure must remain a failure')
    if v.sha(cart.__file__) != freeze['validator_sha256']:
        raise ValueError('the passed source action/checkout evaluator changed')
    protected = ('irl/fit_latent_shopping.py', 'irl/fit_causal_shopping.py', 'irl/fit_joint_latent_shopping.py',
                 'irl/shopping_history.py', 'irl/fit_return.py', 'irl/fit_checkout_spending.py', 'irl/fit_checkout_transition.py')
    for suffix in protected:
        key = 'src/simulate/v4/' + suffix
        if v.sha(root / key) != freeze['world'][key]:
            raise ValueError('reused source likelihood/context math changed: ' + key)
    if v.sha(root / 'scripts/source_checkout_eval.py') != freeze['files']['checkout_helper']:
        raise ValueError('the passed nominal checkout evaluator changed')
    action, checkout = report['source_action'], report['source_checkout']
    a = action['customer_macro']
    if (action.get('passed') is not True or checkout.get('passed') is not True
            or action.get('zero_target_support') != 0 or action['delta_nll_ci95'][1] >= 0
            or a['candidate_brier'] > a['comparator_brier']
            or not np.isclose(a['delta'], a['candidate_nll'] - a['comparator_nll'], rtol=0, atol=1e-12)
            or checkout['customer_macro_brier'] > checkout['independent_pool_brier']):
        raise ValueError('reused source action/checkout numeric criteria did not pass')
    for name, digest in protocol['fixed_nuisance_sha256'].items():
        if v.sha(folder.parent / name) != digest:
            raise ValueError('fixed native source nuisance changed: ' + name)
    return report, freeze


def check_fixed_world(protocol, folder, root):
    manifest_path = folder / 'frozen_world_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if manifest['protocol_sha256'] != v.sha(folder / 'protocol.json') or manifest['new101_targets_read'] is not False:
        raise ValueError('the pre101 nuisance freeze does not bind this repair protocol')
    old = folder / 'frozen_world'
    live = root / 'src/simulate/v4/config'
    for name, digest in manifest['assets_sha256'].items():
        if v.sha(old / name) != digest:
            raise ValueError('the fixed old-world snapshot changed: ' + name)
        if name not in ('population_shopping.json', 'population_gmm.json', 'population_canonical.json') and v.sha(live / name) != digest:
            raise ValueError('a fixed runtime nuisance asset changed: ' + name)
    before, after = [json.loads((directory / 'population_shopping.json').read_text()) for directory in (old, live)]
    fixed_parameters(before, after)
    for name, permitted in (('population_gmm.json', 'base_model_sha256'), ('population_canonical.json', 'coefficient_binding_sha256')):
        left, right = [json.loads((directory / name).read_text()) for directory in (old, live)]
        left.pop(permitted);right.pop(permitted)
        if left != right:
            raise ValueError('numeric GMM/canonical/transport parameters changed: ' + name)
    if v.sha(live / 'population_visit_timing.json') != protocol['fixed_timing_sha256']:
        raise ValueError('completed visit-memory timing asset changed')
    return after


def verify_selection(selection, kernel, protocol, selection_sha):
    """Recompute the declared grid optimum, including the larger-lambda tie rule."""
    grid = protocol['fitting']['lambda_grid']
    trials = selection['trials']
    if [row['lambda'] for row in trials] != grid or any(not np.isfinite(row['customer_macro_nll']) for row in trials):
        raise ValueError('item shrinkage selection did not use the declared finite grid')
    winner = min(trials, key=lambda row: (row['customer_macro_nll'], -row['lambda']))['lambda']
    if (selection['selected']['lambda'] != winner or selection.get('source_holdout101_labels_read') is not False
            or selection.get('source_holdout101_used_for_selection') is not False):
        raise ValueError('item shrinkage differs from internal103-only selection')
    if (kernel.get('schema_version') != 3 or kernel['source']['selection_report_sha256'] != selection_sha
            or kernel['source']['protocol_sha256'] != selection['protocol_sha256']
            or selection['protocol_sha256'] != protocol['_sha256']):
        raise ValueError('item kernel is not bound to its frozen internal selection/protocol')
    if (kernel['joint_shrinkage']['concentration'] != winner or kernel['selection']['selected_lambda'] != winner
            or kernel['selection']['report_sha256'] != selection_sha or kernel['selection']['lambda_grid'] != grid
            or kernel['selection']['holdout101_used'] is not False):
        raise ValueError('the actual kernel shrinkage differs from the selected internal103 recipe')
    fit = kernel['fit']
    if (fit['training_user_seeds'] != [42, 97, 101]
            or pd.Timestamp(fit['profile_anchor_at']) != pd.Timestamp(protocol['source']['anchor_at'])
            or pd.Timestamp(fit['target_start_at']) != pd.Timestamp(protocol['source']['anchor_at'])
            or pd.Timestamp(fit['cutoff_at']) != pd.Timestamp(protocol['source']['cutoff_at'])
            or pd.Timestamp(selection['anchor_at']) != pd.Timestamp(protocol['source']['anchor_at'])
            or pd.Timestamp(selection['cutoff_at']) != pd.Timestamp(protocol['source']['cutoff_at'])):
        raise ValueError('item fit/selection used another user split or query clock')


def verify_internal_targets(folder, selection, protocol):
    """Recompute grid losses from the saved103-only probabilities, without101 labels."""
    target = folder / 'internal103_target_probabilities.parquet'
    if v.sha(target) != selection['target_probabilities_sha256']:
        raise ValueError('internal103 target probability cache changed')
    users = pd.read_parquet(target, columns=['user_id']).user_id.astype(str)
    valid = users.map(lambda uid: all(v.hashlib.sha256(f'{seed}:{uid}'.encode()).digest()[0] < 205 for seed in (42, 97, 101))
                       and v.hashlib.sha256(f'103:{uid}'.encode()).digest()[0] >= 205)
    if not valid.all():
        raise ValueError('the internal selection cache contains an unreserved or101-heldout user')
    rows = pd.read_parquet(target)
    if len(rows) != selection['records'] or rows.user_id.nunique() != selection['users']:
        raise ValueError('internal103 scoring denominators changed')
    n, local, parent = (rows[name].to_numpy(float) for name in ('local_count', 'local_probability', 'global_probability'))
    if (not all(np.isfinite(value).all() for value in (n, local, parent)) or (n < 0).any()
            or ((local < 0) | (local > 1) | (parent < 0) | (parent > 1)).any()):
        raise ValueError('invalid internal conditional probability components')
    for trial in selection['trials']:
        weight = n / (n + trial['lambda'])
        probability = weight * local + (1 - weight) * parent
        if (probability <= 0).any():
            raise ValueError('internal shrinkage has zero target support; no epsilon permitted')
        actual = pd.Series(-np.log(probability)).groupby(rows.user_id.to_numpy()).mean().mean()
        if not np.isclose(actual, trial['customer_macro_nll'], rtol=0, atol=1e-12):
            raise ValueError('reported lambda-grid loss does not match saved internal103 probabilities')
    internal = json.loads((folder / 'internal103_kernel.json').read_text())
    fit = internal['fit']
    if (fit['training_user_seeds'] != [42, 97, 101, 103]
            or pd.Timestamp(fit['profile_anchor_at']) != pd.Timestamp(protocol['source']['anchor_at'])
            or pd.Timestamp(fit['target_start_at']) != pd.Timestamp(protocol['source']['anchor_at'])
            or pd.Timestamp(fit['cutoff_at']) != pd.Timestamp(protocol['source']['cutoff_at'])):
        raise ValueError('internal103 kernel user split or clock changed')


def verify_fit_runtime_binding(folder, root, kernel):
    """Preserve actual fitting code while binding the approved diagnostics-only runtime."""
    fitting = folder / 'execution_source/item_choice.py'
    runtime = root / 'src/simulate/v4/simulator/item_choice.py'
    receipt = json.loads((folder / 'diagnostic_patch_receipt.json').read_text())
    if (v.sha(fitting) != kernel['source']['fitter_code_sha256']
            or receipt['actual_fitter_sha256'] != v.sha(fitting)
            or receipt['runtime_sha256'] != v.sha(runtime)
            or receipt['parameter_refit'] is not False or receipt['selection_rerun'] is not False
            or receipt['kernel_sha256_unchanged'] != v.sha(folder / 'population_item_choice.json')):
        raise ValueError('actual fitting snapshot or approved runtime diagnostic patch binding changed')
    def functions(path):
        source = path.read_text()
        return {node.name: ast.get_source_segment(source, node) for node in ast.parse(source).body if isinstance(node, ast.FunctionDef)}
    before, after = functions(fitting), functions(runtime)
    for name in ('_population_item_records', 'fit_population_item_choice', '_price_grid_weights',
                 '_population_item_parts_single', 'population_purchase_item_weights'):
        if before[name] != after[name]:
            raise ValueError('item fitting/selection probability math changed: ' + name)
    return v.sha(fitting)


def snapshot(inputs, protocol, protocol_path, inputs_path):
    root = Path(inputs['candidate_root']) / 'simulator'
    folder = Path(protocol_path).parent
    old, old_freeze = check_reused_reports(protocol, folder, root)
    shopping = check_fixed_world(protocol, folder, root)
    if v.sha(inputs['source_prepared']) != protocol['source']['prepared_sha256']:
        raise ValueError('source data differs from the frozen repair source')
    if v.sha(inputs['source_base_model']) != protocol['fixed_nuisance_sha256']['source_base.json']:
        raise ValueError('input item teacher catalog differs from the fixed nuisance catalog')
    selection = json.loads(Path(inputs['selection_report']).read_text())
    kernel = shopping['population']['item_choice']
    verify_selection(selection, kernel, {**protocol, '_sha256': v.sha(protocol_path)}, v.sha(inputs['selection_report']))
    verify_internal_targets(folder, selection, protocol)
    if (kernel['source']['base_artifact_sha256'] != v.sha(inputs['source_base_model'])
            or kernel['source']['prepared_sha256'] != protocol['source']['prepared_sha256']
            or kernel['source']['fit_recipe_sha256'] != v.sha(folder / 'fit_item_repair.py')):
        raise ValueError('item fit source/catalog/recipe provenance does not match its recorded producer')
    fitter_sha = verify_fit_runtime_binding(folder, root, kernel)
    from simulate.v4.simulator.population_response import load_response
    config = root / 'src/simulate/v4/config'
    gmm = json.loads((config / 'population_gmm.json').read_text())
    if gmm['base_model_sha256'] != v.sha(config / 'population_shopping.json'):
        raise ValueError('GMM checksum link does not point to the repaired shopping model')
    load_response(config / 'population_canonical.json', shopping, gmm)
    tests = set()
    for target in inputs['required_pytest_targets']:
        path = root / target.split('::')[0]
        tests.update(path.rglob('*.py')) if path.is_dir() else tests.add(path)
    return {'protocol_sha256': v.sha(protocol_path), 'inputs_sha256': v.sha(inputs_path), 'validator_sha256': v.sha(__file__),
            'cart_validator_sha256': v.sha(cart.__file__), 'shared_validator_sha256': v.sha(v.__file__),
            'world': v.fingerprint(inputs['candidate_root']), 'failed97_report_sha256': v.sha(protocol['opened_failure']['report']),
            'old_freeze_sha256': v.sha(Path(protocol['opened_failure']['report']).with_name('freeze.json')),
            'fixed_world_manifest_sha256': v.sha(folder / 'frozen_world_manifest.json'),
            'internal103_cache_sha256': v.sha(folder / 'internal103_target_probabilities.parquet'),
            'internal103_kernel_sha256': v.sha(folder / 'internal103_kernel.json'),
            'actual_fitter_sha256': fitter_sha, 'diagnostic_patch_receipt_sha256': v.sha(folder / 'diagnostic_patch_receipt.json'),
            'files': {key: v.sha(value) for key, value in inputs.items() if isinstance(value, str) and Path(value).is_file()},
            'required_test_sha256': {str(path.relative_to(root)): v.sha(path) for path in sorted(tests)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('protocol', 'inputs', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--stage', choices=('freeze', 'final'), required=True)
    args = parser.parse_args()
    inputs, protocol = json.loads(args.inputs.read_text()), json.loads(args.protocol.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    current = snapshot(inputs, protocol, args.protocol, args.inputs)
    if args.stage == 'freeze':
        v.write(args.output / 'freeze.json', current)
        return
    frozen = json.loads((args.output / 'freeze.json').read_text())
    if current != frozen or (args.output / 'final.started.json').exists():
        raise ValueError('fresh101 final world changed or its outcomes were already opened')
    exact = v.run_required_tests(inputs, args.output)
    if snapshot(inputs, protocol, args.protocol, args.inputs) != frozen:
        raise ValueError('required tests changed the frozen world')
    run = json.loads(Path(inputs['candidate_run']).with_suffix('.run.json').read_text())
    if (run.get('code_assets_sha256', run.get('source_assets_sha256')) != frozen['world']
            or run.get('unchanged_during_run') is not True or run.get('returncode') != 0):
        raise ValueError('the fresh1000 run did not use the exact frozen repaired world')
    v.claim_final(args.output, v.sha(args.output / 'freeze.json'), exact)
    try:
        rows = pd.read_parquet(inputs['source_prepared'])
        rows = rows.loc[rows.user_id.map(lambda uid: reserved101(str(uid)))].copy()
        base = json.loads(Path(inputs['source_base_model']).read_text())
        shopping = json.loads((Path(inputs['candidate_root']) / 'simulator/src/simulate/v4/config/population_shopping.json').read_text())
        scoring = {'cutoff_at': protocol['source']['cutoff_at'], 'source_validation': protocol['validation']}
        if pd.Timestamp(protocol['source']['anchor_at']) != pd.Timestamp(scoring['cutoff_at']) - pd.Timedelta(weeks=4):
            raise ValueError('fresh101 item teacher anchor is not the frozen strict-past Jan1 query')
        item = cart.item_score(rows, base, shopping['population']['item_choice'], scoring)
        old = json.loads(Path(protocol['opened_failure']['report']).read_text())
        frame, raw = v.cohort_from_dataset(inputs['candidate_run'], seed=1042, customers=1000)
        diagnostics = pd.read_parquet(Path(inputs['candidate_run']) / 'diagnostics.parquet')
        metadata = json.loads((Path(inputs['candidate_run']) / 'manifest.json').read_text())
        first = cart.first_action_check(diagnostics, pd.Timestamp(metadata['as_of_at']), shopping)
        expected = set(frame.loc[frame.post_count.gt(0)].index.str.removeprefix('1042:'))
        actual = set(diagnostics.loc[diagnostics.first_planned_action.notna(), 'customer_id'].astype(str))
        if expected != actual:
            raise ValueError('first action trace does not cover the fresh post4w active cohort')
        descriptive = cart.generated_descriptives(inputs['candidate_run'], frame)
        if snapshot(inputs, protocol, args.protocol, args.inputs) != frozen:
            raise ValueError('world changed during the one-shot101 validation')
        report = {'passed': item['passed'] and first['passed'], 'source_item101': item,
                  'reused_source_action97': old['source_action'], 'reused_nominal_checkout97': old['source_checkout'],
                  'failed_item97_preserved': {'passed': False, 'sha256': protocol['opened_failure']['sha256']},
                  'first_action_sampling': first, 'raw': raw, 'descriptive': descriptive, 'exact_tests': exact,
                  'cached_stage1_baseline': old['cached_stage1_baseline'],
                  'publication_authorized': False, 'scope': protocol['source']['conditional_scope']}
        v.write(args.output / 'final.report.json', report)
    except Exception as error:
        v.write(args.output / 'final.failure.json', {'passed': False, 'error_type': type(error).__name__, 'error': str(error)})
        raise
    print(json.dumps({'passed': report['passed'], 'publication_authorized': False}))
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
