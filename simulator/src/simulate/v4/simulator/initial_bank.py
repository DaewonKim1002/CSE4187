"""Strict private reuse of accepted no-coupon prefixes; never samples new users."""
import ast
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np
import pandas as pd


# Reviewed receipt-schema/output-only transitions; any further byte change stays blocked.
RECEIPT_OUTPUT_COMPATIBILITY = {
    'cli.py': ('96f93523f2f1d5f0c600ab4ac34c3704483a1d477e578a40f170be278e6a0186', '89d37900f0f4dc1182714136ac1598c5b8ed4a17d08bdb79f9f6e0b3466ea261'),
    'data/experiment_exports.py': ('9dad48f0f6e7a9b0dae71630921ec351cedad747f0241fd5f3553c9ce24c3f2b', 'cadddfc7613d9ca79a002827db4d5fa6a9e92612ca68845e7b08ed65d538099e'),
    'data/weekly.py': ('8c1b189c1313a121a86d40ea270c7082cb6510502fe49d3953579efa7fe92b55', '90f3274c1b2d1da8f37188a38b24b8f082d3d0808414e85fa029ada354674166'),
    'features.py': ('584ad7453fb60ce61495109412dc54a25be2c26c10b155d231d7074c7b2bcad7', 'b32ad784e2d2ac6cca4bd22d7661bc1fda5afe5e6d1a1205a2a6c0c9a47cc1a6'),
    'simulator/customer_ids.py': (None, '1a56bdd122bf92a9f9ab581647ba04cb470d08629d8dbb96769d8558cc2c2cb5'),
    'simulator/raw_store.py': ('32da28ff714c8cb821e8a093e4ca29592952ba99d7cae96a7891c99ad39d2cf0', 'bb3ce37a7e706ec25d60387998a7dbb8c4397e130163ba8f70a891fe5272a01f'),
    'storage.py': ('907caaf6ff5e54f0ec2b46bbddacc4331a9a021834a0be42d855293cb8555fcd', 'd7c593ceb316e9d41f845ef8c4f0593e4cda6dbd5375d450f8de881cdddc0624'),
    'validation.py': ('94559547486ba97fd2d11a083b8991c7319a4f9ba7a77c0983b384476b99afc7', 'c21cd56e815d90547222e36cc09fd998ecb41457d9e6f86fbfdecc64be6f563c'),
}

# Modules used only for coupon receipt/redemption, labels, exports, validation and storage.
# They run after the captured no-coupon prefix, so their edits cannot change it; the
# engine past kernel itself stays AST-bound below.
POST_RECEIPT_OUTPUT_MODULES = frozenset({
    'cli.py', 'storage.py', 'validation.py', 'features.py',
    'data/campaign_export.py', 'data/experiment_exports.py', 'data/weekly.py',
    'simulator/coupon_receipt.py', 'simulator/coupon_response.py', 'simulator/customer_ids.py',
    'simulator/paired_evaluation.py', 'simulator/raw_store.py', 'simulator/receipt_visits.py',
})
# Reviewed extraction of natural sessions into run_session; every other change stays AST-bound.
RECEIPT_SESSION_PAST_COMPATIBILITY = (
    'b21fab1d9cf5620fd7fce4361bc88fc8692efc1d8c852622a888081e8c90cf8e',
    '4dea50f28fa25a6944ea39d206069387e23cdafa65b51ee65f36ce37badb6cc1',
    '99c3640762417eb88ff3f8f5eb1db00bcdaf8300edc7740092ca07aad2a9c1c0',
    'bbed695c911cc96c792cda29840c8cf8e127e80a5091ccb85415d28f20c1ed84',
)


# Reviewed current past kernels for that capture: the run_session extraction, then the
# auto-applied single-use coupon (its condition is treatment-only, so no-coupon pasts are unchanged).
REVIEWED_CURRENT_PAST_KERNELS = frozenset({
    RECEIPT_SESSION_PAST_COMPATIBILITY[3],
    '64f969d27889fc82e3a3825f29c236e4078607c36aac40fbcb8ca006d8007bd7',
    '86d3ca75184c42491311f038036833f95edc955ff1b99d0fab6f0a5f0f61aad4',
})
def file_sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


class _PastOnly(ast.NodeTransformer):
    def visit_Expr(self,node):
        call=node.value
        if (isinstance(call,ast.Call) and isinstance(call.func,ast.Attribute) and call.func.attr=="update"
                and ast.unparse(call.func.value)=="state['canonical_type_response']"
                and len(call.args)==1 and isinstance(call.args[0],ast.Call)
                and ast.unparse(call.args[0].func)=='population_response.effect_response'):
            return None
        return self.generic_visit(node)

    def visit_If(self,node):
        test=ast.unparse(node.test)
        if test in ("state.get('_sampling_audit') is True",'paper_effect'):
            return []
        # Receipt-session bounds exist only after a coupon receipt at/after t0;
        # the no-coupon past never sets them.
        if test in ("state.get('receipt_session_end') is not None",
                    "state.get('coupon_pending') and treatment and (t0 <= when < coupon_expires_at)"):
            return []
        if test=='legacy_effect':
            return [self.visit(value) for value in node.orelse]
        values=node.test.values if isinstance(node.test,ast.BoolOp) and isinstance(node.test.op,ast.And) else [node.test]
        # Baseline history always calls with baseline_probability=None. Only
        # pure conjunctive guards can be removed; arbitrary calls stay bound.
        if (any(ast.unparse(value)=='baseline_probability is not None' for value in values)
                and not any(isinstance(value,(ast.Call,ast.NamedExpr)) for value in ast.walk(node.test))):
            return []
        return self.generic_visit(node)


def past_kernel_sha(path):
    tree=ast.parse(Path(path).read_text())
    names={'sample','offered','selected_item','checkout_basket','source_return_logit',
           'flush_reviews','schedule_review','timing_context_at','user_segment','auxiliary_rng','_logit','_sigmoid'}
    if any(isinstance(node,ast.FunctionDef) and node.name=='run_session' for node in ast.walk(tree)):
        names.add('run_session')
    functions={node.name:node for node in ast.walk(tree) if isinstance(node,ast.FunctionDef) and node.name in names}
    if set(functions)!=names:raise ValueError('private bank past-kernel functions changed')
    donor=next((node for node in ast.walk(tree) if isinstance(node,ast.While)
                and ast.unparse(node.test)=='len(donors) < n_customers and candidates < max_candidates'),None)
    if donor is None:raise ValueError('private bank donor-generation contract changed')
    values=[_PastOnly().visit(deepcopy(functions[name])) for name in sorted(names)]+[_PastOnly().visit(deepcopy(donor))]
    return hashlib.sha256('\n'.join(ast.dump(node,include_attributes=False) for node in values).encode()).hexdigest()


def past_compatible(original, current):
    signatures = past_kernel_sha(original), past_kernel_sha(current)
    # The reviewed pair binds the captured source bytes and both past-kernel ASTs;
    # post-receipt edits to the current file are free when its past kernel is unchanged.
    return (signatures[0] == signatures[1] or
            (file_sha(original), signatures[0]) == (RECEIPT_SESSION_PAST_COMPATIBILITY[0], RECEIPT_SESSION_PAST_COMPATIBILITY[2])
            and signatures[1] in REVIEWED_CURRENT_PAST_KERNELS)


def load_initial_bank(descriptor,config,*,seed,customers,mode,start,t0,model,products,canonical,engine_path,tracing=False):
    """Load only a SHA-bound local capture; forbid asset, calendar or past-law drift."""
    if not isinstance(descriptor,dict) or set(descriptor)!={'path','sha256'}:
        raise ValueError('private bank requires its capture path and exact SHA256')
    path=Path(descriptor['path'])
    if file_sha(path)!=descriptor['sha256']:raise ValueError('private bank file SHA256 differs')
    with path.open('rb') as stream:payload=pickle.load(stream)
    if not isinstance(payload,dict) or not {'bank','context'}<=set(payload):raise ValueError('invalid private bank payload')
    bank,context=payload['bank'],payload['context']
    from .population_calibration import calibration_world
    from .population_response import response_probabilities
    upstream=deepcopy(config)
    upstream['source_simulation'].pop('coupon_effect_model_path',None)
    current=calibration_world(upstream);captured=context['calibration_world']
    if (context.get('initial_bank_schema_version')!=1 or context['seed']!=seed or len(bank)!=customers
            or mode not in {'small','full'}
            or pd.Timestamp(context['observation_start_at'])!=start or pd.Timestamp(context['as_of_at'])!=t0
            or captured['configuration_sha256']!=current['configuration_sha256']):
        raise ValueError('private bank source configuration, calendar, mode, trace scope, seed or count changed')
    mutable={'simulator/engine.py','simulator/main_campaign.py','simulator/outcomes.py','simulator/canonical_response.py',
             'simulator/population_response.py','simulator/population_calibration.py','simulator/initial_bank.py',
             'simulator/population_effect.py','simulator/persona_effect_calibration.py'}
    for name in set(captured['runtime_sha256'])|set(current['runtime_sha256']):
        pair = (captured['runtime_sha256'].get(name), current['runtime_sha256'].get(name))
        if (name not in mutable and name not in POST_RECEIPT_OUTPUT_MODULES and pair[0] != pair[1]
                and RECEIPT_OUTPUT_COMPATIBILITY.get(name) != pair):
            raise ValueError('private bank upstream/past implementation changed: '+name)
    original=path.parent/'execution_source/engine.py'
    if not original.exists() or file_sha(original)!=captured['runtime_sha256']['simulator/engine.py']:
        raise ValueError('private bank requires its exact capture execution source')
    signature=past_kernel_sha(original)
    if not past_compatible(original,engine_path):raise ValueError('private bank no-coupon past physics changed')
    before={key:value for key,value in context['source_model'].items() if key!='home_groups'}
    after={key:value for key,value in model.items() if key!='home_groups'}
    if before!=after or list(context['products'].items())!=list(products.items()):
        raise ValueError('private bank source model or ordered catalog changed')
    if len({entry['customer_id'] for entry in bank})!=customers:raise ValueError('duplicate private bank customers')
    donors=[]
    for index,entry in enumerate(bank):
        uid,profile,state,local=entry['customer_id'],entry['profile'],entry['state'],entry['local']
        private=state['canonical_type_response'];actor=entry['actor'];coefficients=np.asarray(private['latent_coefficients'])
        if (entry['index']!=index or state['latent_reward_component']!=actor or private['canonical_type']!=entry['canonical_type']
                or coefficients.shape!=(5,) or not np.isfinite(coefficients).all()
                or not np.array_equal(coefficients[:4],model['latent_shopping']['component_offsets'][actor])
                or coefficients[4]!=state['conditional_return_offset'] or state.get('_sampling_audit') is True
                or not np.allclose(response_probabilities(canonical,coefficients,profile['home_group']),private['canonical_probabilities'],rtol=0,atol=1e-12)
                or pd.Timestamp(entry['as_of_at'])!=t0 or not start<=pd.Timestamp(entry['signed_up_at'])<t0
                or any(row['customer_id']!=uid or row['event_at']>=t0 for row in local['events'])
                or any(row['customer_id']!=uid or row['started_at']>=t0 for row in local['sessions'])):
            raise ValueError('private bank UID/profile/latent state or past-only record binding differs')
        donors.append(deepcopy((uid,entry['profile_index'],profile,entry['signed_up_at'],state,local)))
    candidates=context['accepted_candidate_count']
    if type(candidates)is not int or candidates<customers:raise ValueError('private bank candidate count is invalid')
    model['home_groups']=deepcopy(context['source_model']['home_groups'])
    return donors,deepcopy(context['prefix_session_diagnostics']),candidates,deepcopy(context['outer_rng_state']),{
        'bank_sha256':descriptor['sha256'],'capture_engine_sha256':file_sha(original),
        'current_engine_sha256':file_sha(engine_path),'past_kernel_sha256':signature,
        'customers':customers,'seed':seed,'private_first_checkout_trace':tracing,
        'checkout_preference_check_scope_start_at':t0.isoformat(),
        'scope_counters':'future-only; rejected-prefix aggregate counters were not captured', 'scope':'exact accepted prefix; coupon-only future changes; no new people or latent draws'}
