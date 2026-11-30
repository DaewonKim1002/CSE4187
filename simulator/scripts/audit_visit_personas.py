"""Post-hoc composition/individual-behavior diagnostics on the two explicitly requested runs.

This does not generate data, refit models, alter gates, or establish promotion.
"""
from __future__ import annotations

import importlib.util
import hashlib
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp

ROOT=Path(__file__).resolve().parents[1]
SPEC=importlib.util.spec_from_file_location('visit_validation_diagnostic',ROOT/'scripts/validate_visit_persistence.py')
v=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(v)
TYPE_NAMES=('ST','P','SD','LC')
COUNT_LABELS=('0','1','2','3-4','5-8','9-16','17+')


def ratio(numerator,denominator):
    return float(numerator/denominator) if denominator else None


def metrics(frame,weights=None):
    w=np.ones(len(frame)) if weights is None else np.asarray(weights,float)
    if w.shape!=(len(frame),) or not np.isfinite(w).all() or (w<0).any():raise ValueError('invalid diagnostic weights')
    total=float(w.sum());active=frame.post_count.to_numpy()>0;prior=frame.pre_orders.to_numpy()>0;buyer=frame.post_orders.to_numpy()>0
    dot=lambda values:float(w@np.asarray(values,float))
    return {'customer_mass':total,'effective_n':ratio(total**2,float(w@w)),
        'future_active_mass':dot(active),'future_activity_rate':ratio(dot(active),total),
        'past_sessions':dot(frame.pre_count),'future_sessions':dot(frame.post_count),
        'past_orders':dot(frame.pre_orders),'future_orders':dot(frame.post_orders),
        'future_sessions_per_customer':ratio(dot(frame.post_count),total),
        'future_sessions_per_active':ratio(dot(frame.post_count),dot(active)),
        'future_orders_per_session':ratio(dot(frame.post_orders),dot(frame.post_count)),
        'past_buyer_mass':dot(prior),'future_buyer_mass':dot(buyer),'future_buyer_rate':ratio(dot(buyer),total),
        'repeat_buyer_mass':dot(prior&buyer),'repeat_rate_among_past_buyers':ratio(dot(prior&buyer),dot(prior)),
        'no_future_session_mass':dot(~active),'past_and_future_orders_zero_mass':dot(~prior&~buyer)}


def transitions(frame,weights=None):
    w=np.ones(len(frame)) if weights is None else np.asarray(weights,float)
    past=np.array([v.count_class(int(n)) for n in frame.pre_count]);future=np.array([v.count_class(int(n)) for n in frame.post_count])
    matrix=np.zeros((7,7));np.add.at(matrix,(past,future),w)
    sums=matrix.sum(axis=1);conditional=np.divide(matrix,sums[:,None],out=np.zeros_like(matrix),where=sums[:,None]>0)
    assert np.isclose(matrix.sum(),w.sum())
    return {'count_bin_labels':list(COUNT_LABELS),'customer_mass':matrix.tolist(),'future_given_past':conditional.tolist()}


def canonical_counts(frame,weights=None):
    w=np.ones(len(frame)) if weights is None else np.asarray(weights,float)
    if w.shape!=(len(frame),) or not np.isfinite(w).all() or (w<0).any():raise ValueError('invalid diagnostic weights')
    if not frame.response_type.isin(TYPE_NAMES).all():raise ValueError('unknown canonical response type')
    probabilities=frame[[f'canonical_probability_{kind}' for kind in TYPE_NAMES]].to_numpy(float)
    if (not np.isfinite(probabilities).all() or ((probabilities<0)|(probabilities>1)).any()
            or not np.allclose(probabilities.sum(axis=1),1.,rtol=0,atol=1e-10)):
        raise ValueError('customer canonical probabilities must remain normalized')
    result={}
    for j,kind in enumerate(TYPE_NAMES):
        actual=float(w@(frame.response_type.eq(kind).to_numpy(float)));expected=float(w@probabilities[:,j])
        sd=float(np.sqrt((w*w)@(probabilities[:,j]*(1-probabilities[:,j]))))
        result[kind]={'actual_mass':actual,'expected_mass_from_customer_probabilities':expected,
            'actual_share':ratio(actual,w.sum()),'expected_share':ratio(expected,w.sum()),
            'conditional_sampling_sd_mass':sd,'standardized_sampling_residual':ratio(actual-expected,sd)}
    return result


def conditional_gaussian_parameters(shopping,gmm):
    """Inspect the exact runtime closure with a deterministic spy, without drawing any data."""
    from simulate.v4.irl.conditional_return import prepare_conditional_return
    class Spy:
        def __init__(self,index):self.index=index;self.probabilities=None;self.mean=None;self.scale=None
        def choice(self,size,p):self.probabilities=np.asarray(p);return self.index
        def normal(self,mean,scale):self.mean=float(mean);self.scale=float(scale);return mean
    latent=shopping['latent_shopping']
    draw=prepare_conditional_return(gmm,latent['component_offsets'],latent['return_activity']['component_logit_offsets'],
                                   available_actions=latent['encoder'].get('available_actions'))
    result={}
    for actor in range(len(latent['mixture_weights'])):
        spy=Spy(0);fallback=draw(actor,spy)
        if spy.probabilities is None:
            result[str(actor)]={'gmm_covered':False,'fallback_return_offset':float(fallback),'gaussian_weights':None}
            continue
        means=[];scales=[]
        for index in range(len(gmm['mixture_weights'])):
            probe=Spy(index);draw(actor,probe)
            means.append(probe.mean);scales.append(probe.scale)
        weights=spy.probabilities;mean=float(weights@means)
        variance=float(weights@(np.square(scales)+np.square(means))-mean**2)
        result[str(actor)]={'gmm_covered':True,'gaussian_weights':weights.tolist(),
            'conditional_gaussian_means':means,'conditional_gaussian_scales':scales,
            'return_mean':mean,'return_sd':float(np.sqrt(max(0,variance)))}
    return result


def gaussian_responsibilities(frame,shopping,gmm,parameters):
    """Soft posterior conditional on actor and observed return; uncovered fallbacks are excluded."""
    actors=frame.latent_reward_component.astype(int).to_numpy();posterior=np.zeros((len(frame),len(gmm['mixture_weights'])))
    covered=np.zeros(len(frame),dtype=bool)
    actual=frame[['canonical_irl_view','canonical_irl_cart','canonical_irl_remove','canonical_irl_purchase']].to_numpy(float)
    assert np.allclose(actual,np.asarray(shopping['latent_shopping']['component_offsets'])[actors])
    assert np.allclose(frame.canonical_irl_return_logit,frame.conditional_return_logit_offset)
    for actor in np.unique(actors):
        block=parameters[str(actor)];mask=actors==actor
        if not block['gmm_covered']:continue
        means=np.asarray(block['conditional_gaussian_means']);scales=np.asarray(block['conditional_gaussian_scales'])
        residual=frame.loc[mask,'conditional_return_logit_offset'].to_numpy()[:,None]
        with np.errstate(divide='ignore'):
            scores=np.log(block['gaussian_weights'])-np.log(scales)-.5*np.square((residual-means)/scales)
        posterior[mask]=np.exp(scores-logsumexp(scores,axis=1)[:,None]);covered[mask]=True
    assert np.allclose(posterior[covered].sum(axis=1),1)
    return posterior,covered


def replay_private_draws(frame,seed,shopping,canonical,gmm):
    """Replay only existing accepted customers' auxiliary draws; no history or customers are generated."""
    from simulate.v4.irl.conditional_return import prepare_conditional_return
    from simulate.v4.simulator.population_response import sample_response
    class Capture:
        def __init__(self,rng):self.rng=rng;self.chosen=None
        def choice(self,*args,**kwargs):self.chosen=int(self.rng.choice(*args,**kwargs));return self.chosen
        def normal(self,*args,**kwargs):return self.rng.normal(*args,**kwargs)
    def auxiliary(uid,kind):
        key=json.dumps(['source-event-stream-v1',seed,uid,kind]).encode()
        return np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8],'big'))
    latent=shopping['latent_shopping'];draw=prepare_conditional_return(gmm,latent['component_offsets'],
        latent['return_activity']['component_logit_offsets'],available_actions=latent['encoder'].get('available_actions'))
    chosen=[];matches=[];canonical_matches=[];differences=[]
    for row in frame.itertuples():
        if not row.source_profile_id.startswith('SYN'):raise ValueError('auxiliary replay needs the actual synthetic candidate index')
        candidate_index=int(row.source_profile_id.removeprefix('SYN'))
        key=f'{row.private_customer_id}:{candidate_index}'
        capture=Capture(auxiliary(key,'conditional_return'))
        value=draw(int(row.latent_reward_component),capture)
        assert value==row.conditional_return_logit_offset,'Exact replay failed; do not claim recovered Gaussian indices'
        chosen.append(capture.chosen);matches.append(value==row.conditional_return_logit_offset)
        differences.append(abs(value-row.conditional_return_logit_offset))
        coefficients=[row.canonical_irl_view,row.canonical_irl_cart,row.canonical_irl_remove,
                      row.canonical_irl_purchase,row.canonical_irl_return_logit]
        response=sample_response(canonical,coefficients,row.home_persona,auxiliary(key,'canonical_type'))
        canonical_matches.append(response['canonical_type']==row.response_type)
    valid=all(matches);counts=[chosen.count(index) for index in range(len(gmm['mixture_weights']))] if valid else None
    report={'all_return_offsets_match_exactly':valid,'matched_return_offsets':sum(matches),
        'maximum_absolute_return_offset_difference':max(differences),'actual_gmm_component_counts':counts,
        'outside_gmm_fallback_customers':chosen.count(None) if valid else None,
        'all_canonical_hard_draws_match':all(canonical_matches),'matched_canonical_draws':sum(canonical_matches),
        'recipe':"auxiliary_rng(f'{customer_id}:{int(source_profile_id.removeprefix(SYN))}', kind); JSON ['source-event-stream-v1',seed,uid,kind], SHA256 first8bytes big-endian; default_rng; same prepare_conditional_return",
        'engine_recipe_source_sha256':v.sha(ROOT/'src/simulate/v4/simulator/engine.py'),
        'scope':'Deterministic replay of the existing 1000 accepted latent draws only; no rollout, new customers, history, fitting or random replacement.'}
    if valid:frame['recovered_actual_gmm_component']=pd.array(chosen,dtype='Int64')
    return report


def _self_check():
    frame=pd.DataFrame({'pre_count':[1,2,3,4],'post_count':[0,1,2,0],
                        'pre_orders':[0,1,1,0],'post_orders':[0,1,0,0]})
    result=metrics(frame)
    assert result['future_activity_rate']==.5 and result['future_sessions_per_active']==1.5
    assert result['future_buyer_rate']==.25 and result['repeat_rate_among_past_buyers']==.5
    assert metrics(frame,np.array([0,1,0,0]))['repeat_rate_among_past_buyers']==1.
    weighted=metrics(frame,np.array([.1,.2,.3,.4]))
    assert np.isclose(weighted['future_sessions_per_active'],1.6)
    assert np.isclose(weighted['repeat_rate_among_past_buyers'],.4)
    assert sum(map(sum,transitions(frame)['customer_mass']))==4
    probabilities=pd.DataFrame({'response_type':['ST','P'],'canonical_probability_ST':[.25,.75],
        'canonical_probability_P':[.25,.25],'canonical_probability_SD':[.25,0.],'canonical_probability_LC':[.25,0.]})
    result=canonical_counts(probabilities,np.array([.5,1.5]))
    assert np.isclose(result['ST']['expected_mass_from_customer_probabilities'],1.25)
    assert np.isclose(result['ST']['conditional_sampling_sd_mass']**2,.46875)
    assert result['ST']['actual_mass']==.5 and result['P']['actual_mass']==1.5
    assert np.isclose(sum(row['expected_mass_from_customer_probabilities'] for row in result.values()),2.)
    invalid=probabilities.copy();invalid.loc[0,'canonical_probability_ST']+=1e-6
    for values,weights in ((invalid,None),(probabilities.assign(response_type='unknown'),None),
                           (probabilities,[-1.,1.]),(probabilities,[np.nan,1.]),(probabilities,[1.])):
        try:canonical_counts(values,weights)
        except ValueError:pass
        else:raise AssertionError('malformed canonical diagnostic input was accepted')


def load_run(path,seed,shopping,canonical,gmm,alias):
    frame,evidence=v.cohort_from_dataset(path,seed=seed,customers=1000)
    ids=frame.index.astype(str).str.removeprefix(f'{seed}:')
    diagnostic=pd.read_parquet(path/'diagnostics.parquet').set_index('customer_id').reindex(ids)
    if diagnostic.home_persona.isna().any():raise ValueError('private diagnostics do not cover the requested cohort')
    for column in diagnostic:frame[column]=diagnostic[column].to_numpy()
    frame['private_customer_id']=ids
    frame['diagnostic_alias']=[f'{alias}-{i+1:04d}' for i in range(len(frame))]
    if 'timing_prior_session_count_4w' in frame:
        assert np.array_equal(frame.timing_prior_session_count_4w,frame.pre_count)
    groups=shopping['population']['home_groups'];total=sum(group['customers'] for group in groups.values())
    actors=frame.latent_reward_component.astype(int).to_numpy();birth=np.asarray(shopping['latent_shopping']['mixture_weights'])
    actual=np.bincount(actors,minlength=len(birth))/len(frame)
    group_prior=np.mean([groups[name]['component_probabilities'] for name in frame.home_persona],axis=0)
    transport=canonical['persona_transport'];names=transport['cluster_personas'];counts=np.asarray(transport['soft_customer_counts'])
    persona_given_actor=counts/counts.sum(axis=1)[:,None];soft=persona_given_actor[actors]
    assert np.allclose(soft.sum(axis=1),1.) and np.allclose(soft.mean(axis=0),actual@persona_given_actor)
    conditional=conditional_gaussian_parameters(shopping,gmm)
    gaussian,covered=gaussian_responsibilities(frame,shopping,gmm,conditional)
    replay=replay_private_draws(frame,seed,shopping,canonical,gmm)
    report={'run':str(path),'seed':seed,'customers':len(frame),'evidence':evidence,
        'overall':metrics(frame),'count_transitions':transitions(frame),
        'home_group':{name:{'hard_count':int(frame.home_persona.eq(name).sum()),
            'selected_cohort_share':float(frame.home_persona.eq(name).mean()),'birth_draw_prior':group['customers']/total,
            'behavior':metrics(frame.loc[frame.home_persona.eq(name)]),
            'count_transitions':transitions(frame.loc[frame.home_persona.eq(name)])} for name,group in groups.items()},
        'shopping_actor':{'birth_global_prior':birth.tolist(),'prior_weighted_by_observed_home_groups':group_prior.tolist(),
            'selected_hard_counts':np.bincount(actors,minlength=len(birth)).tolist(),'selected_hard_shares':actual.tolist(),
            'behavior':{str(k):metrics(frame.loc[actors==k]) for k in range(len(birth))}},
        'source_persona_soft_transport':{'persona_names':names,'persona_given_actor':persona_given_actor.tolist(),
            'training_soft_shares':(counts.sum(axis=0)/counts.sum()).tolist(),
            'current_actor_mix_expected_soft_shares':(actual@persona_given_actor).tolist(),
            'soft_mass':dict(zip(names,soft.sum(axis=0).tolist())),
            'behavior':{name:metrics(frame,soft[:,j]) for j,name in enumerate(names)},
            'canonical':{name:canonical_counts(frame,soft[:,j]) for j,name in enumerate(names)}},
        'gmm':{'hard_sampled_index_exported':False,'raw_gmm_mixture_prior':gmm['mixture_weights'],
            'exact_existing_draw_replay':replay,
            'conditional_parameters_by_actor_from_exact_runtime_spy':conditional,
            'covered_customers':int(covered.sum()),'outside_gmm_fallback_customers':int((~covered).sum()),
            'soft_posterior_mass_given_exported_coefficients':gaussian.sum(axis=0).tolist(),
            'soft_posterior_shares':(gaussian.sum(axis=0)/covered.sum()).tolist() if covered.any() else None,
            'component_return_means':np.asarray(gmm['means'])[:,-1].tolist(),
            'observed_return_offsets':{'mean':float(frame.conditional_return_logit_offset.mean()),
                'sd':float(frame.conditional_return_logit_offset.std(ddof=0)),
                'by_hard_actor':{str(k):{'n':int((actors==k).sum()),
                    'mean':float(frame.loc[actors==k,'conditional_return_logit_offset'].mean()) if (actors==k).any() else None,
                    'sd':float(frame.loc[actors==k,'conditional_return_logit_offset'].std(ddof=0)) if (actors==k).any() else None}
                    for k in range(len(birth))}}},
        'canonical_hard_vs_exact_conditional_expectation':canonical_counts(frame)}
    for j,name in enumerate(names):frame[f'persona_soft_{name}']=soft[:,j]
    for j in range(gaussian.shape[1]):frame[f'gmm_soft_{j}']=gaussian[:,j]
    chosen=list(frame.post_count.nlargest(5).index)
    chosen+=list(frame.loc[frame.post_count.eq(0)].pre_count.nlargest(5).index)
    chosen+=list(frame.loc[frame.pre_orders.gt(0)&frame.post_orders.eq(0)].pre_orders.nlargest(5).index)
    columns=['diagnostic_alias','home_persona','latent_reward_component','response_type','pre_count','post_count','pre_orders','post_orders',
             *[f'persona_soft_{name}' for name in names]]
    report['individual_examples']=frame.loc[list(dict.fromkeys(chosen)),columns].to_dict('records')
    ordered=np.sort(frame.post_count.to_numpy())[::-1]
    report['post4w_session_concentration']={'maximum_one_customer':int(ordered[0]),
        'top1_session_share':ratio(ordered[:1].sum(),ordered.sum()),
        'top5_session_share':ratio(ordered[:5].sum(),ordered.sum()),
        'top10_session_share':ratio(ordered[:10].sum(),ordered.sum())}
    return frame,report


def markdown(report):
    lines=['# Final 1,000-customer persona diagnostic','',
        'Post-hoc descriptive analysis after final outcomes were opened. The original failed W1 gate is unchanged; this is not promotion evidence.','',
        'Home groups, hard shopping actors, Gaussian components, transported source personas, and canonical response types are different variables. P0–P3 below are soft transported weights, not hard customer labels.','',
        'Birth mixture priors are not the expected mixture after selecting customers with 13 weeks of history and prior-four-week activity. Actor/return traits affect that selection.','']
    for label,run in report['runs'].items():
        overall=run['overall'];lines += [f'## {label} (seed {run["seed"]})','',
            f'1,000 customers; future activity {overall["future_activity_rate"]:.1%}; sessions per active {overall["future_sessions_per_active"]:.3f}; buyer rate {overall["future_buyer_rate"]:.1%}; repeat among past buyers {overall["repeat_rate_among_past_buyers"]:.1%}.','',
            f'Maximum individual future count {run["post4w_session_concentration"]["maximum_one_customer"]}; the top five customers contribute {run["post4w_session_concentration"]["top5_session_share"]:.1%} of future sessions.','',
            '| Hard home group | Count | Selected share | Birth prior | Future activity | Sessions/active | Buyer | Repeat |',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
        for name,data in run['home_group'].items():
            m=data['behavior'];fmt=lambda value:f'{value:.1%}' if value is not None else 'NA'
            lines.append(f'| {name} | {data["hard_count"]} | {data["selected_cohort_share"]:.1%} | {data["birth_draw_prior"]:.1%} | {fmt(m["future_activity_rate"])} | {m["future_sessions_per_active"] or 0:.2f} | {fmt(m["future_buyer_rate"])} | {fmt(m["repeat_rate_among_past_buyers"])} |')
        lines += ['', '| Hard actor | Count | Selected share | Birth prior | Home-group weighted proposal prior | Future activity | Sessions/active |',
            '|---|---:|---:|---:|---:|---:|---:|']
        actor=run['shopping_actor']
        for k,n in enumerate(actor['selected_hard_counts']):
            m=actor['behavior'][str(k)]
            activity=f'{m["future_activity_rate"]:.1%}' if m['future_activity_rate'] is not None else 'NA'
            frequency=f'{m["future_sessions_per_active"]:.2f}' if m['future_sessions_per_active'] is not None else 'NA'
            lines.append(f'| {k} | {n} | {actor["selected_hard_shares"][k]:.1%} | {actor["birth_global_prior"][k]:.1%} | {actor["prior_weighted_by_observed_home_groups"][k]:.1%} | {activity} | {frequency} |')
        lines += ['', '| Actor | Exact conditional Gaussian weights | Conditional return mean / SD | Selected observed return mean / SD |',
                  '|---|---|---|---|']
        for k,data in run['gmm']['conditional_parameters_by_actor_from_exact_runtime_spy'].items():
            observed=run['gmm']['observed_return_offsets']['by_hard_actor'][k]
            if data['gmm_covered']:
                weights=', '.join(f'{p:.5g}' for p in data['gaussian_weights'])
                sample=f'{observed["mean"]:.5f} / {observed["sd"]:.5f}' if observed['n'] else 'No selected customer'
                lines.append(f'| {k} | {weights} | {data["return_mean"]:.5f} / {data["return_sd"]:.5f} | {sample} |')
            else:lines.append(f'| {k} | Outside coverage: deterministic fallback | {data["fallback_return_offset"]} | Excluded from Gaussian responsibilities |')
        lines += ['', '| Source persona (soft) | Expected mass from current actor mix | Share | Activity | Sessions/active | Buyer | Repeat |',
                  '|---|---:|---:|---:|---:|---:|---:|']
        soft=run['source_persona_soft_transport']
        for name in soft['persona_names']:
            m=soft['behavior'][name]
            lines.append(f'| {name} | {soft["soft_mass"][name]:.2f} | {soft["soft_mass"][name]/1000:.2%} | {(m["future_activity_rate"] or 0):.1%} | {m["future_sessions_per_active"] or 0:.2f} | {(m["future_buyer_rate"] or 0):.1%} | {(m["repeat_rate_among_past_buyers"] or 0):.1%} |')
        lines += ['', '| Canonical hard type | Actual count | Sum of customer probabilities | Conditional sampling SD | Standardized residual |','|---|---:|---:|---:|---:|']
        for kind,data in run['canonical_hard_vs_exact_conditional_expectation'].items():
            lines.append(f'| {kind} | {data["actual_mass"]:.0f} | {data["expected_mass_from_customer_probabilities"]:.2f} | {data["conditional_sampling_sd_mass"]:.2f} | {data["standardized_sampling_residual"] or 0:.2f} |')
        lines += ['', 'No Gaussian hard sampled index is exported. Gaussian soft shares conditioned on actual exported coefficients: '+', '.join(f'{i}: {p:.2%}' for i,p in enumerate(run['gmm']['soft_posterior_shares']))+'.','',
                  'Raw GMM density mixture prior: '+', '.join(f'{p:.2%}' for p in run['gmm']['raw_gmm_mixture_prior'])+'. Actual index draws are conditioned on the shopping actor coefficients, and the accepted customer cohort is additionally conditioned on eligibility.','',
                  'Deterministic replay of existing auxiliary draws: '+str(run['gmm']['exact_existing_draw_replay']['matched_return_offsets'])+'/1000 return offsets match exactly; recovered GMM component counts '+str(run['gmm']['exact_existing_draw_replay']['actual_gmm_component_counts'])+'. No new customers or histories were generated.','',
                  '| Local alias | Home group | Actor | Canonical | Past→future sessions | Past→future orders |','|---|---|---:|---|---:|---:|']
        for row in run['individual_examples']:
            lines.append(f'| {row["diagnostic_alias"]} | {row["home_persona"]} | {row["latent_reward_component"]} | {row["response_type"]} | {row["pre_count"]}→{row["post_count"]} | {row["pre_orders"]}→{row["post_orders"]} |')
        lines.append('')
    lines += ['## Deterministic canonical-fit approximation','',
        'These held-out expected probabilities and residuals are saved model-fit errors, separate from one-run canonical sampling noise. Type order: ST, P, SD, LC.','',
        '| Persona | Target | Held-out expected | Maximum absolute error (pp) |','|---|---|---|---:|']
    for name,data in report['saved_model_persona_approximation'].items():
        vector=lambda values:', '.join(f'{x:.4f}' for x in values)
        lines.append(f'| {name} | {vector(data["target_probabilities"])} | {vector(data["holdout_expected_probabilities"])} | {100*data["holdout_max_absolute_error"]:.3f} |')
    return '\n'.join(lines)+'\n'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs',type=Path,required=True,help='Existing inputs_1000.json with exactly one baseline_seed_map pair')
    parser.add_argument('--output',type=Path,required=True,help='New local diagnostic output directory; does not replace validation reports')
    args=parser.parse_args();inputs=json.loads(args.inputs.read_text())
    pairs=inputs.get('baseline_seed_map',{})
    if len(pairs)!=1:raise ValueError('select exactly one existing candidate/baseline pair; do not open unused runs')
    candidate_seed,baseline_seed=next(iter(pairs.items()));candidate_seed=int(candidate_seed);baseline_seed=int(baseline_seed)
    if (Path(inputs['candidate_root'])/'simulator').resolve()!=ROOT:
        raise ValueError('diagnostic code and the declared frozen candidate model root differ')
    _self_check()
    output=args.output;output.mkdir(exist_ok=True,parents=True)
    shopping=json.loads((ROOT/'src/simulate/v4/config/population_shopping.json').read_text())
    canonical=json.loads((ROOT/'src/simulate/v4/config/population_canonical.json').read_text())
    gmm=json.loads((ROOT/'src/simulate/v4/config/population_gmm.json').read_text())
    for name in ('population_shopping.json','population_canonical.json','population_gmm.json'):
        if v.sha(ROOT/'src/simulate/v4/config'/name)!=v.sha(Path(inputs['baseline_root'])/'simulator/src/simulate/v4/config'/name):
            raise ValueError('the requested comparison must use the same frozen latent basis')
    report={'scope':'Post-hoc diagnosis only; original failed W1 gate and frozen runtime remain unchanged.',
        'runs':{},'saved_model_persona_approximation':canonical['personas'],
        'model_sha256':{name:v.sha(ROOT/'src/simulate/v4/config'/name) for name in
                        ('population_shopping.json','population_canonical.json','population_gmm.json')},
        'diagnostic_inputs_sha256':v.sha(args.inputs),'diagnostic_script_sha256':v.sha(__file__),
        'definitions':{'hard_home_group':'Sampled synthetic behavioral home group; not a P0-P3 cluster.',
            'hard_actor':'Persistent sampled shopping latent component.',
            'source_persona':'P(persona|actor) from row-normalized frozen soft_customer_counts; never an argmax customer label.',
            'gmm':'Soft posterior given exported 5D coefficients; actual Gaussian sampled component ID is not exported.',
            'canonical':'One hard initial ST/P/SD/LC sample; compare it to the exact per-customer probability vectors.',
            'expected_mixture':'Birth/global and home-group proposal priors are not the mixture conditional on passing customer eligibility.',
            'comparison':'Different seeds and selected customers; not paired individuals or a promotion test.'}}
    for label,path,seed in [('candidate_final1000',Path(inputs['candidate_runs'][str(candidate_seed)]),candidate_seed),
                             ('cached_baseline',Path(inputs['baseline_runs'][str(candidate_seed)]),baseline_seed)]:
        frame,evidence=load_run(path,seed,shopping,canonical,gmm,label)
        report['runs'][label]=evidence
        frame.to_parquet(output/f'{label}.private_customers.parquet',index=True)
    (output/'aggregate.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    (output/'findings.md').write_text(markdown(report))
    print(json.dumps({'output':str(output),'runs':{k:{'overall':d['overall'],
        'home_groups':{g:v['hard_count'] for g,v in d['home_group'].items()},
        'actors':d['shopping_actor']['selected_hard_counts'],
        'soft_personas':d['source_persona_soft_transport']['soft_mass'],
        'canonical':d['canonical_hard_vs_exact_conditional_expectation']}
        for k,d in report['runs'].items()}},indent=2))


if __name__=='__main__':main()
