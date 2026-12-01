"""Fit source-observed latent type effects; no generated customer trials."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np,pandas as pd
from analysis.uplift import type_effect as fit
from simulate.v4.configuration import load_config,POPULATION_CONFIG
from simulate.v4.simulator.population_effect import validate_effect


def write(path,value):Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def run(stage,output):
    output=Path(output);protocol=json.loads((output/'protocol.json').read_text());source=protocol['source_paths_private'];config=load_config(POPULATION_CONFIG)['source_simulation'];read=lambda p:json.loads(Path(p).read_bytes());canonical=read(config['canonical_type_model_path']);shopping=read(config['model_path']);gmm=read(config['reward_gmm_model_path'])
    if stage=='extract':
        if (output/'train_context.private.npz').exists():raise ValueError('sourcecontexts already preserved; reuse rather thanreextract')
        bridge=fit.fit_bridge(source['cosmetics'],Path('artifacts/cart_price_20261130/private_actor_persona_posteriors.parquet'),canonical,shopping,gmm);write(output/'bridge.json',bridge)
        anchors=[pd.Timestamp(protocol['training_anchor']),pd.Timestamp(protocol['validation_anchor'])];records,audit=fit.extract_records(Path(source['online']),anchors,output);counts={}
        for phase,anchor in zip(('train','validation'),anchors):
            context=fit.make_context(records,anchor,phase,bridge,audit);np.savez_compressed(output/f'{phase}_context.private.npz',**context);counts[phase]={'users':len(context['user_id']),'treated':int(context['treated'].sum()),'bridge_supported':int(context['support'].sum())}
        write(output/'source_ready.json',counts);print(json.dumps(counts),flush=True);return
    bridge=read(output/'bridge.json');protocol_sha=fit.file_sha(output/'protocol.json')
    if stage=='fit':
        if (output/'population_effect.json').exists():raise ValueError('preserve frozenfit; no implicitoverwrite')
        with np.load(output/'train_context.private.npz',allow_pickle=False)as saved:context={k:saved[k]for k in saved.files}
        model,control,report=fit.fit_head(context,canonical,shopping,gmm,bridge,protocol,protocol_sha)
        model['fit']['analysis_source_sha256']=fit.file_sha(fit.__file__);model['fit']['producer_sha256']=fit.file_sha(__file__);control['fit'].update(analysis_source_sha256=fit.file_sha(fit.__file__),producer_sha256=fit.file_sha(__file__))
        validate_effect(model);validate_effect(control);write(output/'population_effect.json',model);write(output/'control_effect.json',control);write(output/'fit_report.json',report);write(output/'head_frozen_before_validation.json',{'protocol_sha256':protocol_sha,'effect_sha256':fit.file_sha(output/'population_effect.json'),'control_sha256':fit.file_sha(output/'control_effect.json'),'analysis_source_sha256':fit.file_sha(fit.__file__),'producer_sha256':fit.file_sha(__file__)});print(json.dumps(report),flush=True);return
    if stage!='validate':raise ValueError('unknownstage')
    if (output/'source_validation_rows.parquet').exists():raise ValueError('sourceholdout alreadyopened; do notrerunselection')
    frozen=read(output/'head_frozen_before_validation.json')
    if frozen['effect_sha256']!=fit.file_sha(output/'population_effect.json')or frozen['analysis_source_sha256']!=fit.file_sha(fit.__file__):raise ValueError('head/codechangedafterfreeze')
    with np.load(output/'validation_context.private.npz',allow_pickle=False)as saved:context={k:saved[k]for k in saved.files}
    model=read(output/'population_effect.json');control=read(output/'control_effect.json');prediction=fit.predict_source(model,context);ablation=fit.predict_source(control,context);rows=[]
    for i,uid in enumerate(context['user_id']):
        if prediction['weight'][i]<=0:continue
        rows.append({'user_id':uid,'metric':'return','observed':int(context['return_y'][i]),'purchases':0,'clicks':0,'probability':float(prediction['return'][i]),'baseline_probability':float(prediction['baseline_return'][i]),'fitted_control_probability':float(ablation['return'][i]),'weight':float(prediction['weight'][i]),'source_context_row':i,'source_day':-1})
        for day in range(28):
            total=int(context['total'][i,day])
            if not total:continue
            purchases=int(context['buy'][i,day]);rows.append({'user_id':uid,'metric':'purchase','observed':None,'purchases':purchases,'clicks':total-purchases,'probability':float(prediction['purchase'][i,day]),'baseline_probability':float(prediction['baseline_purchase'][i,day]),'fitted_control_probability':float(ablation['purchase'][i,day]),'weight':float(prediction['weight'][i]),'source_context_row':i,'source_day':day})
    pd.DataFrame(rows).to_parquet(output/'source_validation_rows.parquet',index=False)
    write(output/'source_validation_inputs.json',{'effect_model':str((output/'population_effect.json').resolve()),'control_model':str((output/'control_effect.json').resolve()),'context':str((output/'validation_context.private.npz').resolve()),'source_rows':str((output/'source_validation_rows.parquet').resolve()),'effect_sha256':fit.file_sha(output/'population_effect.json'),'context_sha256':fit.file_sha(output/'validation_context.private.npz'),'source_rows_sha256':fit.file_sha(output/'source_validation_rows.parquet'),'protocol_sha256':protocol_sha})
    print(json.dumps({'validation_rows':len(rows),'validation_users':len({r['user_id']for r in rows}),'probabilities':'strictpast prior-marginal; no futurelabelposterior'}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',choices=('extract','fit','validate'),required=True);p.add_argument('--output',type=Path,default=Path('artifacts/tianchi_effect_head_20261130'));a=p.parse_args();run(a.stage,a.output)
