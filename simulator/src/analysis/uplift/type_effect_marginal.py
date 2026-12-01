"""TRAIN-CV regularized proper marginal type heads; version2 source recipe."""
from __future__ import annotations
from copy import deepcopy
from pathlib import Path
import hashlib,json
import numpy as np,pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from . import type_effect as base
from simulate.v4.simulator.population_effect import TYPE,effect_binding


def byte(uid,seed=193):return hashlib.sha256(f'{seed}:{uid}'.encode()).digest()[0]


def user_phase_v2(uid):
    value=byte(uid)
    return 'train' if value<153 else 'validation' if value<205 else None


def make_context_v2(records,anchor,phase,bridge,audit):
    if phase not in ('train','validation'):raise ValueError('unknown v2 source phase')
    records=records.loc[records.user_id.map(user_phase_v2).eq(phase)]
    candidates=set(records.loc[(records.action_code.eq(2)&records['at'].eq(anchor))|records.user_id.astype('int64').mod(100).eq(0),'user_id'])
    past=set(records.loc[records.action_code.isin([0,1])&records['at'].ge(anchor-pd.Timedelta(weeks=4))&records['at'].lt(anchor),'user_id'])
    audit.setdefault('dropped_no_past',{})[phase]=len(candidates-past)
    # window_features inner-joins strict-past behavior; both v2 phases are in v1's <205 partition.
    return base.make_context(records,anchor,'train',bridge,audit)

def take(context,index):return {k:v[index]for k,v in context.items()}

def fold(uid):return int.from_bytes(hashlib.sha256(f'197:{uid}'.encode()).digest()[:8],'big')%5


def nuisance(context,mode):
    x=context['features'];mean=x.mean(axis=0);scale=x.std(axis=0);scale=np.where(scale>1e-8,scale,1.);z=(x-mean)/scale;propensity=LogisticRegression(C=1.,max_iter=300).fit(z,context['treated']);e=propensity.predict_proba(z)[:,1];weight=np.where(context['treated'],1-e,e)*context['support']*(e>=.05)*(e<=.95);design=np.column_stack([np.ones(len(x)),z]);zero=context['return_dose']==0 if mode=='E0'else np.ones(len(x),bool);ret,ra=base.fit_binomial(design,context['return_y'],np.ones(len(x)),weight*zero)
    days=context['total'].shape[1];counts=context['total'];peruser=counts.sum(axis=1);normalize=np.divide(weight,peruser,out=np.zeros_like(weight),where=peruser>0);zero=context['dose']==0 if mode=='E0'else np.ones(counts.shape,bool)
    purchase,pa=base.fit_binomial(np.repeat(design,days,axis=0),context['buy'].ravel(),counts.ravel(),np.repeat(normalize,days)*zero.ravel())
    if not pa['success']or not ra['success']:raise ValueError(f'{mode} source nuisance optimizer failed: purchase={pa}, return={ra}')
    return {'feature_mean':mean.tolist(),'feature_scale':scale.tolist(),'propensity_intercept':float(propensity.intercept_[0]),'propensity_coef':propensity.coef_[0].tolist(),'purchase_baseline_coef':purchase.tolist(),'return_baseline_coef':ret.tolist(),'nuisance_fit':{'purchase':pa,'return':ra},'mode':mode}


def loss_gradient(parameters,context,theta,q,baseline,weight,outcome,regularization):
    head=np.asarray(parameters).reshape(2,6);z=np.column_stack([np.ones(len(theta)),theta]);eta=z@head.T;amp=np.logaddexp(0.,eta);damp=expit(eta);signed=np.column_stack([np.zeros(len(theta)),amp[:,0],-amp[:,1]]);q3=np.column_stack([q[:,0]+q[:,3],q[:,1],q[:,2]]);joint=context['theta_prior'][:,:,None]*q3[None]
    if outcome=='purchase':
        counts=context['total'].sum(axis=1);weight=np.where(counts>0,weight,0.);normalize=np.divide(1.,counts,out=np.zeros_like(counts),where=counts>0);days=range(context['total'].shape[1])
    else:normalize=np.ones(len(weight));days=[-1]
    den=max(weight.sum(),1e-12);value=0.;gradient=np.zeros((2,6))
    for day in days:
        observed=np.flatnonzero((weight>0)&(context['total'][:,day]>0))if day>=0 else np.flatnonzero(weight>0)
        if not len(observed):continue
        dose=context['dose'][observed,day]if day>=0 else context['return_dose'][observed];y=context['buy'][observed,day]if day>=0 else context['return_y'][observed];n=context['total'][observed,day]if day>=0 else np.ones(len(observed));prob=expit(baseline[observed,None,None]+dose[:,None,None]*signed[None]);p=np.sum(joint[observed]*prob,axis=(1,2));p=np.clip(p,1e-12,1-1e-12);w=weight[observed]*normalize[observed];value+=float(w@(-y*np.log(p)-(n-y)*np.log1p(-p)))/den;residual=w*(n*p-y)/(p*(1-p))/den
        for k,sign in ((0,1.),(1,-1.)):
            response=np.einsum('i,ij,ij,i->j',residual,joint[observed,:,k+1],prob[:,:,k+1]*(1-prob[:,:,k+1]),dose)*sign*damp[:,k];gradient[k]+=response@z
    delta=amp[:,0]-amp[:,1];value+=.5*regularization*(np.square(amp).sum(axis=1).mean()+np.square(delta).mean()+np.square(head[:,1:]).sum())
    pa=np.column_stack([amp[:,0]+delta,amp[:,1]-delta])*regularization/len(theta)*damp;gradient+=pa.T@z;gradient[:,1:]+=regularization*head[:,1:]
    return value,gradient.ravel()


def optimize(context,bridge,canonical,nu,outcome,regularization):
    theta=(np.asarray(bridge['theta_support'])-np.asarray(canonical['latent_mean']))/np.asarray(canonical['latent_scale']);q=np.asarray(bridge['q_support']);bp,br,weight,_=base.context_logits(context,nu);active=np.flatnonzero(weight>0);small=take(context,active);b=(bp if outcome=='purchase'else br)[active];w=weight[active];initial=np.zeros((2,6));initial[:,0]=np.log(np.expm1(.1));fun=lambda p:loss_gradient(p,small,theta,q,b,w,outcome,regularization);result=minimize(fun,initial.ravel(),jac=True,method='L-BFGS-B',options={'maxiter':150,'ftol':1e-9,'gtol':1e-6});return result


def fit_control(context,canonical,bridge,nu,outcome,regularization):
    theta=(np.asarray(bridge['theta_support'])-np.asarray(canonical['latent_mean']))/np.asarray(canonical['latent_scale']);q=np.asarray(bridge['q_support']);bp,br,weight,_=base.context_logits(context,nu);active=np.flatnonzero(weight>0);small=take(context,active);baseline=(bp if outcome=='purchase'else br)[active]
    def objective(shared):
        parameters=np.zeros((2,6));parameters[:,0]=shared[0]
        value,gradient=loss_gradient(parameters.ravel(),small,theta,q,baseline,weight[active],outcome,regularization)
        return value,np.array([gradient.reshape(2,6)[:,0].sum()])
    return minimize(objective,np.array([np.log(np.expm1(.1))]),jac=True,method='L-BFGS-B',options={'maxiter':150,'ftol':1e-9,'gtol':1e-6})


def model_with_head(bridge,canonical,nu,outcome,parameters):
    values=np.asarray(parameters).reshape(2,6);heads={name:{kind:{'intercept':-50.,'weights':[0.]*5}for kind in ('P','SD')}for name in ('purchase','return')};heads[outcome]={kind:{'intercept':float(values[k,0]),'weights':values[k,1:].tolist()}for k,kind in enumerate(('P','SD'))}
    return {'theta_mean':canonical['latent_mean'],'theta_scale':canonical['latent_scale'],'heads':heads,'source_model':{'bridge':bridge,'nuisance':nu}}


def losses(context,prediction,outcome):
    weight=prediction['weight'];p=np.clip(prediction[outcome],1e-12,1-1e-12)
    if outcome=='return':y=context['return_y'];values=-y*np.log(p)-(1-y)*np.log1p(-p);valid=weight>0
    else:
        total=context['total'].sum(axis=1);values=np.divide((-context['buy']*np.log(p)-(context['total']-context['buy'])*np.log1p(-p)).sum(axis=1),total,out=np.zeros(len(total)),where=total>0);valid=(weight>0)&(total>0)
    return values[valid]


def fit_cv(context,canonical,bridge):
    assignments=np.array([fold(uid)for uid in context['user_id']]);cache={};baseline_reports=[];chosen_modes={};lambda_reports=[];selected={}
    for f in range(5):
        train=take(context,assignments!=f);valid=take(context,assignments==f)
        for mode in ('E0','ALL'):
            nu=nuisance(train,mode);cache[(f,mode)]=(train,valid,nu)
            prediction=base.predict_source(model_with_head(bridge,canonical,nu,'purchase',np.array([-50.,0,0,0,0,0]*2)),valid)
            for outcome in ('purchase','return'):
                prediction[outcome]=prediction['baseline_'+outcome];values=losses(valid,prediction,outcome);baseline_reports.append({'fold':f,'mode':mode,'outcome':outcome,'users':len(values),'loss_sum':float(values.sum()),'mean_nll':float(values.mean())})
    for outcome in ('purchase','return'):
        means={mode:sum(r['loss_sum']for r in baseline_reports if r['mode']==mode and r['outcome']==outcome)/sum(r['users']for r in baseline_reports if r['mode']==mode and r['outcome']==outcome)for mode in ('E0','ALL')};chosen_modes[outcome]=min(means,key=lambda mode:(means[mode],mode!='ALL'))
        for reg in (.0001,.001,.01):
            for f in range(5):
                train,valid,nu=cache[(f,chosen_modes[outcome])];result=optimize(train,bridge,canonical,nu,outcome,reg);prediction=base.predict_source(model_with_head(bridge,canonical,nu,outcome,result.x),valid);values=losses(valid,prediction,outcome);lambda_reports.append({'fold':f,'outcome':outcome,'lambda':reg,'users':len(values),'loss_sum':float(values.sum()),'mean_nll':float(values.mean()),'optimizer_success':bool(result.success),'iterations':int(result.nit)})
        means={reg:sum(r['loss_sum']for r in lambda_reports if r['lambda']==reg and r['outcome']==outcome)/sum(r['users']for r in lambda_reports if r['lambda']==reg and r['outcome']==outcome)for reg in (.0001,.001,.01)};selected[outcome]=min(means,key=lambda reg:(means[reg],-reg))
    full={mode:nuisance(context,mode)for mode in set(chosen_modes.values())};nu=deepcopy(full[chosen_modes['purchase']]);nu['return_baseline_coef']=full[chosen_modes['return']]['return_baseline_coef'];nu['nuisance_fit']['return']=full[chosen_modes['return']]['nuisance_fit']['return'];nu['nuisance_modes']=chosen_modes;parameters={};results={}
    for outcome in ('purchase','return'):
        result=optimize(context,bridge,canonical,nu,outcome,selected[outcome]);parameters[outcome]=result.x;results[outcome]={'success':bool(result.success),'objective':float(result.fun),'iterations':int(result.nit),'message':str(result.message)}
    return parameters,nu,{'baseline_cv':baseline_reports,'head_cv':lambda_reports,'selected_nuisance_modes':chosen_modes,'selected_lambda':selected,'final_optimizers':results}


def fitted_objective(model,context):
    bridge=model['source_model']['bridge'];theta=(np.asarray(bridge['theta_support'])-np.asarray(model['theta_mean']))/np.asarray(model['theta_scale']);q=np.asarray(bridge['q_support']);bp,br,weight,_=base.context_logits(context,model['source_model']['nuisance']);values=[];grad=[]
    for outcome,baseline in (('purchase',bp),('return',br)):
        parameters=np.array([[model['heads'][outcome][kind]['intercept'],*model['heads'][outcome][kind]['weights']]for kind in ('P','SD')]).ravel();value,g=loss_gradient(parameters,context,theta,q,baseline,weight,outcome,model['fit']['selected_lambda'][outcome]);values.append(value);grad.extend(g)
    return float(sum(values)),np.asarray(grad)


def build_models(context,canonical,shopping,gmm,bridge,protocol,protocol_sha,parameters,nu,report,producer_path):
    """Bind independently fitted marginal heads and their shared-amplitude diagnostic."""
    _,_,weight,e=base.context_logits(context,nu)
    heads={outcome:model_with_head(bridge,canonical,nu,outcome,parameters[outcome])['heads'][outcome]for outcome in ('purchase','return')}
    model={'schema_version':1,'type':TYPE,'parameter_names':canonical['parameter_names'],'theta_mean':canonical['latent_mean'],'theta_scale':canonical['latent_scale'],'heads':heads,'binding':effect_binding(canonical,shopping,gmm),'kernel':'sqrt(sum(max(0,1-floor(age_days/7)/5)^2))',
      'fit':{'status':'fitted','recipe':'marginal_v2','protocol_sha256':protocol_sha,'raw_source_sha256':protocol['raw_online_sha256'],'analysis_source_sha256':base.file_sha(__file__),'base_analysis_source_sha256':base.file_sha(base.__file__),'producer_sha256':base.file_sha(producer_path),'training_users':len(weight),'supported_overlap_users':int((weight>0).sum()),'purchase_records':int(context['total'][weight>0].sum()),'source_units':protocol['source_units'],'latent_types_observed':False,'individual_causal_identification':False,'optimizer_success':all(r['success']for r in report['final_optimizers'].values()),'optimizers':deepcopy(report['final_optimizers']),'selected_lambda':deepcopy(report['selected_lambda']),'nuisance_modes':deepcopy(report['selected_nuisance_modes']),'source_user_split':protocol['user_split'],'source_training_anchor':protocol['training_anchor'],'source_validation_anchor':protocol['validation_anchor'],'objective_replay_function':'fitted_objective'},
      'transport_assumptions':['Tianchi theta and canonical types are unobserved; strict-past soft feature/persona/actor mixture and fixed q are nuisance priors, not fabricated labels.','Purchase versus click odds transfer to runtime purchase/view conditional odds under softmax/IIA; full5action purchaseprobability is not identified.','Recorded4w activity and anchor-time dose transport to native sessionSTART candidate gate is a measurement/dose-timing scenario assumption.','Sourceeffect pools all online receipt offers because discount/merchant are not fitted; transport to fixed10percent runtime is a scenario, not an identified10percent effect.','Later receipts within returnfollowup are unconditioned cointerventions; return prediction uses no future receiptfeatures.','Freshsourceholdout validates NEWhead coefficients conditional on pretrainedq/bridge that already used historicalTianchi/P1 aggregates; not untouchedpipeline or causalidentification.'],
      'source_model':{'bridge':bridge,'nuisance':nu}}
    model['fit']['objective']=fitted_objective(model,context)[0]
    control=deepcopy(model);control_results={}
    for outcome in ('purchase','return'):
        result=fit_control(context,canonical,bridge,nu,outcome,report['selected_lambda'][outcome])
        control['heads'][outcome]={kind:{'intercept':float(result.x[0]),'weights':[0.]*5}for kind in ('P','SD')}
        control_results[outcome]={'success':bool(result.success),'objective':float(result.fun),'iterations':int(result.nit),'message':str(result.message)}
    control['fit'].update(optimizer_success=all(r['success']for r in control_results.values()),optimizers=control_results,control='SharedP/SD2amplitude fitteddiagnostic; primarybaseline is NOEFFECT nuisance')
    control['fit']['objective']=fitted_objective(control,context)[0]
    report=deepcopy(report);theta=(np.asarray(bridge['theta_support'])-np.asarray(model['theta_mean']))/np.asarray(model['theta_scale']);amplitudes={}
    for outcome in ('purchase','return'):
        amplitudes[outcome]={}
        for kind,sign in (('P',1.),('SD',-1.)):
            row=heads[outcome][kind];values=sign*np.logaddexp(0.,row['intercept']+theta@np.asarray(row['weights']))
            amplitudes[outcome][kind]={name:float(fun(values))for name,fun in (('min',np.min),('mean',np.mean),('max',np.max))}
    x=context['features'];treated=context['treated'].astype(bool);variance=(x[treated].var(axis=0)+x[~treated].var(axis=0))/2;scale=np.sqrt(variance)
    def smd(weights):
        means=[np.average(x[group],axis=0,weights=weights[group])for group in (treated,~treated)]
        return np.divide(means[0]-means[1],scale,out=np.zeros_like(scale),where=scale>0).tolist()
    report.update(candidate_optimizer={'success':model['fit']['optimizer_success'],'objective':model['fit']['objective'],'outcomes':deepcopy(report['final_optimizers'])},control_optimizer={'success':control['fit']['optimizer_success'],'objective':control['fit']['objective'],'outcomes':control_results},signed_amplitudes=amplitudes,training_users=len(weight),overlap_users=int((weight>0).sum()),bridge_supported_users=int(context['support'].sum()),effective_n=float(weight.sum()**2/(weight@weight)),propensity_quantiles=np.quantile(e,[0,.05,.5,.95,1]).tolist(),covariate_smd={'features':[*bridge.get('features',[]),'log_prior_receipts'],'before':smd(np.ones(len(weight))),'overlap_weighted':smd(weight)},return_cointervention_users=int((context['later_receipts']>0).sum()),theta_support_rank=bridge['support_rank'],source_scope=protocol['pretrained_nuisance_limit'])
    return model,control,report


def verify_existing_source_fit_v2(inputs,protocol):
    """Verify the v2 freeze chain and replay reserved count/binary source rows."""
    import importlib.util
    from simulate.v4.simulator.population_effect import validate_effect
    root=Path(__file__).resolve().parents[3]
    directory=Path(inputs.get('source_effect_directory')or Path(inputs.get('effect_model','artifacts/tianchi_effect_head_20261130_v2/population_effect.json')).parent)
    model_path=Path(inputs.get('effect_model')or directory/'population_effect.json');rows_path=Path(inputs.get('source_effect_rows')or directory/'source_validation_rows.parquet');context_path=directory/'validation_context.private.npz'
    read=lambda path:json.loads(Path(path).read_text())
    plan=read(directory/'protocol.json');frozen=read(directory/'head_frozen_before_validation.json')
    paths={'protocol_sha256':directory/'protocol.json','effect_sha256':model_path,'control_sha256':directory/'control_effect.json','analysis_source_sha256':Path(__file__),'base_analysis_source_sha256':Path(base.__file__),'producer_sha256':root/'scripts/fit_population_effect_v2.py'}
    for key,name in (('train_context_sha256','train_context.private.npz'),('validation_context_sha256','validation_context.private.npz'),('bridge_sha256','bridge.json'),('source_audit_sha256','source_audit.json')):
        if key in frozen:paths[key]=directory/name
    if any(base.file_sha(path)!=frozen.get(key)for key,path in paths.items()):raise ValueError('v2 model/source/protocol/code changed after fit freeze')
    model=validate_effect(read(model_path));control=validate_effect(read(directory/'control_effect.json'))
    for artifact in (model,control):
        fit=artifact['fit']
        if fit['protocol_sha256']!=base.file_sha(directory/'protocol.json')or fit['raw_source_sha256']!=plan['raw_online_sha256']or any(fit.get(key)!=frozen[key]for key in ('analysis_source_sha256','base_analysis_source_sha256','producer_sha256')):raise ValueError('v2 fit provenance differs from frozen source/code')
    with np.load(context_path,allow_pickle=False)as saved:context={k:saved[k]for k in saved.files}
    if any(user_phase_v2(uid)!='validation'for uid in context['user_id']):raise ValueError('reserved v2 source contains training or excluded users')
    prior,support=base.bridge_prior(model['source_model']['bridge'],context['features'])
    if not np.allclose(prior,context['theta_prior'],atol=1e-12,rtol=0)or not np.array_equal(support,context['support']):raise ValueError('saved latent prior differs from strict-past feature bridge')
    spec=importlib.util.spec_from_file_location('v2_source_replay',root/'scripts/replay_population_effect.py');replay=importlib.util.module_from_spec(spec);spec.loader.exec_module(replay)
    expected=replay.source_rows(model,context,control);rows=pd.read_parquet(rows_path);replay.compare_rows(rows,expected)
    return {'passed':True,'probabilities_replayed_from_model':True,'effect_model_sha256':base.file_sha(model_path),'source_rows_sha256':base.file_sha(rows_path),'source_context_sha256':base.file_sha(context_path),'rows':len(rows),'users':int(rows.user_id.nunique()),'scope':'New-head conditional holdout; fixed nuisance q/bridge not an untouched whole pipeline.'}


predict_source=base.predict_source
