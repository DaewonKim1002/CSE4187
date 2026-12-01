"""Observed-source latent coupon amplitudes with fixed IRL/type nuisance priors."""
from __future__ import annotations
import hashlib,json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.optimize import minimize
from scipy.special import expit,logsumexp
from .p1_transport import FEATURES,window_features,_read_source,_source_dates
from simulate.v4.simulator.population_effect import effect_binding,digest,TYPE
from simulate.v4.simulator.population_response import response_probabilities
from simulate.v4.irl.conditional_return import prepare_conditional_return


def file_sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def user_train(uid,seed=193):return hashlib.sha256(f'{seed}:{uid}'.encode()).digest()[0]<205


def extract_records(path,anchors,output):
    """Two streaming passes; no source outcome-based eligibility."""
    output=Path(output);candidates=set();recipients={str(a):set()for a in anchors};minimum={};maximum={};rows=0
    for chunk in _read_source(path):
        dates=_source_dates(chunk);rows+=len(chunk);candidates.update(chunk.loc[chunk.User_id.mod(100).eq(0),'User_id'])
        for at in anchors:recipients[str(at)].update(chunk.loc[chunk.Action.eq(2)&dates.eq(at),'User_id'])
        for action in (0,1,2):
            d=dates[chunk.Action.eq(action)]
            if len(d):minimum[action]=min(minimum.get(action,d.min()),d.min());maximum[action]=max(maximum.get(action,d.max()),d.max())
    for users in recipients.values():candidates.update(users)
    pieces=[];lower=min(anchors)-pd.Timedelta(weeks=5);upper=max(anchors)+pd.Timedelta(weeks=4)
    for chunk in _read_source(path):
        chunk=chunk.loc[chunk.User_id.isin(candidates)]
        if not len(chunk):continue
        dates=_source_dates(chunk);keep=dates.between(lower,upper)
        pieces.append(pd.DataFrame({'user_id':chunk.loc[keep,'User_id'].astype(str),'at':dates[keep],'action_code':chunk.loc[keep,'Action'].astype(int)}))
    records=pd.concat(pieces,ignore_index=True);records.to_parquet(output/'records.private.parquet',index=False)
    audit={'raw_rows':rows,'selected_records':len(records),'selected_users':records.user_id.nunique(),'minimum':{str(k):str(v)for k,v in minimum.items()},'maximum':{str(k):str(v)for k,v in maximum.items()},'receipt_memory_weeks':5,'feature_history_weeks':4,'duplicates':'Raw action/receipt rows retained; no unique eventID resolves duplicates.'}
    (output/'source_audit.json').write_text(json.dumps(audit,indent=2)+'\n');return records,audit


def fit_bridge(prepared,posteriors,canonical,shopping,gmm):
    events=pd.read_parquet(prepared);events['user_id']=events.user_id.astype(str);q=pd.read_parquet(posteriors);q['user_id']=q.user_id.astype(str)
    members=q[['user_id']].assign(cluster=0);features=window_features(events,members,pd.Timestamp('2020-01-29',tz='UTC')).merge(q[['user_id','persona']],on='user_id',validate='one_to_one')
    x=features[list(FEATURES)].to_numpy(float);center=np.median(x,axis=0);scale=np.subtract(*np.quantile(x,[.75,.25],axis=0));scale=np.where(scale>0,scale,1.)
    z=(x-center)/scale;roles=canonical['persona_transport']['cluster_personas'];centroids=[];radii=[];priors=[]
    for role in roles:
        selected=z[features.persona.eq(role)];centroid=np.median(selected,axis=0);centroids.append(centroid.tolist());radii.append(max(1e-6,float(np.quantile(np.sqrt(np.square(selected-centroid).mean(axis=1)),.95))));priors.append(len(selected)/len(z))
    counts=np.asarray(canonical['persona_transport']['soft_customer_counts']);actor_given=(counts/counts.sum(axis=0)).T
    latent=shopping['latent_shopping'];actions=np.asarray(latent['component_offsets']);ret=np.asarray(latent['return_activity']['component_logit_offsets']);draw=prepare_conditional_return(gmm,actions,ret);rng=np.random.default_rng(229);theta=[];actors=[]
    for actor,action in enumerate(actions):
        for _ in range(8):theta.append([*action,draw(actor,rng)]);actors.append(actor)
    theta=np.asarray(theta);prob=response_probabilities(canonical,theta,'P1')
    return {'features':list(FEATURES),'center':center.tolist(),'scale':scale.tolist(),'roles':roles,'centroids':centroids,'radii':radii,'role_priors':priors,'actor_given_persona':actor_given.tolist(),'theta_support':theta.tolist(),'actor_indices':actors,'q_support':prob.tolist(),'reference_users':len(features),'support_rank':int(np.linalg.matrix_rank(theta-theta.mean(axis=0)))}


def bridge_prior(bridge,features):
    values=features[:,:len(FEATURES)];z=(values-np.asarray(bridge['center']))/np.asarray(bridge['scale']);distance=np.sqrt(np.square(z[:,None]-np.asarray(bridge['centroids'])[None]).mean(axis=2));ratio=distance/np.asarray(bridge['radii']);logp=-.5*ratio**2+np.log(bridge['role_priors'])
    eligible=np.ones(logp.shape,bool);p1=bridge['roles'].index('P1');purchase_index=list(FEATURES).index('purchase_share');eligible[values[:,purchase_index]>0,p1]=False
    logp=np.where(eligible,logp,-np.inf);persona=np.exp(logp-logsumexp(logp,axis=1,keepdims=True));actor=persona@np.asarray(bridge['actor_given_persona']);indices=np.asarray(bridge['actor_indices']);prior=actor[:,indices]/8.
    support=np.where(eligible,ratio,np.inf).min(axis=1)<=1.
    return prior,support


def dose(receipts,decision,*,inclusive=False):
    age=(decision-receipts)/np.timedelta64(1,'D');age=age[(age>=0 if inclusive else age>0)&(age<35)]
    return float(np.sqrt(np.square(np.maximum(0.,1-np.floor(age/7)/5)).sum()))


def make_context(records,anchor,phase,bridge,audit):
    if any(pd.Timestamp(audit['maximum'][str(k)])<anchor+pd.Timedelta(weeks=4)or pd.Timestamp(audit['minimum'][str(k)])>anchor-pd.Timedelta(weeks=5)for k in (0,1,2)):raise ValueError('source global five-week past/four-week future incomplete')
    behavior=records.loc[records.action_code.isin([0,1])].copy();behavior['action']=behavior.action_code.map({0:'view',1:'purchase'});members=records[['user_id']].drop_duplicates().assign(cluster=0);frame=window_features(behavior,members,anchor)
    candidates=records.loc[records.action_code.eq(2)&records['at'].eq(anchor),'user_id'];frame['treated']=frame.user_id.isin(candidates).astype(int);frame=frame.loc[frame.treated.eq(1)|frame.user_id.astype('int64').mod(100).eq(0)].copy();frame=frame.loc[frame.user_id.map(user_train).eq(phase=='train')].reset_index(drop=True)
    receipts={uid:g['at'].to_numpy(dtype='datetime64[ns]')for uid,g in records.loc[records.action_code.eq(2)].groupby('user_id')};grouped={uid:g for uid,g in behavior.groupby('user_id')};buy=[];total=[];doses=[];returns=[];anchor_dose=[];prior_receipts=[];later=[]
    for uid in frame.user_id:
        all_receipts=receipts.get(uid,np.array([],dtype='datetime64[ns]'));n0=anchor.tz_localize(None).to_datetime64();prior_receipts.append(int(((all_receipts<n0)&(all_receipts>=n0-np.timedelta64(28,'D'))).sum()));anchor_dose.append(dose(all_receipts,n0,inclusive=True));later.append(int(((all_receipts>n0)&(all_receipts<=n0+np.timedelta64(28,'D'))).sum()))
        b=np.zeros(28);n=np.zeros(28);e=np.zeros(28);g=grouped.get(uid)
        if g is not None:
            delta=(g['at']-anchor).dt.days
            for day in range(1,29):
                part=g.loc[delta.eq(day)];b[day-1]=part.action_code.eq(1).sum();n[day-1]=len(part)
        for day in range(1,29):e[day-1]=dose(all_receipts,n0+np.timedelta64(day,'D'))
        buy.append(b);total.append(n);doses.append(e);returns.append(int(n.sum()>0))
    features=frame[list(FEATURES)].to_numpy(float);features=np.column_stack([features,np.log1p(prior_receipts)]);prior,support=bridge_prior(bridge,features)
    context={'features':features,'theta_prior':prior,'buy':np.asarray(buy),'total':np.asarray(total),'dose':np.asarray(doses),'return_y':np.asarray(returns),'return_dose':np.asarray(anchor_dose),'treated':frame.treated.to_numpy(),'support':support,'later_receipts':np.asarray(later),'user_id':frame.user_id.to_numpy(str)}
    return context


def fit_binomial(x,y,n,weight,l2=1.):
    selected=(n>0)&np.isfinite(y)&(weight>0);x=x[selected];y=y[selected];n=n[selected];weight=weight[selected];den=max(float((weight*n).sum()),1.)
    if not len(x):raise ValueError('no unexposed source nuisance support')
    start=np.zeros(x.shape[1]);rate=(float((weight*y).sum())+.5)/(float((weight*n).sum())+1);start[0]=np.log(rate/(1-rate))
    def objective(beta):
        eta=x@beta;p=expit(eta);value=float(weight@(n*np.logaddexp(0,eta)-y*eta))/den+.5*l2*np.square(beta[1:]).sum()/den;grad=x.T@(weight*(n*p-y))/den;grad[1:]+=l2*beta[1:]/den;return value,grad
    fit=minimize(objective,start,jac=True,method='L-BFGS-B',options={'maxiter':150,'gtol':1e-7,'ftol':1e-10});return fit.x,{'success':bool(fit.success),'rows':len(x),'objective':float(fit.fun)}


def prepare_nuisance(context):
    from sklearn.linear_model import LogisticRegression
    x=context['features'];mean=x.mean(axis=0);scale=x.std(axis=0);scale=np.where(scale>1e-8,scale,1.);z=(x-mean)/scale;model=LogisticRegression(C=1.,max_iter=300).fit(z,context['treated']);e=model.predict_proba(z)[:,1];keep=context['support']&(e>=.05)&(e<=.95);weight=np.where(context['treated'],1-e,e)*keep
    design=np.column_stack([np.ones(len(x)),z]);zero=context['return_dose']==0;ret,ra=fit_binomial(design,context['return_y'],np.ones(len(x)),weight*zero)
    n=context['total'];b=context['buy'];days=n.shape[1];unexposed=context['dose']==0;px=np.repeat(design,days,axis=0);purchase,pa=fit_binomial(px,b.ravel(),n.ravel(),np.repeat(weight,days)*unexposed.ravel())
    return {'feature_mean':mean.tolist(),'feature_scale':scale.tolist(),'propensity_intercept':float(model.intercept_[0]),'propensity_coef':model.coef_[0].tolist(),'purchase_baseline_coef':purchase.tolist(),'return_baseline_coef':ret.tolist(),'nuisance_fit':{'purchase':pa,'return':ra}},weight,e


def context_logits(context,nuisance):
    z=(context['features']-np.asarray(nuisance['feature_mean']))/np.asarray(nuisance['feature_scale']);x=np.column_stack([np.ones(len(z)),z]);p=expit(nuisance['propensity_intercept']+z@np.asarray(nuisance['propensity_coef']));keep=context['support']&(p>=.05)&(p<=.95);weights=np.where(context['treated'],1-p,p)*keep
    return x@np.asarray(nuisance['purchase_baseline_coef']),x@np.asarray(nuisance['return_baseline_coef']),weights,p


def loss_gradient(parameters,context,theta,q,base_purchase,base_return,weight,*,control=False,l2=.1,pool=.1):
    if not np.isfinite(context['theta_prior']).all()or(context['theta_prior']<0).any()or not np.allclose(context['theta_prior'].sum(axis=1),1.,atol=1e-10,rtol=0):raise ValueError('latent prior must retain exact normalized nonnegative support')
    if control:
        head=np.zeros((2,2,6));head[:,:,0]=np.asarray(parameters)[:,None]
    else:head=np.asarray(parameters).reshape(2,2,6)
    z=np.column_stack([np.ones(len(theta)),theta]);eta=np.einsum('jd,mkd->mjk',z,head);amplitude=np.logaddexp(0.,eta);derivative=expit(eta);n=len(weight);j=len(theta);loglike=np.zeros((n,j,3));derivatives=[]
    # ST/LC share exactly the no-effect likelihood; P and SD integrate separately.
    for m in range(2):
        amp=np.column_stack([np.zeros(j),amplitude[m,:,0],-amplitude[m,:,1]])
        if m==0:
            gradient=np.zeros((n,j,3))
            for day in range(context['total'].shape[1]):
                observed=np.flatnonzero(context['total'][:,day]>0)
                if not len(observed):continue
                logits=base_purchase[observed,None,None]+context['dose'][observed,day,None,None]*amp[None];p=expit(logits);b=context['buy'][observed,day,None,None];total=context['total'][observed,day,None,None];loglike[observed]+=b*logits-total*np.logaddexp(0.,logits);gradient[observed]+=(b-total*p)*context['dose'][observed,day,None,None]
        else:
            logits=base_return[:,None,None]+context['return_dose'][:,None,None]*amp[None];p=expit(logits);y=context['return_y'][:,None,None];loglike+=y*logits-np.logaddexp(0.,logits);gradient=(y-p)*context['return_dose'][:,None,None]
        derivatives.append(gradient)
    probability=np.column_stack([q[:,0]+q[:,3],q[:,1],q[:,2]])
    with np.errstate(divide='ignore'):logprior=np.log(context['theta_prior'][:,:,None])+np.log(probability[None])
    joint=logprior+loglike;marginal=logsumexp(joint,axis=(1,2));r=np.exp(joint-marginal[:,None,None]);den=max(weight.sum(),1e-12);value=-float(weight@marginal)/den;gradient=np.zeros_like(head)
    for m in range(2):
        for k,sign in ((0,1.),(1,-1.)):
            g=-np.einsum('i,ij,ij,j->j',weight,r[:,:,k+1],derivatives[m][:,:,k+1],derivative[m,:,k]*sign)/den
            gradient[m,k]=g@z
    if control:return value,np.asarray([gradient[m,:,0].sum()for m in range(2)])
    value+=.5*l2*np.square(head[:,:,1:]).sum();gradient[:,:,1:]+=l2*head[:,:,1:];difference=head[:,0]-head[:,1];value+=.5*pool*np.square(difference).sum();gradient[:,0]+=pool*difference;gradient[:,1]-=pool*difference
    return value,gradient.ravel()


def fit_head(context,canonical,shopping,gmm,bridge,protocol,protocol_sha):
    nuisance,weight,e=prepare_nuisance(context);bp,br,_,_=context_logits(context,nuisance);theta=(np.asarray(bridge['theta_support'])-np.asarray(canonical['latent_mean']))/np.asarray(canonical['latent_scale']);q=np.asarray(bridge['q_support']);initial=np.zeros((2,2,6));initial[:,:,0]=np.log(np.expm1(.1));options={'maxiter':150,'gtol':1e-6,'ftol':1e-9};results=[]
    for control in (True,False):
        start=np.full(2,np.log(np.expm1(.1)))if control else initial.ravel();fun=lambda values:loss_gradient(values,context,theta,q,bp,br,weight,control=control);result=minimize(fun,start,jac=True,method='L-BFGS-B',options=options);results.append(result)
    control,result=results;parameters=result.x.reshape(2,2,6);heads={name:{kind:{'intercept':float(parameters[m,k,0]),'weights':parameters[m,k,1:].tolist()}for k,kind in enumerate(('P','SD'))}for m,name in enumerate(('purchase','return'))}
    model={'schema_version':1,'type':TYPE,'parameter_names':canonical['parameter_names'],'theta_mean':canonical['latent_mean'],'theta_scale':canonical['latent_scale'],'heads':heads,'binding':effect_binding(canonical,shopping,gmm),'kernel':'sqrt(sum(max(0,1-floor(age_days/7)/5)^2))',
      'fit':{'status':'fitted','protocol_sha256':protocol_sha,'raw_source_sha256':protocol['raw_online_sha256'],'training_users':len(weight),'supported_overlap_users':int((weight>0).sum()),'purchase_records':int(context['total'][weight>0].sum()),'source_units':protocol['source_units'],'latent_types_observed':False,'individual_causal_identification':False,'optimizer_success':bool(result.success),'optimizer_message':str(result.message),'objective':float(result.fun),'iterations':int(result.nit),'l2_slopes':.1,'l2_type_pool':.1,'source_user_split':protocol['user_split'],'source_training_anchor':protocol['training_anchor'],'source_validation_anchor':protocol['validation_anchor']},
      'transport_assumptions':['Tianchi theta and canonical types are unobserved; strict-past soft feature/persona/actor mixture and fixed q are nuisance priors, not fabricated labels.','Purchase versus click odds transfer to runtime purchase/view conditional odds under softmax/IIA; full5action purchaseprobability is not identified.','Recorded4w activity and anchor-time dose transport to native sessionSTART candidate gate is a measurement/dose-timing scenario assumption.','Sourceeffect pools all online receipt offers because discount/merchant are not fitted; transport to fixed10percent runtime is a scenario, not an identified10percent effect.','Later receipts within returnfollowup are unconditioned cointerventions; return prediction uses no future receiptfeatures.','Freshsourceholdout validates NEWhead coefficients conditional on pretrainedq/bridge that already used historicalTianchi/P1 aggregates; not untouchedpipeline or causalidentification.'],
      'source_model':{'bridge':bridge,'nuisance':nuisance}}
    control_model=json.loads(json.dumps(model));control_model['heads']={name:{kind:{'intercept':float(control.x[m]),'weights':[0.]*5}for kind in ('P','SD')}for m,name in enumerate(('purchase','return'))};control_model['fit'].update(optimizer_success=bool(control.success),objective=float(control.fun),iterations=int(control.nit),control='SharedP/SD2amplitude fitteddiagnostic; primarybaseline is NOEFFECT nuisance')
    report={'candidate_optimizer':{'success':bool(result.success),'message':str(result.message),'objective':float(result.fun),'iterations':int(result.nit)},'control_optimizer':{'success':bool(control.success),'objective':float(control.fun)},'training_users':len(weight),'overlap_users':int((weight>0).sum()),'effective_n':float(weight.sum()**2/(weight@weight)),'propensity_quantiles':np.quantile(e,[0,.05,.5,.95,1]).tolist(),'return_cointervention_users':int((context['later_receipts']>0).sum()),'theta_support_rank':bridge['support_rank'],'source_scope':protocol['pretrained_nuisance_limit']}
    return model,control_model,report


def predict_source(model,context):
    """Always marginalize strict-past PRIOR, never future-label posterior."""
    source=model['source_model'];bp,br,weight,e=context_logits(context,source['nuisance']);bridge=source['bridge'];theta=(np.asarray(bridge['theta_support'])-np.asarray(model['theta_mean']))/np.asarray(model['theta_scale']);q=np.asarray(bridge['q_support']);p=np.column_stack([q[:,0]+q[:,3],q[:,1],q[:,2]]);prior=context['theta_prior'][:,:,None]*p[None];output={}
    for m,name in enumerate(('purchase','return')):
        magnitudes=np.stack([np.logaddexp(0.,model['heads'][name][kind]['intercept']+theta@np.asarray(model['heads'][name][kind]['weights']))for kind in ('P','SD')],axis=1);amp=np.column_stack([np.zeros(len(theta)),magnitudes[:,0],-magnitudes[:,1]])
        if name=='return':prob=expit(br[:,None,None]+context['return_dose'][:,None,None]*amp[None]);output[name]=np.sum(prior*prob,axis=(1,2));output['baseline_return']=expit(br)
        else:
            output[name]=np.stack([np.sum(prior*expit(bp[:,None,None]+context['dose'][:,day,None,None]*amp[None]),axis=(1,2))for day in range(28)],axis=1);output['baseline_purchase']=np.repeat(expit(bp)[:,None],28,axis=1)
    output.update(weight=weight,propensity=e);return output


def verify_existing_source_fit(inputs,protocol):
    """Replay strict-past PRIOR predictions and actual count labels, not pass flags."""
    from simulate.v4.simulator.population_effect import validate_effect
    directory=Path(inputs.get('source_effect_directory')or Path(inputs.get('effect_model','artifacts/tianchi_effect_head_20261130/population_effect.json')).parent)
    model_path=Path(inputs.get('effect_model')or directory/'population_effect.json');rows_path=Path(inputs.get('source_effect_rows')or directory/'source_validation_rows.parquet');context_path=directory/'validation_context.private.npz';own_protocol=json.loads((directory/'protocol.json').read_text());frozen=json.loads((directory/'head_frozen_before_validation.json').read_text())
    model=validate_effect(json.loads(model_path.read_text()))
    if file_sha(model_path)!=frozen['effect_sha256']or model['fit']['protocol_sha256']!=file_sha(directory/'protocol.json')or model['fit']['raw_source_sha256']!=own_protocol['raw_online_sha256']:raise ValueError('effect model/source/protocol changed after fit freeze')
    with np.load(context_path,allow_pickle=False)as saved:context={k:saved[k]for k in saved.files}
    prior,support=bridge_prior(model['source_model']['bridge'],context['features'])
    if not np.allclose(prior,context['theta_prior'],atol=1e-12,rtol=0)or not np.array_equal(support,context['support']):raise ValueError('saved latent prior differs from strict-past feature bridge')
    if any(user_train(uid)for uid in context['user_id']):raise ValueError('reserved source contains training users')
    prediction=predict_source(model,context);rows=pd.read_parquet(rows_path);roster=set();expected=set()
    for i,uid in enumerate(context['user_id']):
        if prediction['weight'][i]<=0:continue
        expected.add((str(uid),'return',-1))
        expected.update((str(uid),'purchase',day)for day in range(28)if context['total'][i,day]>0)
    for row in rows.itertuples(index=False):
        i=int(row.source_context_row);day=int(row.source_day);key=(str(row.user_id),row.metric,day)
        if key in roster or str(context['user_id'][i])!=str(row.user_id):raise ValueError('source scoring roster/row mapping duplicated or false')
        roster.add(key)
        if row.metric=='return':
            if row.observed!=context['return_y'][i]:raise ValueError('recorded-activity label changed')
            p=prediction['return'][i];baseline=prediction['baseline_return'][i]
        elif row.metric=='purchase':
            if row.purchases!=context['buy'][i,day]or row.clicks!=context['total'][i,day]-context['buy'][i,day]or row.purchases<0 or row.clicks<0:raise ValueError('recorded purchase/click counts changed')
            p=prediction['purchase'][i,day];baseline=prediction['baseline_purchase'][i,day]
        else:raise ValueError('unknown source outcome unit')
        if not np.allclose([row.probability,row.baseline_probability,row.weight],[p,baseline,prediction['weight'][i]],atol=1e-12,rtol=0):raise ValueError('saved probabilities do not replay from prior-marginal frozen model')
    if roster!=expected:raise ValueError('source scoring cells omitted or fabricated')
    return {'passed':True,'probabilities_replayed_from_model':True,'effect_model_sha256':file_sha(model_path),'source_rows_sha256':file_sha(rows_path),'source_context_sha256':file_sha(context_path),'rows':len(rows),'users':rows.user_id.nunique(),'scope':'New-head conditional holdout; fixed nuisance q/bridge not an untouched whole pipeline.'}
