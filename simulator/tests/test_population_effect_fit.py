from copy import deepcopy
import numpy as np
import pytest
from analysis.uplift import type_effect as m
from simulate.v4.simulator.population_effect import effect_offsets,validate_effect


def fixture():
    rng=np.random.default_rng(19);n,j,days=5,4,3
    theta=rng.normal(size=(j,5));q=rng.dirichlet(np.ones(4),size=j);prior=rng.dirichlet(np.ones(j),size=n)
    context={'theta_prior':prior,'total':rng.integers(1,5,size=(n,days)).astype(float),'dose':rng.uniform(0,2,size=(n,days)),'return_y':rng.integers(0,2,size=n),'return_dose':rng.uniform(0,2,size=n)}
    context['buy']=np.floor(context['total']*rng.uniform(size=(n,days)))
    return rng,context,theta,q,rng.normal(size=n),rng.normal(size=n),rng.uniform(.1,1,size=n)


def test_marginal_mixture_analytic_gradient_matches_finite_difference():
    rng,context,theta,q,bp,br,weight=fixture();p=rng.normal(scale=.2,size=24)
    value,gradient=m.loss_gradient(p,context,theta,q,bp,br,weight)
    numerical=[]
    for k in range(len(p)):
        plus=p.copy();minus=p.copy();plus[k]+=1e-6;minus[k]-=1e-6
        numerical.append((m.loss_gradient(plus,context,theta,q,bp,br,weight)[0]-m.loss_gradient(minus,context,theta,q,bp,br,weight)[0])/2e-6)
    assert np.isfinite(value)and np.allclose(gradient,numerical,atol=1e-7,rtol=1e-5)


def test_predictions_never_use_validation_labels_or_posterior():
    rng,context,theta,q,_,_,_=fixture();n=len(context['return_y']);context['features']=rng.normal(size=(n,2));context['support']=np.ones(n,bool);context['treated']=rng.integers(0,2,size=n);context['dose']=np.tile(context['dose'],(1,10))[:,:28]
    nuisance={'feature_mean':[0,0],'feature_scale':[1,1],'propensity_intercept':0,'propensity_coef':[0,0],'purchase_baseline_coef':[-2,.1,0],'return_baseline_coef':[-1,0,.1]}
    model={'theta_mean':[0]*5,'theta_scale':[1]*5,'source_model':{'bridge':{'theta_support':theta.tolist(),'q_support':q.tolist()},'nuisance':nuisance},'heads':{name:{kind:{'intercept':-.3,'weights':[.1]*5}for kind in ('P','SD')}for name in ('purchase','return')}}
    before=m.predict_source(model,context);changed=deepcopy(context);changed['buy'][:]=999;changed['total'][:]=1000;changed['return_y']=1-context['return_y'];after=m.predict_source(model,changed)
    assert np.array_equal(before['purchase'],after['purchase'])and np.array_equal(before['return'],after['return'])


def test_softplus_amplitudes_use_actual_theta_and_keep_type_signs():
    model={'theta_mean':[0]*5,'theta_scale':[1]*5,'heads':{name:{kind:{'intercept':-1,'weights':[1,0,0,0,0]}for kind in ('P','SD')}for name in ('purchase','return')}}
    for kind in ('ST','LC'):assert effect_offsets(model,kind,[1]*5)=={'purchase_offset':0.,'return_offset':0.,'strength':1.}
    a=effect_offsets(model,'P',[0]*5);b=effect_offsets(model,'P',[1]*5);s=effect_offsets(model,'SD',[1]*5)
    assert 0<a['purchase_offset']<b['purchase_offset']and s['purchase_offset']==-b['purchase_offset']


def test_five_week_dose_retains_28_to34_day_receipts():
    receipts=np.array(['2016-01-01'],dtype='datetime64[D]')
    assert m.dose(receipts,np.datetime64('2016-01-30'))==pytest.approx(.2)
    assert m.dose(receipts,np.datetime64('2016-02-05'))==0


def test_zero_latent_support_cannot_win_with_epsilon_likelihood():
    theta=np.array([[0.]*5,[1.]*5]);q=np.array([[0.,1.,0.,0.],[0.,1.,0.,0.]])
    context={'theta_prior':np.array([[1.,0.]]),'buy':np.array([[0.]]),'total':np.array([[10000.]]),'dose':np.array([[1.]]),'return_y':np.array([0]),'return_dose':np.array([1.])};params=np.zeros(24)
    a,g=m.loss_gradient(params,context,theta,q,np.array([2.]),np.array([0.]),np.array([1.]),l2=0,pool=0)
    reduced={**context,'theta_prior':np.ones((1,1))};b,h=m.loss_gradient(params,reduced,theta[:1],q[:1],np.array([2.]),np.array([0.]),np.array([1.]),l2=0,pool=0)
    assert a==pytest.approx(b)and np.allclose(g,h)


def test_effect_loader_rejects_unfitted_metadata_wrong_standardization_and_nonobject_row(tmp_path):
    import json
    from simulate.v4.simulator.population_effect import TYPE,effect_binding,load_effect
    canonical={'types':['ST','P','SD','LC'],'parameter_names':['view','cart','remove','purchase','return_logit'],'weights':[[0]*4 for _ in range(5)],'intercept':[0]*4,'latent_mean':[0.]*5,'latent_scale':[1.]*5,'persona_transport':{'stub':True}}
    shopping={'latent_shopping':{'stub':True}};gmm={'stub':True}
    model={'schema_version':1,'type':TYPE,'parameter_names':canonical['parameter_names'],'theta_mean':[0.]*5,'theta_scale':[1.]*5,'heads':{name:{kind:{'intercept':0.,'weights':[0.]*5}for kind in ('P','SD')}for name in ('purchase','return')},'binding':effect_binding(canonical,shopping,gmm),'kernel':'sqrt(sum(max(0,1-floor(age_days/7)/5)^2))',
      'fit':{'status':'fitted','optimizer_success':True,'objective':1.,'training_users':100,'supported_overlap_users':50,'purchase_records':300,'source_units':{'purchase':'purchase versus click conditional on observed behavior records','return':'any recorded click/purchase within four weeks'},'latent_types_observed':False,'individual_causal_identification':False,**{k:'0'*64 for k in ('protocol_sha256','raw_source_sha256','analysis_source_sha256','producer_sha256')}},'transport_assumptions':['conditionalobservational model']}
    path=tmp_path/'head.json';path.write_text(json.dumps(model));assert load_effect(path,canonical,shopping,gmm)
    for change in ('unfitted','standardization','row'):
        altered=deepcopy(model)
        if change=='unfitted':altered['fit']['status']='initializer'
        elif change=='standardization':altered['theta_mean'][0]=1.
        else:altered['heads']['purchase']['P']=None
        path.write_text(json.dumps(altered))
        with pytest.raises(ValueError):load_effect(path,canonical,shopping,gmm)
