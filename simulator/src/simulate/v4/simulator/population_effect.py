"""Source-unit latent-mixture coupon amplitudes, separate from frozen type q.

Tianchi observes neither IRL coefficients nor canonical types. Fitted amplitudes
are conditional mixture parameters transported to runtime, not identified
individual causal treatment effects.
"""
from __future__ import annotations
import hashlib,json
from pathlib import Path
import numpy as np

TYPE='tianchi_latent_type_effect_head'
PARAMETERS=('view','cart','remove','purchase','return_logit')


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def effect_binding(canonical,shopping,gmm):
    q={key:canonical[key]for key in ('types','parameter_names','weights','intercept','latent_mean','latent_scale','persona_transport')}
    return {'canonical_q_sha256':digest(q),'shopping_latent_sha256':digest(shopping['latent_shopping']),
            'conditional_return_gmm_sha256':digest(gmm)}


def validate_effect(model):
    if not isinstance(model,dict)or model.get('schema_version')!=1 or model.get('type')!=TYPE or model.get('parameter_names')!=list(PARAMETERS):raise ValueError('incompatible latent type-effect head')
    center=np.asarray(model.get('theta_mean'),float);scale=np.asarray(model.get('theta_scale'),float)
    if center.shape!=(5,)or scale.shape!=(5,)or not np.isfinite(center).all()or not np.isfinite(scale).all()or(scale<=0).any():raise ValueError('effect head requires a finite five-coefficient standardization')
    heads=model.get('heads')
    if not isinstance(heads,dict)or set(heads)!={'purchase','return'}:raise ValueError('purchase and return heads required')
    for outcome,head in heads.items():
        if not isinstance(head,dict)or set(head)!={'P','SD'}:raise ValueError('only P/SD amplitudes are learned; ST/LC are exactly zero')
        for row in head.values():
            if not isinstance(row,dict):raise ValueError('effect head row must be an object')
            weights=np.asarray(row.get('weights'),float);intercept=row.get('intercept')
            if weights.shape!=(5,)or not np.isfinite(weights).all()or isinstance(intercept,bool)or not isinstance(intercept,(int,float))or not np.isfinite(intercept):raise ValueError('finite scalar intercept and five slopes required')
    binding=model.get('binding',{})
    if set(binding)!={'canonical_q_sha256','shopping_latent_sha256','conditional_return_gmm_sha256'}or any(not isinstance(v,str)or len(v)!=64 or set(v)-set('0123456789abcdef')for v in binding.values()):raise ValueError('effect head missing exact frozen coefficient/q bindings')
    if model.get('kernel')!='sqrt(sum(max(0,1-floor(age_days/7)/5)^2))':raise ValueError('effect head must preserve paper Eq4')
    fit=model.get('fit',{})
    if fit.get('source_units')!={'purchase':'purchase versus click conditional on observed behavior records','return':'any recorded click/purchase within four weeks'}or fit.get('latent_types_observed')is not False or fit.get('individual_causal_identification')is not False:raise ValueError('source observation/latent identification scope is required')
    if fit.get('status')!='fitted'or fit.get('optimizer_success')is not True:raise ValueError('effect head requires a completed successful source fit')
    for key in ('training_users','supported_overlap_users','purchase_records'):
        if type(fit.get(key))is not int or fit[key]<1:raise ValueError('effect source fit has no observed support')
    if fit['supported_overlap_users']>fit['training_users']or isinstance(fit.get('objective'),bool)or not isinstance(fit.get('objective'),(int,float))or not np.isfinite(fit['objective'])or fit['objective']<0:raise ValueError('invalid source fit support/objective')
    for key in ('protocol_sha256','raw_source_sha256','analysis_source_sha256','producer_sha256'):
        value=fit.get(key)
        if not isinstance(value,str)or len(value)!=64 or set(value)-set('0123456789abcdef'):raise ValueError('effect source fit provenance missing')
    if not isinstance(model.get('transport_assumptions'),list)or not model['transport_assumptions']:raise ValueError('runtime/source transport assumptions must be explicit')
    return model


def load_effect(path,canonical_model,shopping_model,gmm_model):
    try:model=validate_effect(json.loads(Path(path).read_text()))
    except (KeyError,TypeError,IndexError)as error:raise ValueError('malformed effect head')from error
    if not np.array_equal(model['theta_mean'],canonical_model['latent_mean'])or not np.array_equal(model['theta_scale'],canonical_model['latent_scale']):raise ValueError('effect head standardization differs from frozen canonical coefficients')
    if model['binding']!=effect_binding(canonical_model,shopping_model,gmm_model):raise ValueError('effect head stale for frozen IRL/q/GMM')
    return model


def effect_offsets(model,kind,coefficients):
    if kind not in ('ST','P','SD','LC'):raise ValueError('unknown canonical type')
    values=np.asarray(coefficients,float)
    if values.shape!=(5,)or not np.isfinite(values).all():raise ValueError('actual customer five-coefficient vector required')
    if kind in ('ST','LC'):return {'purchase_offset':0.,'return_offset':0.,'strength':1.}
    standardized=(values-np.asarray(model['theta_mean']))/np.asarray(model['theta_scale']);sign=1. if kind=='P'else -1.
    result={'strength':1.}
    for outcome in ('purchase','return'):
        row=model['heads'][outcome][kind];eta=float(row['intercept']+standardized@np.asarray(row['weights']));magnitude=float(np.logaddexp(0.,eta))
        if not np.isfinite(magnitude):raise ValueError('effect amplitude is nonfinite for customer coefficients')
        result[outcome+'_offset']=sign*magnitude
    return result
