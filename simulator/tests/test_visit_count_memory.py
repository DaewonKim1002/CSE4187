"""Two-window positive count law, source splits and matching native sampler/CDF."""
from copy import deepcopy
from collections import Counter
import hashlib
import numpy as np
import pandas as pd
import pytest
from simulate.v4.irl.visit_count_memory import (fit_count_memory, predict_count_probabilities,
                                               validate_count_memory, count_class)
from simulate.v4.irl.fit_visit_timing import (fit_visit_timing, validate_model, _bank,
                                             sample_session_offsets, first_session_share)


def head():
    prior=np.repeat([0,1,2,4,8,20],30);older=np.tile(np.arange(30)%7,6)+prior
    future=np.repeat([1,2,3,5,9,17],30)
    return fit_count_memory(prior,older,future,[str(i) for i in range(180)])


def test_softmax_has_fixed_source_scaler_sum_zero_gauge_and_covariate_response():
    model=head();validate_count_memory(model)
    np.testing.assert_allclose(np.array(model['coef']).sum(axis=0),0,atol=1e-12)
    assert abs(sum(model['intercept']))<1e-12
    low=predict_count_probabilities(model,0,0);high=predict_count_probabilities(model,20,20)
    assert not np.allclose(low,high)
    for n,o in [(0,0),(1,8),(100000,0),(0,100000)]:
        p=predict_count_probabilities(model,n,o)
        assert np.isfinite(p).all() and (p>=0).all() and p.sum()==pytest.approx(1)
    assert model==head()  # No random fitting or hidden tuning.
    assert model['fit']['converged'] and model['l2']==.001


@pytest.mark.parametrize('value',[True,None,-1,1.5,float('nan')])
def test_count_inputs_reject_missing_fractional_negative_or_boolean(value):
    with pytest.raises(ValueError,match='START count'):
        predict_count_probabilities(head(),1,value)


def test_head_rejects_wrong_shapes_gauge_support_and_scales():
    original=head()
    for key,value in [('coef',[[0,0]]*5),('feature_scale',[1,0]),('intercept',[1]*6),('l2',.01)]:
        broken=deepcopy(original);broken[key]=value
        with pytest.raises(ValueError):validate_count_memory(broken)
    broken=deepcopy(original);broken['training_support']['classes'][0]['distinct_users']=29
    with pytest.raises(ValueError,match='30 distinct'):validate_count_memory(broken)
    with pytest.raises(ValueError,match='positive count'):count_class(0)


def source():
    eligible=[str(i) for i in range(5000) if all(hashlib.sha256(f'{s}:{i}'.encode()).digest()[0]<205 for s in (42,73))][:180]
    rows=[]
    for j,uid in enumerate(eligible):
        k=j//30;times=[pd.Timestamp('2019-10-02T09:00Z')+pd.Timedelta(hours=i) for i in range(k+1)]
        times += [pd.Timestamp('2019-11-01T09:00Z')+pd.Timedelta(hours=i) for i in range(k+2)]
        times += [pd.Timestamp('2019-11-27T09:00Z')+pd.Timedelta(hours=i//2) for i in range([1,2,3,5,9,17][k])]
        rows.extend({'user_id':uid,'session':f'{uid}:{i}','at':at} for i,at in enumerate(times))
    return pd.DataFrame(rows)


def fit(rows,**kwargs):
    return fit_visit_timing(rows,'2019-10-01T00:00Z','2020-03-01T00:00Z',horizon_weeks=4,
                            condition_on_count=True,count_memory=True,**kwargs)


@pytest.fixture(scope='module')
def memory_model():return fit(source())


def test_native_fit_excludes_reserved_users_and_future_from_every_bank(memory_model):
    model=memory_model;assert model['schema_version']==4;validate_model(model)
    rows=source();reserved=next(str(i) for i in range(5000) if hashlib.sha256(f'42:{i}'.encode()).digest()[0]<205 and hashlib.sha256(f'73:{i}'.encode()).digest()[0]>=205)
    outsider=rows.iloc[:30].copy();outsider['user_id']=reserved;outsider['session']=[f'h{i}' for i in range(len(outsider))]
    future=rows.iloc[:3].copy();future['at']=pd.Timestamp('2020-02-01T00:00Z');future['session']=['f1','f2','f3']
    assert fit(pd.concat([rows,outsider,future],ignore_index=True))==model
    assert model['count_memory']['training_support']['positive_windows']==180
    assert all(c['distinct_users']==30 for c in model['count_memory']['training_support']['classes'])
    for key,bank in model['regular_class_banks'].items():
        assert all(count_class(len(t))==int(key) for t in bank['offsets_seconds'])


def test_dynamic_law_cdf_and_exact_sampler_match_class_mixture(memory_model):
    model=memory_model;bank,scope=_bank(model,'unknown',False,True,prior_session_count=2,older_session_count=3)
    assert scope=='regular_count_memory' and bank['observed_windows']==1
    p=predict_count_probabilities(model['count_memory'],2,3);actual=np.zeros(6)
    for offsets,f in zip(bank['offsets_seconds'],bank['frequencies']):actual[count_class(len(offsets))]+=f
    np.testing.assert_allclose(actual,p,atol=1e-12)
    class Draw:
        def __init__(self,x):self.x=x
        def random(self):return self.x
        def integers(self,*a):raise AssertionError('dynamic must use floating draw')
    before=0
    for offsets,probability in zip(bank['offsets_seconds'],bank['frequencies']):
        chosen,s=sample_session_offsets(model,'unknown',False,True,Draw(before+probability/2),prior_session_count=2,older_session_count=3)
        assert chosen==offsets and s==scope;before+=probability
    expected=sum(f for t,f in zip(bank['offsets_seconds'],bank['frequencies']) if t[0]<86400)
    assert first_session_share(model,'x',True,1,prior_session_count=2,older_session_count=3)==pytest.approx(expected)


def test_incomplete_history_and_entry_preserve_static_integer_rng(memory_model):
    model=memory_model;fallback=fit_visit_timing(source(),'2019-10-01T00:00Z','2020-03-01T00:00Z',horizon_weeks=4,condition_on_count=True,training_fold_seed=73)
    assert model['entry_pool']==fallback['entry_pool']
    for entry in [True,False]:
        a=sample_session_offsets(model,'unknown',entry,True,np.random.default_rng(9),prior_session_count=2)
        b=sample_session_offsets(fallback,'unknown',entry,True,np.random.default_rng(9),prior_session_count=2)
        assert a==b
    broken=deepcopy(model);broken['regular_class_banks']['0']['offsets_seconds'][0]=[1,2]
    with pytest.raises(ValueError,match='positive-count class'):validate_model(broken)
