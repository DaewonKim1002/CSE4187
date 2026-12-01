"""Transport the head and complete within-class count laws, retaining legacy draws."""
from collections import Counter
from copy import deepcopy
from fractions import Fraction
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from simulate.v4.irl.fit_visit_timing import _bank, _pack, fit_visit_timing, first_session_share, sample_session_offsets, validate_model
from simulate.v4.simulator.population_timing import aggregate_visit_timing, materialize_visit_timing


@pytest.fixture
def native_memory():
    users=[str(i) for i in range(1000) if hashlib.sha256(f'42:{i}'.encode()).digest()[0]<205][:64]
    dates=['2019-10-01','2019-10-15','2019-11-01','2019-11-05','2019-11-07',
           '2019-11-28','2019-12-01','2019-12-06','2019-12-10','2019-12-15','2019-12-27','2020-01-02']
    rows=pd.DataFrame([{'user_id':uid,'session':f'{uid}:{i}','at':pd.Timestamp(date+'T10:00:00Z')}
                       for uid in users for i,date in enumerate(dates)])
    model=fit_visit_timing(rows,'2019-10-01T00:00:00Z','2020-03-01T00:00:00Z',horizon_weeks=4,condition_on_count=True)
    model['schema_version']=4
    # A structural transport fixture, not an assertion that these coefficients were fitted to the rows above.
    model['count_memory']={'schema_version':1,'type':'two_window_count_softmax','history_window_weeks':8,
        'feature_names':['log1p_prior4w','log1p_older4w'],'feature_mean':[0.,0.],'feature_scale':[1.,1.],
        'coef':[[-.2,-.1],[-.1,0.],[0.,.1],[.1,.2],[.2,-.1],[0.,-.1]],'intercept':[0.]*6,
        'l2':.001,'class_lower_bounds':[1,2,3,5,9,17],'class_labels':['1','2','3-4','5-8','9-16','17+'],
        'training_support':{'positive_windows':180,'distinct_users':30,
            'classes':[{'class_index':i,'windows':30,'distinct_users':30} for i in range(6)]}}
    model['regular_class_banks']={}
    for i,counts in enumerate(((1,),(2,),(3,4),(5,8),(9,16),(17,41))):
        bank=Counter()
        for j,count in enumerate(counts):
            first=0 if j==0 else 3*86400
            bank[tuple(float(first+k) for k in range(count))]=30 if len(counts)==1 else 10 if j==0 else 20
        model['regular_class_banks'][str(i)]=_pack(bank)
    validate_model(model)
    profiles=[{'profile_id':hashlib.sha256(f'cosmetics:{uid}'.encode()).hexdigest()[:16],'home_group':'group'} for uid in users]
    return model,profiles


def exact_pmf(bank):
    counts=Counter()
    for times,frequency in zip(bank['offsets_seconds'],bank['frequencies']):counts[len(times)]+=frequency
    return {count:Fraction(frequency,bank['observed_windows']) for count,frequency in counts.items()}


def float_pmf(bank):
    counts=Counter()
    for times,frequency in zip(bank['offsets_seconds'],bank['frequencies']):counts[len(times)]+=frequency
    return {count:frequency/bank['observed_windows'] for count,frequency in counts.items()}


def test_memory_transport_retains_all_within_class_integer_probabilities_and_private_metadata(native_memory):
    native,profiles=native_memory
    calibration=aggregate_visit_timing(native,profiles)
    restored=materialize_visit_timing(calibration,{'dataset':'fixture'})
    assert calibration['population_schema_version']==restored['schema_version']==4
    assert restored==materialize_visit_timing(calibration,{'dataset':'fixture'})
    assert calibration['count_memory']==restored['count_memory']==native['count_memory']
    assert calibration['count_conditioning']==restored['count_conditioning']==native['count_conditioning']
    for key,bank in native['regular_class_banks'].items():
        actual=restored['regular_class_banks'][key]
        assert exact_pmf(actual)==exact_pmf(bank)
        assert actual['observed_windows']==2048*bank['observed_windows']
        assert all(0<=t<28*86400 for times in actual['offsets_seconds'] for t in times)
    text=json.dumps(calibration)+json.dumps(restored)
    assert all(profile['profile_id'] not in text for profile in profiles)
    calibration['count_memory']['coef'][0][0]=99
    assert native['count_memory']['coef'][0][0]==restored['count_memory']['coef'][0][0]==-.2


def test_memory_head_mixture_full_integer_pmf_and_cdf_agree_over_context_grid(native_memory):
    native,profiles=native_memory
    restored=materialize_visit_timing(aggregate_visit_timing(native,profiles),{'dataset':'fixture'})
    different_contexts=[]
    for prior in (0,1,4,16,128):
        for older in (0,1,4,16,128):
            expected,scope=_bank(native,'unused',False,bool(prior),prior_session_count=prior,older_session_count=older)
            actual,actual_scope=_bank(restored,'group',False,not bool(prior),prior_session_count=prior,older_session_count=older)
            assert scope==actual_scope=='regular_count_memory'
            left,right=float_pmf(expected),float_pmf(actual)
            counts=sorted(set(left)|set(right))
            np.testing.assert_allclose([left.get(n,0) for n in counts],[right.get(n,0) for n in counts],rtol=0,atol=1e-12)
            np.testing.assert_allclose(np.cumsum([left.get(n,0) for n in counts]),np.cumsum([right.get(n,0) for n in counts]),rtol=0,atol=1e-12)
            assert set(left)=={1,2,3,4,5,8,9,16,17,41}  # Full laws, not just six output-class totals.
            for days in (0,2,28):
                assert first_session_share(native,'unused',True,days,prior_session_count=prior,older_session_count=older)==pytest.approx(
                    first_session_share(restored,'group',False,days,prior_session_count=prior,older_session_count=older),abs=1e-12)
            different_contexts.append(left[41])
    assert np.ptp(different_contexts)>1e-3


def test_class_materialization_does_not_change_existing_fallback_or_entry_draws(native_memory):
    native,profiles=native_memory
    legacy=deepcopy(native);legacy['schema_version']=3
    del legacy['count_memory'],legacy['regular_class_banks']
    old=materialize_visit_timing(aggregate_visit_timing(legacy,profiles),{'dataset':'fixture'})
    modern=materialize_visit_timing(aggregate_visit_timing(native,profiles),{'dataset':'fixture'})
    for key in ('entry_pool','regular_pool','regular_stratum_banks','entry_profile_banks','regular_profile_banks','regular_count_banks'):
        assert modern[key]==old[key]
    for prior in (0,1,4,16):
        rng0,rng1=np.random.default_rng(42),np.random.default_rng(42)
        for _ in range(5):
            assert sample_session_offsets(modern,'group',False,bool(prior),rng1,prior_session_count=prior,older_session_count=None)==(
                sample_session_offsets(old,'group',False,bool(prior),rng0,prior_session_count=prior))


@pytest.mark.parametrize('bad',['head','classes','version'])
def test_malformed_memory_transport_is_rejected(native_memory,bad):
    native,profiles=native_memory
    calibration=aggregate_visit_timing(native,profiles)
    if bad=='head':calibration.pop('count_memory')
    elif bad=='classes':calibration.pop('regular_classes')
    else:calibration['schema_version']=3
    with pytest.raises(ValueError,match='memory|matching'):
        materialize_visit_timing(calibration,{'dataset':'fixture'})
