"""Anonymous count-conditioned transport and unchanged legacy schedule draws."""
from collections import Counter
from copy import deepcopy
from fractions import Fraction
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from simulate.v4.irl.fit_visit_timing import _pack, fit_visit_timing, first_session_share, sample_session_offsets
from simulate.v4.simulator.population_timing import aggregate_visit_timing, materialize_visit_timing


def _users(train, count):
    return [str(i) for i in range(1000) if (hashlib.sha256(f"42:{i}".encode()).digest()[0]<205)==train][:count]


def _pid(uid):
    return hashlib.sha256(f"cosmetics:{uid}".encode()).hexdigest()[:16]


def _legacy_source():
    a,b,c,d=_users(True,4)
    heldout=_users(False,1)[0]
    times={a:["2019-10-01T09:00Z","2019-10-01T09:00Z","2019-10-01T10:00Z",
              "2019-11-05T08:00Z","2019-11-05T08:00Z","2019-11-10T16:00Z","2019-12-01T16:00Z"],
        b:["2019-10-10T18:00Z","2019-11-01T18:00Z","2019-12-29T20:00Z"],
        c:["2019-10-01T20:00Z","2019-12-05T15:00Z"],d:["2019-12-30T05:00Z","2020-02-01T05:00Z"],
        heldout:["2019-10-02T23:00Z","2019-10-31T17:00Z","2019-11-30T16:00Z"]}
    rows=pd.DataFrame([{"user_id":uid,"session":f"{uid}:{i}","at":pd.Timestamp(at)}
                       for uid,values in times.items() for i,at in enumerate(values)])
    return rows,[{"profile_id":_pid(uid),"home_group":"group"} for uid in times]


@pytest.mark.parametrize("weeks,grouped,expected",[
    (None,False,"b80e0d3d02f7cefb0119e03bb6870828ca022ee7d4311cde61f2fc42d5017fb6"),
    (None,True,"982ff08f07bb4d98774c0caf7891728b91c143d5a6502d740ab6ca9705261853"),
    (4,False,"e449bd4ac078e562fe5be62345e99f543dd91c126fc1c63e4bf46c3b00034b7a"),
    (4,True,"d77db033aa7c683931a595f604a2f03f37abc1160a218d59813f0c05455af136"),
])
def test_legacy_materialization_is_bitwise_unchanged(weeks,grouped,expected):
    rows,profiles=_legacy_source()
    model=fit_visit_timing(rows,"2019-10-01T00:00:00Z","2020-03-01T00:00:00Z",horizon_weeks=weeks)
    generated=materialize_visit_timing(aggregate_visit_timing(model,profiles if grouped else None),{"dataset":"fixture"})
    encoded=json.dumps(generated,sort_keys=True,separators=(",",":")).encode()
    assert hashlib.sha256(encoded).hexdigest()==expected


@pytest.fixture
def count_source():
    users=_users(True,32)
    dates=["2019-10-01","2019-10-15","2019-11-01","2019-11-05","2019-11-07",
           "2019-11-28","2019-12-01","2019-12-06","2019-12-10","2019-12-15","2019-12-27","2020-01-02"]
    rows=pd.DataFrame([{"user_id":uid,"session":f"{uid}:{i}","at":pd.Timestamp(date+"T10:00:00Z")}
                       for uid in users for i,date in enumerate(dates)])
    profiles=[{"profile_id":_pid(uid),"home_group":"group"} for uid in users]
    return rows,profiles


def _fit_count(rows,enabled):
    return fit_visit_timing(rows,"2019-10-01T00:00:00Z","2020-03-01T00:00:00Z",
                            horizon_weeks=4,condition_on_count=enabled)


def _count_probabilities(bank):
    counts=Counter()
    for offsets,frequency in zip(bank["offsets_seconds"],bank["frequencies"]):
        counts[len(offsets)]+=frequency
    return {count:Fraction(frequency,bank["observed_windows"]) for count,frequency in counts.items()}


def test_count_transport_retains_fitted_frequency_metadata_and_drops_individual_ids(count_source):
    rows,profiles=count_source
    original=_fit_count(rows,True)
    calibration=aggregate_visit_timing(original,profiles)
    generated=materialize_visit_timing(calibration,{"dataset":"fixture"})
    assert calibration["population_schema_version"]==generated["schema_version"]==3
    assert calibration["count_conditioning"]==generated["count_conditioning"]==original["count_conditioning"]
    assert generated==materialize_visit_timing(calibration,{"dataset":"fixture"})
    assert generated["regular_count_banks"]
    assert set(generated["regular_count_banks"])==set(original["regular_count_banks"])
    for key,bank in original["regular_count_banks"].items():
        restored=generated["regular_count_banks"][key]
        assert _count_probabilities(restored)==_count_probabilities(bank)
        assert restored["observed_windows"]==2048*bank["observed_windows"]
        assert all(0<=offset<28*86400 for offsets in restored["offsets_seconds"] for offset in offsets)
    serialized=json.dumps(calibration)+json.dumps(generated)
    assert all(profile["profile_id"] not in serialized for profile in profiles)
    calibration["count_conditioning"]["bin_lower_bounds"][0]=99
    assert original["count_conditioning"]["bin_lower_bounds"][0]==generated["count_conditioning"]["bin_lower_bounds"][0]==0


def test_extra_count_banks_leave_entry_and_existing_group_rng_draws_unchanged(count_source):
    rows,profiles=count_source
    legacy=materialize_visit_timing(aggregate_visit_timing(_fit_count(rows,False),profiles),{"dataset":"fixture"})
    modern=materialize_visit_timing(aggregate_visit_timing(_fit_count(rows,True),profiles),{"dataset":"fixture"})
    for key in ("entry_pool","regular_pool","regular_stratum_banks","entry_profile_banks","regular_profile_banks"):
        assert modern[key]==legacy[key]


def test_first_session_cdf_uses_the_same_transported_count_bank(count_source):
    rows,profiles=count_source
    original=_fit_count(rows,True)
    generated=materialize_visit_timing(aggregate_visit_timing(original,profiles),{"dataset":"fixture"})
    for previous_count in (2,3,5):
        expected=first_session_share(original,"unrelated",True,2,prior_session_count=previous_count)
        actual=first_session_share(generated,"unrelated",False,2,prior_session_count=previous_count)
        assert actual==pytest.approx(expected,abs=1e-12)
        assert first_session_share(generated,"unrelated",False,28,prior_session_count=previous_count)==1


def test_sparse_count_transport_uses_global_fallback_without_profile_or_boolean_remixing(count_source):
    rows,profiles=count_source
    original=_fit_count(rows,True)
    generated=materialize_visit_timing(aggregate_visit_timing(original,profiles),{"dataset":"fixture"})
    assert not generated["count_conditioning"]["support"]["0"]["supported"]
    generated["regular_profile_banks"]["group"]={"0":_pack(Counter({(0.,):1})),"1":_pack(Counter({(0.,):1}))}
    expected=first_session_share(original,"unrelated",True,2,prior_session_count=0)
    assert expected<1
    for active in (False,True):
        assert first_session_share(generated,"group",active,2,prior_session_count=0)==pytest.approx(expected)
        assert sample_session_offsets(generated,"group",False,active,np.random.default_rng(42),prior_session_count=0)[1]=="regular_count_pool_fallback"


@pytest.mark.parametrize("broken",["metadata","banks","schema"])
def test_malformed_count_calibration_is_rejected(count_source,broken):
    rows,profiles=count_source
    calibration=deepcopy(aggregate_visit_timing(_fit_count(rows,True),profiles))
    if broken=="metadata":calibration.pop("count_conditioning")
    elif broken=="banks":calibration.pop("regular_count")
    else:calibration["schema_version"]=2
    with pytest.raises(ValueError,match="count"):
        materialize_visit_timing(calibration,{"dataset":"fixture"})
