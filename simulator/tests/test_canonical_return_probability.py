import math
import numpy as np
import pytest
from scipy.special import expit,logit

from simulate.v4.simulator.outcomes import shift_return_probability


@pytest.mark.parametrize('baseline',[0.,1.,1e-12,1-1e-12,.2,.8])
def test_canonical_shift_preserves_zero_endpoints_and_direction(baseline):
    assert shift_return_probability(baseline,0.)==baseline
    for shift in (1e-15,.0001,1.,1000.):
        assert shift_return_probability(baseline,-shift)<=baseline<=shift_return_probability(baseline,shift)
    if baseline in (0.,1.):
        assert shift_return_probability(baseline,-1000.)==baseline
        assert shift_return_probability(baseline,1000.)==baseline
    else:
        for shift in (-2.,2.):
            assert shift_return_probability(baseline,shift)==pytest.approx(float(expit(logit(baseline)+shift)),rel=0,abs=1e-16)


@pytest.mark.parametrize('baseline,shift',[(-.1,1.),(1.1,1.),(float('nan'),0.),(.2,float('inf')),(True,1.),(.2,True)])
def test_invalid_canonical_shift_rejected(baseline,shift):
    with pytest.raises(ValueError):shift_return_probability(baseline,shift)
