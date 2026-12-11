# Reuse a selected policy on a new cohort

Pass the caller-selected `PolicyCandidate` to the persistence functions. This works with P0, Phase C candidates, human-designed profiles and custom declarations.

```python
from final_strategy.policy_persistence import load_policy_candidate, save_policy_candidate

save_policy_candidate(selected_policy, "selected-policy.json")
profile = load_policy_candidate("selected-policy.json")
```

Saving requires a new file in an existing directory. Format version 1 records the policy ID, policy version, description, source, segmentation settings, twelve segment policies and the configuration fingerprint. Minimum uplift is stored as an exact decimal string. Send delays use ISO 8601 durations. NumPy segmentation scalars carry their type and value so that their threshold semantics survive the round trip. Loading rejects a NumPy threshold if the local dtype cannot reproduce the stored decimal value, which can happen with `longdouble` across platforms.

Loading checks the format, rebuilds the settings through the existing policy validators and recomputes the behavior fingerprint. The fingerprint covers the policy rules. The identity and description fields keep their original values and are outside the behavior fingerprint.

Use the restored profile with the new cohort's own weekly handoff, costs, eligibility, history and budget in `build_strategy_decisions()`. For Phase A pass it in the candidates sequence. For the weekly fixed-log search, place it in a `CandidateSet` alongside any explicitly chosen reference policies. The experiment runner accepts it as the `profile` entry in the options from `prepare_inputs()`.

The JSON contains rules only. Plans and decision fingerprints belong to the cohort they were calculated for. Evaluate the new plan with the existing IPS and scoped fixation APIs. A rules file does not establish when a policy was frozen, independent evaluation, or authorization to send coupons.
