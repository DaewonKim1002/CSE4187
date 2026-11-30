# Run declarations

A run declaration holds local artifact references and the options for stages you intend to use. It uses the current Weekly Simulator and Final Strategy contracts. The example below describes a draft experiment. Paths, dates, budget, allocation and sample-size assumptions are examples to replace before use.

```json
{
  "schema_version": 1,
  "run_id": "example",
  "output_directory": "runs/example",
  "models": {
    "retention": {"path": "models/retention/bundle.joblib", "version": "expected-retention-version"},
    "uplift": {},
    "clv": {"path": "models/clv"}
  },
  "cohorts": {
    "cost_training": {"dataset_directory": "cost/train/dataset", "feature_directory": "cost/train/features"},
    "cost_validation": {"dataset_directory": "cost/holdout/dataset", "feature_directory": "cost/holdout/features"}
  },
  "selected_policy": {"path": "policies/selected.json"},
  "stages": {
    "cost": {
      "frozen_at": "2026-12-14T00:00:00+09:00",
      "config": {
        "version": "cost-example-v1",
        "min_requests": 100,
        "min_redemptions": 20,
        "send_places": 0,
        "probability_places": 4,
        "discount_places": 2,
        "decimal_places": 6,
        "purchase_count_4w_threshold": null
      }
    },
    "final_runner": {
      "simulator_config": "simulator/population.yaml",
      "n_customers": 1000,
      "simulator_seed": 17104,
      "assignment_seed": 21,
      "random_seed": 29,
      "budget_per_customer": "150.00",
      "experiment": {"experiment_id": "example", "version": "v1", "allocation_weights": [1, 1, 1, 1, 1]},
      "planning": {
        "reporting": {
          "high_value_threshold": 100,
          "churn_threshold": 0.5,
          "uplift_tolerance": 0.01,
          "new_history_weeks": 1,
          "baseline_purchase_threshold": 0.5
        },
        "history_policy": {
          "block_active_unused": true,
          "block_previously_redeemed": false,
          "minimum_send_interval": "0d"
        },
        "solver_config": {"time_limit": 30}
      }
    }
  }
}
```

## Load and resolve

```python
from final_strategy.run_spec import load_run_spec, resolve_stage_inputs, save_run_spec

spec = load_run_spec("configs/run.json")
cost = resolve_stage_inputs(spec, "cost")
save_run_spec(spec, "configs/run-resolved.json")
```

The required common fields are `schema_version`, `run_id` and `output_directory`. The optional blocks are `models`, `cohorts`, `selected_policy` and `stages`. The loader validates the JSON declaration and normalizes paths relative to the JSON file's directory. Saved declarations use absolute paths so they can be reopened from a different working directory. Saving requires a new filename. `to_dict()` returns an independent copy.

A draft may omit unavailable model paths and stages. Resolving a stage checks its required references and validates or loads only its inputs. A missing Uplift file leaves the cost stage available. It blocks a prediction stage without substituting another model. Optional model `version`, `training_roster`, `selection_roster` and `namespace` travel as references for the caller. The loader checks model paths without deserializing models. The caller checks expected versions against producer outputs and uses a confirmed common namespace before supplying combined training IDs to the Runner.

Each publication takes `dataset_directory` and `feature_directory`. Optional `dataset_id`, `as_of_at` and `observation_end_at` pin fields from the dataset Manifest. The Feature Manifest carries `raw_database_sha256` and must agree with the dataset Manifest on `dataset_id`. An existing `final_evaluation` publication requires both identity pins. Timestamps must include a timezone. Reference pins complement the existing raw and Feature Store verification. Path and key checks alone cannot demonstrate statistical independence.

## Inputs by stage

- **`cost`** requires `cost_training` and `cost_validation`, plus `config` and `frozen_at`. It returns keyword groups `estimate` and `evaluate`. Pass the first to `estimate_simulator_coupon_costs()`. Use its result with `freeze_coupon_costs()` and `evaluate_coupon_costs(estimate, **cost["evaluate"], frozen_costs=...)`. The optional evaluation `budget` is a `Budget` declaration. The existing estimator enforces cohort separation and `training observation end <= frozen_at <= evaluation cutoff` when called. The resolution step verifies both publications and can read the **cost** evaluation log. Resolve it only when ready to use that separate cost holdout.
- **`phase_c`** requires model paths, `phase_c_development`, a `roles` Parquet with `customer_id` and `role`, a `split` declaration for `SplitEvidence`, `min_arm`, `min_events` and the four `generate_candidates()` options under `candidates`. Optional `cuts`, `quantiles`, `churn_cuts`, `extra_features` and `model_config` follow the existing analyzer. Run `predict_weekly_inputs(**inputs["prediction"])` explicitly, supply its handoff to `analyze_simulator_uplift(handoff=..., **inputs["analysis"])`, then pass the analysis to `generate_candidates(analysis, **inputs["candidates"])`. The existing analyzer checks the complete scored roster and roles.
- **`policy_search`** requires model paths, the `policy_search` publication, `planning`, `method`, `seed` and `max_evaluations`. Phase C and policy search may reference the same development publication. `planning` uses the existing `budget`, `reporting`, `history_context`, `history_policy`, `algorithm` and Parquet references for `eligibility`, `coupons` and `redemptions`. Optional `solver_config` and `hybrid_config` use the original constructors. A supplied `cost_inputs` Parquet requires `cost_metadata`. Otherwise provide a fresh `CostEstimate` to the Weekly planning arguments separately. `search` supplies keywords for `search_simulator_weekly_fixed_log()` after adding a `candidate_set` and a handoff. `phase_a` supplies the planning options for `run_policy_search()` after adding the scored `inputs` and candidates. Phase A requires an explicit cost table and metadata. Optional `comparison` takes `scenario_id`, caller-selected `pareto_directions`, and optional `pairs` and `include_exploratory`. The resolved group binds the verified development log and evidence. Add scored `inputs` and explicit costs to its `search_inputs` before calling `compare_policies()`.
- **`final_evaluation`** consumes an existing, separate official publication for offline IPS. It requires the `final_evaluation` publication, model paths, `selected_policy` and the same `planning` shape. The result contains `prediction`, `planning` with the restored policy and a verified `source`. The caller produces a new plan and projects it with `project_weekly_itt_policy()` before evaluation. Before opening a cost or development log, the resolver checks an existing final publication's Dataset and Feature Manifests against its declared identity, then checks for a shared dataset ID or ledger SHA. Only the final Manifest files are read by this check. Both final directories may be absent in a draft, but a partial publication or a missing or invalid Manifest blocks resolution. If both directories are absent, the declared identity is reserved. The spec also rejects development table paths inside the declared final publication. Access outside this API remains governed by the caller's environment.
- **`final_runner`** resolves a new five-arm execution. It requires model paths, `selected_policy`, `experiment`, a budget, the three seeds, `n_customers` and `planning` with `reporting` and `history_policy`. Optional `simulator_config` falls back to the existing Runner default when omitted. Optional `power_scenarios` uses `PowerScenario` fields and calls `plan_sample_size()`. Optional `training_customer_ids` references a JSON array of strings in the evaluation namespace. The output directory and future raw ledger may be absent. Pass the returned `runner` keywords to `run_experiment()` with a caller-provided `prepare_inputs(features, clv_history)`. The callback returns the three raw producer batches and options. Combine the restored profile and settings in `planning` with the new baseline's eligibility, history and independently estimated costs. The combined `WeeklyStrategyInputs` returned by `predict_weekly_inputs()` is a separate API result.

The Runner already produces a Manifest, analysis and a verification receipt. Use its existing reader and analyzers in the authorized evaluation stage. The run declaration does not run inference, search, generate simulator data, choose a winning policy, or grant execution approval. The selected policy is stored in the existing policy JSON format. Its configuration fingerprint can be pinned separately. Previous decisions and costs belong to their original population.

Official Weekly Uplift and independent cost/evaluation publications must be supplied before the corresponding real stages can run. The configuration and fixture tests do not attest actual model performance, independent assignment, or the time at which a policy or cost estimate was frozen.
