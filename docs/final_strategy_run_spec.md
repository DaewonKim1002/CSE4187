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
      "simulator_config": "simulator/src/simulate/v4/config/population.yaml",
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

## Four-week allocation and Simulator cohorts

New official runs use `schema_version: 2` with an explicit `objective`. Set
`objective` to `expected_net_value_4w_v1` and declare `models.gross_4w.version`
from the 4-week model in the declared `models.clv` directory. Schema 1 documents
without an objective retain the 52-week CLV objective. An explicit legacy
objective is `uplift_x_clv_52w_v1`.

In `stages.final_runner`, set `customer_id_prefix` for cohort-specific public
customer IDs. The same Simulator seed and prefix are used for baseline and replay.
Use different seeds and prefixes across cost learning, cost validation, policy
development and final evaluation. Continue to verify source and cohort separation.

The four-week objective is purchase uplift × conditional gross purchase amount
less expected coupon cost. The 52-week CLV still supplies the value segment.
The calculation assumes equal conditional gross under each action. Greedy ranks
exact score-to-cost ratios, then breaks ties by exact score and customer ID.
The net-value execution evidence uses version 2. The selected exact Decimal
total is stored as `objective_value_exact` alongside the compatibility display
value. MILP runs on normalized binary64 coefficients and reports their exact
rational conversion errors. Its numerical optimality and approval use the
existing solver checks. A numerical dual bound does not certify the original
Decimal objective. Hybrid certifies the original Decimal scores with exact
rational bounds. An optional numerical worker can propose a selection, which
Hybrid checks against the same exact objective. Hybrid planning approval and
the legacy binary64 priority-score contract are unchanged.

The report
separates planned economics from factual results and keeps realized ROI withheld.
The C arm optimizes uplift. D1 and D2 apply the same four-week objective with
Greedy and MILP respectively. The C–D2 comparison evaluates the full strategy.

Schema 6 uses the producer's next-visit coupon receipt contract. Reporting keeps
its existing no-session values with interpretation pending confirmation of the
producer's conflicting no-session description.

## Load and resolve

```python
from final_strategy.run_spec import load_run_spec, resolve_stage_inputs, save_run_spec

spec = load_run_spec("configs/run.json")
cost = resolve_stage_inputs(spec, "cost")
save_run_spec(spec, "configs/run-resolved.json")
```

The common fields are `schema_version`, `run_id` and `output_directory`. Schema 2 also requires `objective`. The optional blocks are `models`, `cohorts`, `selected_policy` and `stages`. The loader validates the JSON declaration and normalizes paths relative to the JSON file's directory. Saved declarations use absolute paths so they can be reopened from a different working directory. Saving requires a new filename. `to_dict()` returns an independent copy.

A draft may omit unavailable model paths and stages. Resolving a stage checks its required references and validates or loads only its inputs. A missing Uplift file leaves the cost stage available. It blocks a prediction stage without substituting another model. Optional model `version`, `training_roster`, `selection_roster` and `namespace` travel as references for the caller. The loader checks model paths without deserializing models. The caller checks expected versions against producer outputs and uses a confirmed common namespace before supplying combined training IDs to the Runner.

Each publication takes `dataset_directory` and `feature_directory`. Optional `dataset_id`, `as_of_at` and `observation_end_at` pin fields from the dataset Manifest. The Feature Manifest carries `raw_database_sha256` and must agree with the dataset Manifest on `dataset_id`. A declared `final_evaluation` publication requires both identity pins, `dataset_id` and `raw_database_sha256`, whether or not its directories exist yet. Timestamps must include a timezone. Reference pins complement the existing raw and Feature Store verification. Path and key checks alone cannot demonstrate statistical independence.

## Inputs by stage

- **`cost`** requires `cost_training` and `cost_validation`, plus `config` and `frozen_at`. It returns keyword groups `estimate` and `evaluate`. Pass the first to `estimate_simulator_coupon_costs()`. Use its result with `freeze_coupon_costs()` and `evaluate_coupon_costs(estimate, **cost["evaluate"], frozen_costs=...)`. The optional evaluation `budget` is a `Budget` declaration. The existing estimator enforces cohort separation and `training observation end <= frozen_at <= evaluation cutoff` when called. The resolution step verifies both publications and can read the **cost** evaluation log. Resolve it only when ready to use that separate cost holdout.
- **`phase_c`** requires model paths, `phase_c_development`, a `roles` Parquet with `customer_id` and `role`, a `split` declaration for `SplitEvidence`, `min_arm`, `min_events` and the four `generate_candidates()` options under `candidates`. Optional `cuts`, `quantiles`, `churn_cuts`, `extra_features` and `model_config` follow the existing analyzer. Run `predict_weekly_inputs(**inputs["prediction"])` explicitly, supply its handoff to `analyze_simulator_uplift(handoff=..., **inputs["analysis"])`, then pass the analysis to `generate_candidates(analysis, **inputs["candidates"])`. The existing analyzer checks the complete scored roster and roles.
- **`policy_search`** requires model paths, the `policy_search` publication, `planning`, `method`, `seed` and `max_evaluations`. Phase C and policy search may reference the same development publication. `planning` uses the existing `budget`, `reporting`, `history_context`, `history_policy`, `algorithm` and Parquet references for `eligibility`, `coupons` and `redemptions`. Optional `solver_config` and `hybrid_config` use the original constructors. A supplied `cost_inputs` Parquet requires `cost_metadata`. Otherwise provide a fresh `CostEstimate` to the Weekly planning arguments separately. `search` supplies keywords for `search_simulator_weekly_fixed_log()` after adding a `candidate_set` and a handoff. `phase_a` supplies the planning options for `run_policy_search()` after adding the scored `inputs` and candidates. Phase A requires an explicit cost table and metadata. Optional `comparison` takes `scenario_id`, caller-selected `pareto_directions`, and optional `pairs` and `include_exploratory`. The resolved group binds the verified development log and evidence. Add scored `inputs` and explicit costs to its `search_inputs` before calling `compare_policies()`.
- **`final_evaluation`** consumes an existing, separate official publication for offline IPS. It requires the `final_evaluation` publication, model paths, `selected_policy` and the same `planning` shape. The result contains `prediction`, `planning` with the restored policy and a verified `source`. The caller produces a new plan and projects it with `project_weekly_itt_policy()` before evaluation. Before opening a cost or development log, the resolver checks an existing final publication's Dataset and Feature Manifests against its declared identity, then checks for a shared dataset ID or ledger SHA. Only the final Manifest files are read by this check. Both final directories may be absent in a draft, but a partial publication or a missing or invalid Manifest blocks resolution. If both directories are absent, the declared identity is reserved. The spec also rejects development table paths inside the declared final publication. Access outside this API remains governed by the caller's environment.
- **`final_runner`** resolves a new five-arm execution. It requires model paths, `selected_policy`, `experiment`, a budget, the three seeds, `n_customers` and `planning` with `reporting` and `history_policy`. Optional `simulator_config` falls back to the existing Runner default when omitted. Optional `power_scenarios` uses `PowerScenario` fields and calls `plan_sample_size()`. Optional `training_customer_ids` references a JSON array of strings in the evaluation namespace. `customer_id_prefix`, `reserve_percentage`, `calibrated_cost` and `baseline_source` are also optional. The output directory and future raw ledger may be absent. Pass the returned `runner` keywords to `run_experiment()` with a caller-provided `prepare_inputs(features, clv_history)`. The callback returns the three raw producer batches and options. Combine the restored profile and settings in `planning` with the new baseline's eligibility, history and independently estimated costs. The combined `WeeklyStrategyInputs` returned by `predict_weekly_inputs()` is a separate API result.

The Runner already produces a Manifest, analysis and a verification receipt. Use its existing reader and analyzers in the authorized evaluation stage. The run declaration does not run inference, search, generate simulator data, choose a winning policy, or grant execution approval. The selected policy is stored in the existing policy JSON format. Its configuration fingerprint can be pinned separately. Previous decisions and costs belong to their original population.

Official Weekly Uplift and independent cost/evaluation publications must be supplied before the corresponding real stages can run. The configuration and fixture tests do not attest actual model performance, independent assignment, or the time at which a policy or cost estimate was frozen.

## Execute stages with the CLI

Install the project's supported Python dependencies in an existing environment. The verified Simulator imports must be importable, for example from an editable Simulator installation or with the repository root and `simulator/src` on `PYTHONPATH`. The report uses the existing Matplotlib dependency. For production model inference install the dependencies for each declared official producer and supply compatible frozen artifacts. The cost and report commands do not need model inference.

Run from the repository root or within the installed environment. The legacy `python -m final_strategy --features ... --predictions ... --config ... --output ...` interface remains available.

```sh
python -m final_strategy run validate --spec run_spec.json
python -m final_strategy run cost --spec run_spec.json
python -m final_strategy run phase-c --spec run_spec.json
python -m final_strategy run search --spec run_spec.json
python -m final_strategy run select --spec run_spec.json --candidate-id P0
python -m final_strategy run experiment --spec runs/example/select/run-spec.json
python -m final_strategy run report --spec runs/example/select/run-spec.json
```

These commands invoke one stage at a time. Use a verified candidate ID that was evaluated by the fixed-log search. The selected spec is a new file. The development spec and search output are kept intact. The draft above illustrates cost and Runner settings. To run all stages add `phase_c_development` and `policy_search` publication references and their stage blocks using the fields in the preceding section.

| Stage | Default location under `output_directory` | Main files |
| --- | --- | --- |
| validate | no output directory | JSON status on stdout |
| cost | `cost/` | `frozen-costs.json`, `cost-evaluation.json` |
| phase-c | `phase-c/` | `analysis.json`, `candidates.json`, `policies/*.json` |
| search | `search/` | `fixed-log.json` with IPS and P0 comparisons, `phase-a-b.json`, candidate rules |
| select | `select/` | `selected-policy.json`, `selection.json`, `run-spec.json` |
| experiment | `experiment/` | completed Runner bundle at `bundle/`, or Runner failure evidence |
| report | `report/` | `arms.csv`, `comparisons.csv`, `summary.json`, `metrics.png` |

Each written stage records a status and references in `stage-manifest.json`. Completed upstream artifacts are checked against the current declaration, file hashes, and the relevant existing source verifiers before reuse. References to models and inputs are recorded as paths and hashes. They are not included as copies of those files. `search`, `select` and `report` accept `--source` to reuse a completed Phase C directory, search directory or Runner bundle. `search` and `experiment` accept `--cost-source` for a completed cost stage. A retry takes a new `--output` directory. Update downstream arguments when consuming outputs from a retry. Exit status 1 indicates execution failure. CLI usage errors and stages that produce only a held result use exit status 2. A failed stage directory is retained for inspection.

To run the final experiment through the CLI add these four fields to `stages.final_runner.planning` together. They must describe the **new baseline's exact IDs, snapshots, cutoff, raw SHA and history** and are checked by the existing Runner. This example uses illustrative paths and identifiers.

```json
{
  "eligibility": "final-cohort/eligibility.parquet",
  "coupons": "final-cohort/coupons.parquet",
  "redemptions": "final-cohort/redemptions.parquet",
  "history_context": {
    "dataset_id": "declared-baseline",
    "raw_database_sha256": "declared-baseline-raw-sha",
    "observed_until_at": "2027-01-04T00:00:00+09:00",
    "source_id": "verified-history",
    "version": "1",
    "known_at": "2027-01-04T00:00:00+09:00"
  }
}
```

With the Python API, `run_workflow(..., prepare_planning=callback)` can supply these four declarations after the baseline is generated. The callback receives copies of the Feature and CLV history frames and returns only the four existing cohort inputs. It does not supply a policy or a cost table. The workflow obtains the official producers' raw batches and uses independent training costs, the saved cost freeze and an audited none baseline to re-estimate costs. Missing eligibility/history cannot default to all eligible. Use `training_customer_ids` when a combined upstream roster is available in the same namespace. The official producer overlap and Runner checks remain in effect.

The report copies the original ITT and comparison results, including Holm status and the unadjusted Newcombe–Wilson interval. Empty CSV cells and JSON nulls identify unavailable values. Realized budget utilization is a decimal ratio encoded as a string and the chart displays it as a percentage. The report retains source currency, amount unit and solver timers. Read the reported ROI hold reason before interpreting financial outcomes. Reporting only verifies the completed bundle and does not regenerate a cohort or run inference.
