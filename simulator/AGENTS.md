### Time units

- Use weeks by default throughout the simulator and analysis; the activity/return window is four weeks (28 days).
- Preserve historical model/data contracts explicitly; refit or version changed horizons instead of relabeling 30-day parameters.

### Behavior regression tests before commit or PR

- Every mechanism, state, timing, sampling, calibration or model-refit change must add or update executable tests for its affected probabilities and generated behavior, including relevant callers, exports and offline/online paths. Unit tests alone do not validate a changed generated distribution.
- Use one fixed seed and 1,000 customers for every generated validation, reusing the same generated dataset across applicable checks. Reuse a matching cached control when available. Increase neither sample size nor seed count without an explicit user request; source fitting and small unit-test fixtures keep their appropriate sizes.
- Before fitting or validation, freeze the source/cutoff, training and final independent holdout splits, customer/session/order units, cohort eligibility and history support, denominators, time-window boundaries, followup/censoring rules, the fixed seed, sample size, expected changes and justified acceptance tolerances. State aggregation weights where they affect the metric. Use source evidence and statistical uncertainty; do not force previous output rates or tune thresholds on validation results. Keep final holdout outcomes out of fitting and parameter selection.
- Check applicable mathematical and behavioral contracts: finite probabilities in [0,1], normalized probability vectors, valid support, reproducibility and offline/online agreement. Distinguish numerical roundoff tolerances from statistical distribution tolerances. For coupon changes, test no-coupon and zero-effect invariance as well as the declared treatment contrasts by canonical type, using paired initial states where appropriate.
- Run closed-loop generation checks on comparable source and synthetic cohorts. Separately measure activity probability, sessions per active customer, session-gap distributions and persistence of visit intensity, orders per session, buyer/repeat-buyer rates, and affected quantity/spending tails. Inspect relevant personas/components and supported history strata so a pooled average cannot conceal a conditional regression.
- Check the GMM/IRL component mix, supported persona proportions and individual strict-past-to-future behavior within that same 1,000-customer dataset. Distinguish birth-population weights from the eligible panel, persona soft memberships from sampled types, and model approximation error from sampling variation; compare canonical counts with the sum of actual customer probability vectors. Do not infer a hard persona from an unrelated home group or replace an inconclusive check with an unreported pass.
- Use source-supported 4/8/13-week windows where fully observed. Also check the production 104-week rollout and its 52-week pre/post metrics for regressions against the declared contract. Report censoring, unsupported strata and extrapolation explicitly; rollout stability is not empirical validation of an unobserved 52-week outcome.
- Compare the final candidate with both the frozen prior implementation and the source reference. An intentional distribution change needs a source-backed explanation and independently passing validation; update affected expectations and model/version bindings together rather than merely accepting the new numbers.
- Save reproducible commands, seeds, cohort counts, numerators/denominators, tolerances, results and exact code/config/model/input hashes in ignored local artifacts; summarize the evidence and remaining limits in the commit/PR. Do not publish raw customer records or identifiers as test evidence.
- Commit or create/update the PR only when all required existing checks and the affected probability/distribution regressions pass on that final combination. Missing, failed, skipped or unrun checks block publication of the affected change. Changes after validation invalidate the affected results and require rerunning those checks. Documentation-only edits need content/diff verification, not retraining.

### Data Preprocessing & EDA
**Goal** 
1) Using Electronics & Cosmetics, we extract different type of Persona using clustering.
2) Using Tianchi as supplement, we generate uplift hypothesis : CATE analysis
3) CATE analysis includes canonical type distribution analysis : sure-thing, persuadable, sleeping dog, lost cause.
4) Also, period between sessions of the identical user analysis is contained.
5) When goal 1 to 4 are finished, we then do feature engineering : which variables should be used for prediction
6) After that, we make hypothesis of utility function for each behavior including session end.
7) After the session is done, the user model samples delay between two session.
8) Inverse reinforcement learning with maximum entropy method is adopted due to heterogenous persona groups.
9) Estimate each group's parameters : e.g. Q(s, a) = sum of linear combinations of features where coefficient of each feature is parameter.
10) With Tianchi dataset, you must augment uplift term (it can be vector or etc). Also, this augmented formula must be able to replicate the reulst without uplift, and also it must be able to replicate the user behavior with uplift.
11) Period-dealy heterogeneity must be dealt with, and we assume latent factor s.t. its value is updated after the each session. This value determines the gap between the session (and its delay generating process must be stochastic).
12) After estimation is done, you must estimate each type's distribution, and design sampler mechanism as Gaussian Mixture Model.
13) Both offline dataset generator and online simulator must be available.
14) Determine features that are visible to each agent.
15) Determine goal or objective for the task : Reference other simulator papers, and determine one.
16) Make scripts for running various RL agents : Lin-UCB, Lin-TS, TS, UCB, PPO, SAC.

**Tracked Project Tree**
```text
.
├── AGENTS.md
├── README.md
├── pyproject.toml
├── src/
│   ├── analysis/             # existing research functions
│   ├── models/               # existing learning and policy code
│   ├── preprocessing/
│   ├── simulate/
│   │   └── v4/               # configuration, simulator, IRL, data, features and validation
│   ├── utils/
│   └── cli.py
├── scripts/                  # necessary entry points and SQL examples
└── tests/
```

Raw data, models, generated outputs, reports, notebooks, environments and caches
stay local and are excluded from Git. Preserve these local files when changing
repository tracking. Keep required runtime configuration under `src/`.

**Working Rules**

- Organize code by domain and reusable function, not by dataset or one-off experiment. Keep persona sequence, clustering, and behavior code together under `src/analysis/persona/`; avoid unnecessary nested project-name packages.
- Keep scripts as necessary entry points. Consolidate redundant analysis scripts and reusable utilities, and update callers, tests, and documentation when refactoring.
- Keep experiment results, reports and figures in ignored local directories. Keep concise runtime instructions in `README.md`; do not commit generated research documentation.
- Distinguish observed patterns, simulation assumptions, and identified causal effects. Separate interventions from user actions, prevent future-information leakage, and do not treat missing observations as zero outcomes or confirmed inactivity.
- Persona clusters do not identify canonical response types or individual counterfactuals. State the assumptions and limitations of any uplift or IRL-based model explicitly.
- Preserve user data and useful reproducibility; verify changes and report what was not tested. Check dataset usage and redistribution rights before publication.
