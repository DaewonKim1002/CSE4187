# Project time units

- Use weeks as the default for simulation, visit/return scheduling, session gaps, analysis and feature engineering: reference clocks, aggregation windows, recency, prediction horizons, and cart expiry.
- The default activity and return window is four weeks (28 days), never a calendar month or a 30-day window.
- Use the canonical weekly contract: 104 weeks total, 52 weeks before/after, and 4/8/13-week feature windows. Derive days or seconds only for timestamp arithmetic.
- Preserve raw event timestamps. Do not silently relabel day-based features or rescale fitted model inputs; update feature versions, consumers, and compatibility handling together.
- Follow the domain-specific instructions in nested `AGENTS.md` files.

# Simulator validation gate

- Use one fixed seed and 1,000 customers for every generated simulator validation; reuse that dataset across checks. Do not increase customers or seed count without an explicit user request. This budget does not truncate source training data or require enlarging small unit-test fixtures.
- Changes to simulator mechanisms, state, time windows, sampling, calibration or fitted assets must include executable regression tests for the affected probabilities and generated distributions. Follow the detailed contract in `simulator/AGENTS.md`.
- Define the source reference, cohort, denominators, windows, seeds and acceptance tolerances before validation. A historical output is not ground truth; do not relax gates after inspecting results to obtain a pass.
- Commit or create/update a PR for an affected change only after all required existing checks and probability/distribution regressions pass on the final code/config/model combination. Missing, failed, skipped or unrun checks do not count as passing. Rerun affected checks after subsequent behavior or asset changes.
- Record the commands, input/model/code versions and results so a reviewer can reproduce the checks. Keep unsupported long-horizon results explicitly labeled as extrapolation.
- Documentation-only changes with no behavior or fitted-asset impact require content and diff checks, not simulation regeneration or retraining.
