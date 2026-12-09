# Project time units

- Use weeks as the default for simulation, visit/return scheduling, session gaps, analysis and feature engineering: reference clocks, aggregation windows, recency, prediction horizons, and cart expiry.
- The default activity and return window is four weeks (28 days), never a calendar month or a 30-day window.
- Use the canonical weekly contract: 104 weeks total, 52 weeks before/after, and 4/8/13-week feature windows. Derive days or seconds only for timestamp arithmetic.
- Preserve raw event timestamps. Do not silently relabel day-based features or rescale fitted model inputs; update feature versions, consumers, and compatibility handling together.
- Follow the domain-specific instructions in nested `AGENTS.md` files.

# Dependencies

- Declare every third-party library in the root `requirements.txt` only, and record the verified version in `requirements-lock.txt`. Do not add requirements files inside module directories. `simulator/pyproject.toml` remains the simulator package's own declaration, and `final_strategy/requirements-highspy.txt` is the one optional backend.
- Install from the repository root with `python -m pip install -r requirements.txt -c requirements-lock.txt`. Change a locked version only after reinstalling into a clean virtual environment and running the tests.
- The Docker image installs only from these two root files; new services in `docker-compose.yml` reuse the same image (`build: .`) instead of their own Dockerfile or install step.

# Configuration

- Keep tunable settings (paths, hyperparameters, thresholds) in the module's own section of `config/config.yaml`, read with `--config config/config.yaml`. Do not add per-module config files. Every key in the file must be read by code, and command-line arguments override it.
- The simulator's packaged configuration and the Final Strategy run declarations stay where `config/readme.md` lists them.

# Entry point

- `src/main.py` is the single entry point (`python src/main.py --mode ...`). It runs the modules' existing commands from the repository root and copies their outputs into `models/` and `results/`; keep model logic in the modules.
- Make every new pipeline step reachable from a `--mode` of `src/main.py`, with its outputs under the re-run rule (stop on existing results; `--resume` skips finished steps, `--overwrite` rebuilds) and covered by `tests/test_main.py`. Keys that `src/main.py` reads go in the `simulator`, `monitor`, `optimize` and `outputs` sections of `config/config.yaml`.
- `--resume` refuses a finished step whose inputs changed, using the record in `<results_dir>/pipeline_state.json`. When a step gains a setting or input that changes its results, add it to `built_from` in `src/main.py`. When a module changes the file it writes first or last, update `MARKERS` (which folders `--overwrite` and `--resume` may delete) and `finished_parts` (what `--resume` keeps).
- Folders that `src/main.py` writes must not overlap each other or the repository's source folders; Retention writes only inside `retention/`. `src/main.py` checks this when it loads the settings.
- `--mode optimize` plans with the models that `train`, `uplift` and `clv` exported to `models/`. It writes the Final Strategy model declaration and `planning.json` itself and passes the declaration's SHA-256 to `weekly-plan`. That digest records which files the plan used; it is not an independent approval (`final_strategy/weekly_plan_handoff.md`).

# Simulator validation gate

- Use one fixed seed and 1,000 customers for every generated simulator validation; reuse that dataset across checks. Do not increase customers or seed count without an explicit user request. This budget does not truncate source training data or require enlarging small unit-test fixtures.
- Changes to simulator mechanisms, state, time windows, sampling, calibration or fitted assets must include executable regression tests for the affected probabilities and generated distributions. Follow the detailed contract in `simulator/AGENTS.md`.
- Define the source reference, cohort, denominators, windows, seeds and acceptance tolerances before validation. A historical output is not ground truth; do not relax gates after inspecting results to obtain a pass.
- Commit or create/update a PR for an affected change only after all required existing checks and probability/distribution regressions pass on the final code/config/model combination. Missing, failed, skipped or unrun checks do not count as passing. Rerun affected checks after subsequent behavior or asset changes.
- Record the commands, input/model/code versions and results so a reviewer can reproduce the checks. Keep unsupported long-horizon results explicitly labeled as extrapolation.
- Documentation-only changes with no behavior or fitted-asset impact require content and diff checks, not simulation regeneration or retraining.
