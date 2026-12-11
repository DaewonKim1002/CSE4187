
# 50,000-person blocked five-arm experiment

The declaration enrolls five independent 104-week blocks of exactly 10,000 eligible customers, each with 2,000 customers in each arm. The existing Runner performs A (no action), B (random), C (uplift-only MILP), D1 (P0 Greedy), and D2 (P0 MILP). D1 and D2 use the four-week expected net value objective. The CLV classification reference and optimization are local to each block. Budgets are 0 for A and 55,204.760000 minor per other arm per block. They cannot be transferred between blocks. Across all blocks the budget is 1,104,095.200000 minor, with a ceiling of 8,000 requests at the pinned unit cost when enough candidates qualify.

| Block | Simulator | Assignment | Random policy | Customer prefix |
| --- | ---: | ---: | ---: | --- |
| B01 | 17104 | 27104 | 37104 | FINAL-EVAL-B01 |
| B02 | 17105 | 27105 | 37105 | FINAL-EVAL-B02 |
| B03 | 17106 | 27106 | 37106 | FINAL-EVAL-B03 |
| B04 | 17107 | 27107 | 37107 | FINAL-EVAL-B04 |
| B05 | 17108 | 27108 | 37108 | FINAL-EVAL-B05 |

Dates in KST are 2027-01-11 for the start, 2028-01-10 for cutoff, 2028-02-07 for the outcome boundary, and 2029-01-08 for the ledger end, all at midnight. The Solver uses 10 seconds, zero relative gap, and proven solutions only. Stored technical artifacts and successful receipts remain local to their source block.

## Prepare and validate

Use the pinned source snapshot and standard WSL Python 3.12.3. Set the paths for that snapshot, the existing final launch preparation directory, and a new private working directory. Keep the existing 25,165-person declaration and launcher in place. The value supplied in PREFLIGHT_SHA is the recorded SHA-256 of the trusted preflight input.

~~~sh
cd "$BLOCK_SOURCE"
export PYTHONPATH="$BLOCK_SOURCE:$BLOCK_SOURCE/simulator/src"
"$PYTHON" -B -m final_strategy.block_runner prepare \
  --previous "$PREVIOUS_PREPARATION" --preflight-sha256 "$PREFLIGHT_SHA" \
  --declaration "$BLOCK_WORK/blocks.json" --output-root "$BLOCK_WORK/experiment-after-approval"
"$PYTHON" -B -m final_strategy.block_runner validate \
  --declaration "$BLOCK_WORK/blocks.json" --sha256 "$DECLARATION_SHA"
~~~

Record the declaration digest externally before launching. The declaration binds the source, models, cohort references, P0, Simulator config and assets, and frozen cost receipts. Its digest proves content identity. Team approval and a record of the actual pre-outcome approval time are separate evidence. Neither command generates final data, performs inference, or writes to the experiment output directory.

## Execute after approval

~~~sh
"$PYTHON" -B -m final_strategy.block_runner run \
  --declaration "$BLOCK_WORK/blocks.json" --sha256 "$DECLARATION_SHA"
~~~

Run from a durable WSL session or use nohup with shell output redirected into the private working directory. Keep the WSL instance running. Each block has a separate worker process and an attempt directory containing private Runner logs, the official Workflow output, a status, and resource samples. The supervisor checks WSL and Windows available memory, free Swap and disk before dispatch. The 25 GiB free-disk gate includes space for verified publications and unsuccessful attempts. The memory thresholds are operating guards based on earlier measurements, and the full Baseline-plus-Replay peak remains unmeasured. The monitor records worker maximum RSS when available, sampled process-tree RSS and swap, guest Swap and swap-I/O deltas, filesystem growth and wall clock. Process-tree RSS can count shared pages more than once. Filesystem and guest-wide samples can include other processes.

The sequence stops at the first incomplete block. The pre-planning callback uses pre-cutoff SQLite evidence and runs before inference, assignment or Replay. Eligible counts must exactly match the declared block. Completed attempts are reused only after official receipt verification. A diagnosed technical failure can be retried once with the same command plus `--retry-technical B01`, replacing B01 with the failed block ID. Solver, eligibility and input-integrity failures remain blocked.

For an interruption without an exit record, the custodian may authorize one fresh attempt by supplying `--recovery-approval PATH --recovery-approval-sha256 SHA`. Record the approval checksum independently before launch. The version 1 approval binds the original declaration digest, block ID, attempt-001, approved supervisor SHA-256, previous Linux boot and process IDs, and the exact SHA-256 inventory of preserved files. It records the approver, the approval time with a UTC offset, the restart-once authorization, and the custodian's no-outcome-access attestation. Under the existing lock, the supervisor verifies that the interrupted processes are gone and that the previous attempt contains no exit record, failure manifest, or receipt. It writes the authorization inside attempt-002 and starts a new Baseline. Reuse the same approval for the same recovery runtime during later verification or continuation. An authorized attempt consumes the existing one-retry limit even if interrupted while starting. The original declaration and binding remain the experiment identity, and all other runtime sources and frozen inputs must still match.

Progress and resource logs contain operational fields. The Runner internally consumes outcomes and writes verified per-block analysis as part of the receipt. Worker artifacts use a private output tree, but the account that owns them can still read them. Keep per-block outcomes and private worker logs under an operational embargo until all five receipts, enrollment counts, and origin checks pass. The aggregate is then published once as blocked-experiment-report.json. It links the per-customer ITT ledgers, censoring reasons and model exclusions to their original receipts and source digests.

Immediately before opening the next attempt, temporary shortages of available Windows RAM, WSL RAM, swap, or disk trigger checks every 30 seconds for at most 30 minutes under the execution lock. The existing minima and environment checks hold throughout. Completed receipts are not reverified during the wait. A timeout records the remaining shortfalls and leaves the next block pending. For a previously frozen interrupted run, a separate checksum-bound `--resource-wait-approval` and `--resource-wait-approval-sha256` may approve the supervisor-only update. The update references the original recovery approval so the recorded recovery attempt and original declaration remain verifiable.

## Statistical analysis

For a comparison arm a and D2, block h contributes d_h = p_(D2,h) - p_(a,h), where each p divides successes by the originally assigned count in its arm. Weight w_h is the block's originally assigned total divided by the originally assigned total across all blocks. The overall estimate is sum(w_h * d_h). The conservative Neyman variance estimate is sum(w_h^2 * [s_(D2,h)^2/n_(D2,h) + s_(a,h)^2/n_(a,h)]). For the binary endpoint each within-arm term is p*(1-p)/(n-1). Block and overall intervals are nominal 95% Wald intervals clipped to the risk difference parameter range [-1, 1]. Use the two-sided normal test when estimated variance is positive. A zero estimate of variance retains the point estimate and withholds the interval and p-value. Boundary rates can make the normal approximation fragile.

The primary family consists of B vs D2 and C vs D2. The existing Holm adjustment is applied once to the two overall p-values. If any required arm has censored outcomes in any block, that contrast and the family's Holm decisions are withheld. Individual block estimates with complete observation can remain descriptive. The 5% censoring assumption in power planning does not change the actual analysis gate. D1 vs D2 purchase and no-session comparisons are exploratory, with the no-session producer definition still pending. Block effect ranges show heterogeneity descriptively. Generalization across new simulated worlds, realized ROI and dispatch approval remain unresolved. The reported D2–D1 allocation difference compares separate randomized arms under block-local policies.

The previous planning scenarios remain attached. At 50,000 assigned the single-design approximation assumes B 9.248% and C 10.370% baseline purchase rates, uses 0.025 per comparison for planning, and yields 80% MDEs of 1.30 and 1.37 percentage points without loss, or 1.34 and 1.40 with 5% loss. For a block-specific power check, simulate the two correlated contrasts with the shared D2 arm, prespecified block-specific baseline rates, effect heterogeneity, censoring, and the complete analysis gate. Apply Holm to each simulated trial and report individual and joint rejection rates.
