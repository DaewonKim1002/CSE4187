"""Connect audited Weekly Simulator publications to policy analysis and evaluation."""
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
from weakref import WeakKeyDictionary

import pandas as pd

from clv.bundle import file_sha256
from simulate.v4.storage import FEATURE_KEYS
from simulate.v4.weekly_features import WEEKLY_FEATURES

from .budget import _clock
from .inputs import IntegratedInputs
from .policy_bandit import _FixedLogPlanHeld, _search_fixed_log, search_fixed_log
from .policy_comparison import ScopedPolicyFixation, _digest, evaluation_fingerprint
from .policy_execution import _frozen_plan, _same
from .policy_model import ResidualConfig, SplitEvidence, analyze_uplift
from .policy_search import PolicyRun, _decision_fingerprint, _execution_fingerprint, _fingerprint, _json_value
from .policy_value import (
    ASSIGNMENT_DESIGN, IDENTITY, INTERVENTION_SPEC, MONEY_KEYS, ExperimentEvidence,
    _flag, _minor, _plan, _prepare_log, compare_policy_values, evaluate_policy_value,
)
from .retention_prediction_adapter import DEFINITION, STATUSES
from .simulator_cost_inputs import POLICY_ID, _is_balanced_auto, _load_publication, _snapshot_rows
from .validation import CONTEXT_COLUMNS, JOIN_KEYS, InputValidationError, validate_feature_frame
from .segmentation import _revalidate
from .weekly_planning import _check_handoff, build_strategy_decisions
from .weekly_prediction_adapter import WeeklyStrategyInputs, _align, _declaration

_DATASET_FILES = ("raw.sqlite", "raw.manifest.json", "manifest.json", "treatments.parquet", "labels.parquet")
_FEATURE_FILES = ("manifest.json", "feature_store.parquet", "experiment_log.parquet", "treatments.parquet", "labels.parquet")
_DECISION_COLUMNS = (*IDENTITY, *MONEY_KEYS, "selected", "planned_sent_at", "budget_candidate",
                     "expected_cost", "algorithm")


@dataclass(frozen=True)
class SimulatorPolicyValueInputs:
    dataset_directory: Path
    feature_directory: Path
    evidence: ExperimentEvidence
    _audit_json: str

    @property
    def experiment_log(self):
        return self.feature_directory / "experiment_log.parquet"

    @property
    def audit(self):
        return json.loads(self._audit_json)


@dataclass(frozen=True, eq=False)
class WeeklyITTPolicy:
    """Validated evaluation projection with a seal over its rows, summary and scope."""
    _run: PolicyRun
    _audit_json: str
    _seal: str

    @property
    def audit(self):
        return json.loads(self._audit_json)

    @property
    def content_sha256(self):
        return self._seal

    @property
    def decisions(self):
        return self._run.decisions.copy(deep=True)


@dataclass(frozen=True)
class WeeklyITTFixation:
    """Scope a caller's fixation declaration to the exact evaluated policy artifact."""
    scope: ScopedPolicyFixation
    policy_sha256: str


# Keep the validated planning inputs separate from caller-owned policy artifacts.
# Weak keys release the in-process provenance when its policy is discarded.
_PLANNING_SNAPSHOTS = WeakKeyDictionary()
_SUMMARY_FIELDS = (
    "policy_id", "policy_version", "configuration", "configuration_fingerprint", "decision_fingerprint",
    "dataset_id", "as_of_at", "population_count", "selected_customer_count", "total_expected_cost",
    "remaining_budget", "budget", "budget_compliant", "status", "algorithm", "algorithm_version",
    "solver_status", "solver_success", "optimality", "has_valid_solution", "accepted_for_planning",
    "objective_value", "optimality_gap", "solver_dual_bound", "objective_upper_bound",
)


def _require(condition, message):
    if not condition:
        raise InputValidationError("Simulator IPS: " + message)


def _checksums(dataset, features):
    return {f"{kind}/{name}": file_sha256(directory / name)
            for kind, directory, names in (("dataset", dataset, _DATASET_FILES),
                                           ("features", features, _FEATURE_FILES))
            for name in names}


def _load(dataset, feature_dir):
    files = _checksums(dataset, feature_dir)
    generation, manifest, features, tables, log = _load_publication(dataset, feature_dir, all_features=True)
    meta = tables["_metadata"]
    design = meta["coupon_assignment"]
    _require(_is_balanced_auto(design, log), "requires official balanced 1:1 auto assignment")
    _require(isinstance(design.get("assignment_sha256"), str) and len(design["assignment_sha256"]) == 64,
             "missing producer assignment SHA")
    _require(files["dataset/raw.sqlite"] == meta["raw_database_sha256"]
             and all(files[f"dataset/{name}.parquet"] == generation["sidecar_sha256"][name]
                     for name in ("labels", "treatments"))
             and all(files[f"features/{name}"] == manifest["file_sha256"][name]
                     for name in _FEATURE_FILES if name != "manifest.json"), "publication checksum mismatch")
    _require(log.experiment_id.nunique(dropna=False) == 1, "expected one experiment ID")
    path = feature_dir / "experiment_log.parquet"
    evidence = ExperimentEvidence(
        dataset_id=meta["dataset_id"], experiment_id=log.experiment_id.iloc[0],
        raw_database_sha256=meta["raw_database_sha256"],
        assignment_source="simulator_auto:treatments.parquet:" + design["assignment_sha256"],
        assignment_design=ASSIGNMENT_DESIGN, intervention_spec=INTERVENTION_SPEC,
        log_sha256=files["features/experiment_log.parquet"],
    )
    _prepare_log(path, evidence, False)
    # Reconcile positive sends with the producer's highest-unit coupon policy.
    issued = tables["coupons"].loc[tables["coupons"].coupon_id.isin(log.coupon_id.dropna())]
    _require(issued.policy_id.eq(POLICY_ID).all(), "unsupported issued coupon policy")
    _require(files == _checksums(dataset, feature_dir), "publication changed during verification")
    audit = dict(files=files, assignment=design, customers=len(log), observed=int(log.outcome_observed.sum()),
                 sent=int(log.actual_sent.sum()), as_of_at=meta["as_of_at"],
                 roster_sha256=_fingerprint(_snapshot_rows(features[list(FEATURE_KEYS)]).reset_index().to_dict("records")),
                 evaluation_fingerprint=evaluation_fingerprint(path, evidence), publication_sha256=_fingerprint(files),
                 feature_scope="all_weekly_kit39_reconstructed", randomization_independently_verified=False)
    return SimulatorPolicyValueInputs(dataset, feature_dir, evidence, json.dumps(audit, sort_keys=True)), features


def load_simulator_policy_value_inputs(dataset_directory, feature_directory):
    """Verify the source ledger, official auto assignment and complete KIT39 publication."""
    return _load(Path(dataset_directory).resolve(), Path(feature_directory).resolve())[0]


def _verified(inputs):
    _require(type(inputs) is SimulatorPolicyValueInputs, "verified Simulator publication required")
    current, features = _load(inputs.dataset_directory, inputs.feature_directory)
    _require(inputs == current, "publication or evidence differs from loaded source")
    return current, features


def _same_features(actual, expected):
    columns = [*FEATURE_KEYS, *WEEKLY_FEATURES]
    frame = actual[columns].copy()
    frame.attrs["feature_contract"] = expected.attrs["feature_contract"]
    normalized = validate_feature_frame(frame)
    _same("policy Feature versus audited raw", _snapshot_rows(expected[columns]), _snapshot_rows(normalized))


def _stable_summary(summary):
    return {name: summary[name] for name in _SUMMARY_FIELDS} | {
        name: summary[name] for name in ("objective_evidence", "execution_fingerprint") if name in summary}


def _seal(run, audit_json):
    rows = run.decisions.sort_values(list(IDENTITY)).to_dict("records")
    return _fingerprint((_stable_summary(run.summary), rows, audit_json))


def _validated_handoff(handoff, features, *, all_scored=False):
    _require(isinstance(handoff, WeeklyStrategyInputs), "validated Weekly prediction handoff required")
    contents = handoff.snapshot()
    roster, scored = _check_handoff(contents)
    _require(not scored.empty and roster.status.isin(STATUSES).all(), "missing or unsupported scored roster")
    if all_scored:
        _require(len(scored) == len(roster) == len(features), "fixed-log search requires an all-scored ITT roster")
    _same("handoff versus publication roster", _snapshot_rows(features[list(FEATURE_KEYS)]),
          _snapshot_rows(roster[list(FEATURE_KEYS)]))
    _same_features(contents.integrated.data, features.loc[features.customer_id.isin(scored.customer_id)])
    declared = contents.prediction_metadata
    expected = {"churn": declared["churn"], "clv": declared["clv"],
                "uplift": replace(declared["uplift"], value_semantics="probability_difference")}
    _require(contents.integrated.prediction_metadata == expected, "integrated and producer model declarations differ")
    integrated = _revalidate(contents.integrated)
    models = {
        "churn": (DEFINITION, "probability"),
        "uplift": ("purchase_28d_randomized_coupon_v1", "probability_pair"),
        "clv": ("clv_paid_amount_52w_v1", "nonnegative_amount"),
    }
    keys = integrated.data[list(CONTEXT_COLUMNS)].reset_index(drop=True)
    for role, (target, semantics) in models.items():
        meta = declared[role]
        _declaration(asdict(meta), role, target, semantics)
        batch = keys.merge(integrated.prediction_context[role], on=list(JOIN_KEYS), validate="one_to_one")
        _align(keys, batch, role, meta.horizon_value)
    excluded = roster.status.ne("scored")
    retention = contents.producer_metadata["churn"]
    _require(retention.get("status_counts") == roster.status.value_counts().to_dict()
             and retention.get("excluded_rows") == int(excluded.sum())
             and roster.churn_probability.notna().eq(~excluded).all()
             and roster.loc[excluded, "model_exclusion_stage"].eq("retention_prediction").all(),
             "invalid Retention status or exclusion declaration")
    _require(contents.producer_metadata["clv"].get("model_version") == declared["clv"].model_version,
             "CLV producer model declaration differs")
    return WeeklyStrategyInputs(replace(contents, integrated=integrated))


def _validate_scored_actions(audit):
    for row in audit.loc[audit.status.eq("scored"), ["selected", "budget_candidate"]].itertuples(index=False):
        _require(_minor(row.selected, "selected") in (0, 1), "selected requires a binary action")
        _flag(row.budget_candidate, "budget_candidate")


class _PlanningReplayMismatch(InputValidationError):
    """The official Solver replay did not reproduce the submitted plan."""


def _same_replayed_rows(label, expected, actual):
    expected, actual = _snapshot_rows(expected), _snapshot_rows(actual)
    try:
        _same(label, expected, actual)
    except ValueError as exc:
        raise _PlanningReplayMismatch(str(exc)) from exc


def _has_delayed_sends(plan):
    audit = plan.decision_audit
    timed_sends = audit.loc[audit.send.eq(1) & audit.planned_sent_at.notna()]
    return not timed_sends.empty and timed_sends.planned_sent_at.gt(timed_sends.as_of_at).any()


def _replay(handoff, options, features):
    plan = build_strategy_decisions(handoff, **options)
    summary = plan.budget_summary
    if not summary["has_valid_solution"] or not summary["accepted_for_planning"]:
        raise _PlanningReplayMismatch(f"budget_100 Solver replay held: {summary['status']}")
    if _has_delayed_sends(plan):
        raise _PlanningReplayMismatch("unsupported_delayed_send")
    _frozen_plan(plan, features, options)
    return plan


def project_weekly_itt_policy(inputs, plan, handoff, *, planning_inputs):
    """Reproduce budget_100 from build_strategy_decisions() arguments excluding handoff."""
    source, features = _verified(inputs)
    handoff = _validated_handoff(handoff, features)
    options = deepcopy(planning_inputs)
    submitted = deepcopy(plan)
    _validate_scored_actions(submitted.decision_audit)
    _frozen_plan(submitted, features, options)
    expected = _replay(handoff, options, features)
    _same_replayed_rows("budget_100 versus Solver replay", expected.decision_audit, submitted.decision_audit)
    for left, right in ((expected.budget_summary, submitted.budget_summary),
                        (expected.metadata["scenarios"]["budget_100"], submitted.metadata["scenarios"]["budget_100"])):
        if _stable_summary(left) != _stable_summary(right):
            raise _PlanningReplayMismatch("budget_100 Solver evidence differs from replay")
    for name in ("configuration", "prediction_metadata", "producer_metadata", "cost_metadata", "cost_estimation"):
        _require(expected.metadata[name] == submitted.metadata[name], f"budget_100 {name} differs from replay")
    policy = _project_replayed_policy(source, expected, _digest((handoff.snapshot(), options)))
    _PLANNING_SNAPSHOTS[policy] = (handoff, options)
    return policy


def _project_replayed_policy(source, plan, planning_sha256):
    audit = plan.decision_audit
    selected = sorted(audit.loc[audit.send.eq(1), "customer_id"])
    algorithm = plan.budget_summary["algorithm"]
    _validate_scored_actions(audit)
    excluded = audit.status.ne("scored")
    _require(audit.loc[excluded, "expected_cost"].isna().all(), "excluded customer has plan expected cost")
    decisions = audit[list(_DECISION_COLUMNS)].copy()
    decisions["selected"] = decisions.selected.mask(excluded, 0).astype("int64")
    decisions["budget_candidate"] = decisions.budget_candidate.mask(excluded, False).astype(bool)
    _require(sorted(decisions.loc[decisions.selected.eq(1), "customer_id"]) == selected, "ITT changed official selection")
    summary = deepcopy(plan.budget_summary)
    official_sha = summary["decision_fingerprint"]
    summary.update(population_count=len(decisions), decision_fingerprint=_decision_fingerprint(decisions))
    if "objective_evidence" in summary:
        official_execution = summary["execution_fingerprint"]
        summary["execution_fingerprint"] = _execution_fingerprint(summary)
    projection = dict(
        evaluation_fingerprint=source.audit["evaluation_fingerprint"], roster_sha256=source.audit["roster_sha256"],
        publication_sha256=source.audit["publication_sha256"],
        official_decision_fingerprint=official_sha, itt_decision_fingerprint=summary["decision_fingerprint"],
        policy_id=summary["policy_id"], policy_version=summary["policy_version"],
        configuration_fingerprint=summary["configuration_fingerprint"],
        prediction_metadata=plan.metadata["prediction_metadata"], producer_metadata=plan.metadata["producer_metadata"],
        cost_metadata=plan.metadata["cost_metadata"], cost_estimation=plan.metadata["cost_estimation"],
        official_audit_sha256=_fingerprint(_snapshot_rows(audit).reset_index().to_dict("records")),
        budget=summary["budget"], algorithm=algorithm,
        model_exclusions=audit.loc[excluded, ["customer_id", "snapshot_id", "model_exclusion_reason"]]
                              .sort_values("customer_id").to_dict("records"),
        planning_inputs_sha256=planning_sha256, plan_verification="solver_replayed",
        pre_outcome_freeze="unverified", dispatch_authorized=False,
    )
    if "objective_evidence" in summary:
        projection.update(objective_evidence=summary["objective_evidence"], official_execution_fingerprint=official_execution,
                          itt_execution_fingerprint=summary["execution_fingerprint"])
    audit_json = json.dumps(_json_value(projection), sort_keys=True, allow_nan=False)
    run = PolicyRun(decisions, summary)
    table, _, point, provenance, _ = _prepare_log(source.experiment_log, source.evidence, False)
    _plan(run, table, point, provenance)
    return WeeklyITTPolicy(run, audit_json, _seal(run, audit_json))


def _verified_policy(policy, source, features, fixation):
    _require(type(policy) is WeeklyITTPolicy and policy in _PLANNING_SNAPSHOTS,
             "ITT policy requires independent planning snapshot from projection")
    run = deepcopy(policy._run)
    audit_json = policy._audit_json
    audit = json.loads(audit_json)
    _require(_seal(run, audit_json) == policy._seal, "ITT policy content changed")
    _require(_decision_fingerprint(run.decisions) == run.summary["decision_fingerprint"]
             == audit["itt_decision_fingerprint"], "ITT decision fingerprints differ")
    _require(audit["evaluation_fingerprint"] == source.audit["evaluation_fingerprint"]
             and audit["roster_sha256"] == source.audit["roster_sha256"]
             and audit["publication_sha256"] == source.audit["publication_sha256"], "ITT policy source differs")
    handoff, options = _PLANNING_SNAPSHOTS[policy]
    planning_sha256 = _digest((handoff.snapshot(), options))
    handoff = _validated_handoff(handoff, features)
    expected = _project_replayed_policy(source, _replay(handoff, deepcopy(options), features), planning_sha256)
    _same_replayed_rows("ITT policy versus Solver replay", expected.decisions, run.decisions)
    if _stable_summary(run.summary) != _stable_summary(expected._run.summary):
        raise _PlanningReplayMismatch("ITT policy Solver evidence differs from replay")
    _require(audit_json == expected._audit_json and policy._seal == expected._seal,
             "ITT policy summary or audit differs from replay")
    if fixation is not None:
        _require(type(fixation) is WeeklyITTFixation and type(fixation.scope) is ScopedPolicyFixation,
                 "scoped policy fixation bound to the ITT artifact required")
        _require(fixation.policy_sha256 == policy.content_sha256, "fixation policy artifact mismatch")
        fixation = fixation.scope
        _require((fixation.policy_id, fixation.policy_version, fixation.configuration_fingerprint,
                  fixation.evaluation_fingerprint) ==
                 (audit["policy_id"], audit["policy_version"], audit["configuration_fingerprint"],
                  audit["evaluation_fingerprint"]), "fixation scope mismatch")
        fixation = fixation.fixation
        if "objective_evidence" in run.summary:
            from dataclasses import replace
            fixation = replace(fixation, execution_fingerprint=run.summary["execution_fingerprint"])
    return expected._run, fixation


def evaluate_simulator_policy_value(inputs, policy, *, fixation=None, warn_ess_below=None):
    source, features = _verified(inputs)
    run, declared = _verified_policy(policy, source, features, fixation)
    result = evaluate_policy_value(run, source.experiment_log, evidence=source.evidence, fixation=declared,
                                   warn_ess_below=warn_ess_below)
    result.summary.update(exploratory=True, pre_outcome_freeze="unverified", itt_projection=policy.audit)
    return result


def compare_simulator_policy_values(inputs, left, right, *, left_fixation=None, right_fixation=None,
                                    warn_ess_below=None):
    source, features = _verified(inputs)
    left_run, left_declared = _verified_policy(left, source, features, left_fixation)
    right_run, right_declared = _verified_policy(right, source, features, right_fixation)
    result = compare_policy_values(
        left_run, right_run, source.experiment_log, evidence=source.evidence, left_fixation=left_declared,
        right_fixation=right_declared, warn_ess_below=warn_ess_below,
    )
    result.summary.update(exploratory=True, pre_outcome_freeze="unverified",
                          left_itt_projection=left.audit, right_itt_projection=right.audit)
    for side in ("left", "right"):
        result.summary[side].update(exploratory=True, pre_outcome_freeze="unverified")
    return result


def analyze_simulator_uplift(inputs: SimulatorPolicyValueInputs, handoff: WeeklyStrategyInputs, *,
                             roles: pd.DataFrame, split: SplitEvidence, cuts=(), quantiles=(), churn_cuts=(),
                             min_arm: int, min_events: int, extra_features=(),
                             model_config: ResidualConfig | None = None) -> dict:
    """Run Phase C on a verified publication with an all-scored decision roster."""
    source, features = _verified(inputs)
    handoff = _validated_handoff(handoff, features, all_scored=True)
    return analyze_uplift(
        handoff.integrated, source.experiment_log, evidence=source.evidence, roles=roles, split=split,
        cuts=cuts, quantiles=quantiles, churn_cuts=churn_cuts, min_arm=min_arm, min_events=min_events,
        extra_features=extra_features, model_config=model_config, allow_unverified_log=False,
    )


def search_simulator_fixed_log(inputs, candidate_set, *, handoff, method, seed, max_evaluations, search_inputs):
    """Reuse Phase D for a verified all-scored Weekly handoff."""
    source, features = _verified(inputs)
    handoff = _validated_handoff(handoff, features, all_scored=True)
    integrated = handoff.integrated
    options = deepcopy(search_inputs)
    supplied = options.get("inputs")
    _require(isinstance(supplied, IntegratedInputs), "fixed-log search requires integrated inputs")
    supplied = _revalidate(supplied)
    _same("fixed-log search versus handoff", _snapshot_rows(integrated.data), _snapshot_rows(supplied.data))
    _require(supplied.prediction_metadata == integrated.prediction_metadata,
             "fixed-log prediction declarations differ")
    for role in integrated.prediction_context:
        _same(f"fixed-log {role} prediction context", _snapshot_rows(integrated.prediction_context[role]),
              _snapshot_rows(supplied.prediction_context[role]))
    point = features.as_of_at.iloc[0]
    _require(options.get("dataset_id", source.evidence.dataset_id) == source.evidence.dataset_id
             and _clock(options.get("as_of_at", point), "fixed-log as_of_at") == point,
             "fixed-log search cohort differs from publication")
    options.update(inputs=integrated, dataset_id=source.evidence.dataset_id, as_of_at=point)
    result = search_fixed_log(candidate_set, method=method, seed=seed, max_evaluations=max_evaluations,
                              search_inputs=options, experiment_log=source.experiment_log, evidence=source.evidence)
    result.report.update(exploratory=True, pre_outcome_freeze="unverified",
                         evaluation_fingerprint=source.audit["evaluation_fingerprint"])
    return result


def search_simulator_weekly_fixed_log(inputs, candidate_set, *, handoff, method, seed, max_evaluations,
                                      planning_inputs):
    """Compare official Weekly budget_100 candidates on the full, verified ITT log."""
    source, features = _verified(inputs)
    handoff = _validated_handoff(handoff, features)
    _require(isinstance(planning_inputs, dict), "planning_inputs must be a dictionary")
    _require("segmentation_eligibility" not in planning_inputs,
             "segmentation_eligibility is unsupported for Weekly planning")
    _require("handoff" not in planning_inputs, "pass handoff separately from planning_inputs")
    common = deepcopy(planning_inputs)

    def build(profile):
        options = deepcopy(common)
        options["profile"] = profile
        plan = build_strategy_decisions(handoff, **options)
        summary = plan.budget_summary
        if not summary["has_valid_solution"] or not summary["accepted_for_planning"]:
            raise _FixedLogPlanHeld(summary["status"])
        if _has_delayed_sends(plan):
            raise _FixedLogPlanHeld("unsupported_delayed_send")
        try:
            return project_weekly_itt_policy(source, plan, handoff, planning_inputs=options)
        except _PlanningReplayMismatch as exc:
            raise _FixedLogPlanHeld(str(exc)) from exc

    def evaluate(policy):
        try:
            return evaluate_simulator_policy_value(source, policy)
        except _PlanningReplayMismatch as exc:
            raise _FixedLogPlanHeld(str(exc)) from exc

    def compare(left, right):
        try:
            return compare_simulator_policy_values(source, left, right)
        except _PlanningReplayMismatch as exc:
            raise _FixedLogPlanHeld(str(exc)) from exc

    result = _search_fixed_log(candidate_set, method=method, seed=seed, max_evaluations=max_evaluations,
                               build=build, evaluate=evaluate, compare=compare)
    report = result.report
    p0 = report["results"].get("P0")
    if p0 is None:
        registered = any(arm["policy_id"] == "P0" for arm in report["arms"])
        p0_reason = "p0_not_attempted" if registered else "p0_not_registered"
    else:
        p0_reason = p0["reason"]
    if "objective" in common:
        report["allocation_objective"] = common["objective"]
    report.update(planning_path="weekly_budget_100", p0_hold_reason=p0_reason, exploratory=True,
                  pre_outcome_freeze="unverified", causal_interpretation="unverified",
                  evaluation_fingerprint=source.audit["evaluation_fingerprint"])
    return result
