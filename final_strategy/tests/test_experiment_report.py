"""Report output preserves verified statistics and unavailable accounting."""

import csv
from hashlib import sha256
import json

import pytest

from final_strategy import experiment_report
from final_strategy.experiment_spec import ExperimentSpec


def test_report_keeps_censoring_holm_and_zero_distinct(tmp_path, monkeypatch):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    spec = ExperimentSpec("fixture", "1", (1, 1, 1, 1, 1)).to_dict()
    complete = {
        "n_itt": 10, "n_observed": 10, "n_censored": 0, "purchase_rate_itt": 0.2, "churn_rate_itt": 0.6,
        "n_requested": 2, "n_sent": 2, "n_failed": 0,
        "money": {"itt_paid_minor": 123, "send_cost_minor": 12, "itt_coupon_discount_minor": 5,
                  "realized_spend_minor": 17, "expected_cost_minor": "15.0", "budget_minor": "15",
                  "plan_within_budget": True, "realized_budget_status": "over_budget"},
    }
    initial = complete | {"purchase_rate_itt": 0.0, "money": complete["money"] | {
        "budget_minor": "0", "realized_spend_minor": 0, "realized_budget_status": "within_budget"}}
    censored = complete | {"n_observed": 9, "n_censored": 1, "purchase_rate_itt": None, "churn_rate_itt": None,
        "money": complete["money"] | {"itt_paid_minor": None, "itt_coupon_discount_minor": None,
                                     "realized_spend_minor": None, "realized_budget_status": "unknown_censored"}}
    comparison = dict(baseline_arm="B", comparison_arm="D2", confidence_interval=[-0.09, 0.11],
                      confidence_interval_method="newcombe_wilson", multiplicity_adjusted=False,
                      raw_p_value=0.08, adjusted_p_value=0.16, confirmatory_decision="do_not_reject")
    analysis = dict(by_arm={"A": initial, "B": complete, "C": censored, "D1": complete, "D2": complete},
                    currency="USD", amount_unit="0.01", experiment_id="fixture", evaluation_dataset_id="dataset",
                    metrics={}, holm={"status": "applied"}, limitations=[], primary_comparisons=[comparison],
                    secondary_comparisons=[], exploratory_churn_comparisons=[])
    plans = {arm: {"solver_kind": "greedy", "solver_summary": {"solver_time": 0, "execution_time": 0.5},
                   "accepted_for_planning": True} for arm, _ in spec["arms"]}
    for name, document in (("spec", spec), ("manifest", {"arms": plans}), ("analysis", analysis)):
        (bundle / f"{name}.json").write_text(json.dumps(document), encoding="utf-8")
    receipt = dict(execution_id="unit-test", elapsed_seconds=12, design_status="planning_unapproved",
                   causal_interpretation="unverified", dispatch_authorized=False,
                   files={name: sha256((bundle / name).read_bytes()).hexdigest()
                          for name in ("spec.json", "manifest.json", "analysis.json")})
    checks = []

    def verify(path):
        checks.append(path)
        return receipt

    monkeypatch.setattr(experiment_report, "verify_experiment_receipt", verify)
    output = experiment_report.export_experiment_report(bundle, tmp_path / "report")
    assert checks == [bundle]
    report = json.loads((output / "summary.json").read_bytes())
    assert report["arms"][0]["budget_utilization_ratio"] is None and report["arms"][0]["purchase_rate_itt"] == 0
    assert report["arms"][2]["realized_spend_minor"] is None and report["arms"][2]["n_censored"] == 1
    assert report["arms"][1]["realized_budget_status"] == "over_budget"
    assert float(report["arms"][1]["budget_utilization_ratio"]) == pytest.approx(17 / 15)
    assert report["comparisons"] == [comparison] and report["holm"] == analysis["holm"]
    assert report["roi"] is None and report["roi_reason"] == "roi_definition_unresolved"
    with (output / "arms.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]["purchase_rate_itt"] == "0.0" and rows[2]["purchase_rate_itt"] == ""
    assert rows[1]["itt_paid_minor"] == str(report["arms"][1]["itt_paid_minor"])
    with (output / "comparisons.csv").open(newline="", encoding="utf-8") as stream:
        row = next(csv.DictReader(stream))
    assert row["ci_lower"] == "-0.09" and row["adjusted_p_value"] == "0.16"
    assert (output / "metrics.png").read_bytes().startswith(b"\x89PNG")
    with pytest.raises(FileExistsError):
        experiment_report.export_experiment_report(bundle, output)
    with pytest.raises(ValueError, match="outside"):
        experiment_report.export_experiment_report(bundle, bundle / "report")
    with (bundle / "analysis.json").open("a", encoding="utf-8") as stream:
        stream.write(" ")
    with pytest.raises(ValueError, match="artifact changed"):
        experiment_report.export_experiment_report(bundle, tmp_path / "mismatched")
    assert not (tmp_path / "mismatched").exists()


def test_report_refuses_unverified_bundle(tmp_path):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    with pytest.raises(ValueError, match="successful experiment receipt"):
        experiment_report.export_experiment_report(bundle, tmp_path / "report")
    assert not (tmp_path / "report").exists()
