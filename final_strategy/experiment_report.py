"""Render verified five-arm results without recomputing experiment analysis."""

import csv
from hashlib import sha256
import json
from decimal import Decimal, localcontext
from pathlib import Path

from .experiment_runner import verify_experiment_receipt
from .experiment_economics import economic_arm_metrics
from .allocation_objective import NET_VALUE
from .policy_execution import _publish


def _budget_ratio(spend, budget):
    if spend is None or Decimal(budget) == 0:
        return None
    with localcontext() as context:
        context.prec = 34
        return str(Decimal(spend) / Decimal(budget))


def _arm_rows(spec, analysis, manifest):
    rows = []
    economics = economic_arm_metrics({
        arm: result | {"planned_revenue_net_proxy": (
            (manifest["arms"][arm].get("solver_summary") or {}).get("objective_value_exact")
            or (manifest["arms"][arm].get("solver_summary") or {}).get("expected_net_value")
        ) if manifest["arms"][arm].get("score_definition_id") == NET_VALUE else None}
        for arm, result in analysis["by_arm"].items()
    })
    for arm, strategy in spec["arms"]:
        result = analysis["by_arm"][arm]
        money = result["money"]
        plan = manifest["arms"][arm]
        solver = plan["solver_summary"] or {}
        rows.append(dict(
            arm_id=arm, strategy=strategy, currency=analysis["currency"], amount_unit=analysis["amount_unit"],
            **{name: result[name] for name in (
                "n_itt", "n_observed", "n_censored", "purchase_rate_itt", "churn_rate_itt",
                "n_requested", "n_sent", "n_failed",
            )},
            **{name: money[name] for name in (
                "itt_paid_minor", "send_cost_minor", "itt_coupon_discount_minor", "realized_spend_minor",
                "expected_cost_minor", "budget_minor", "plan_within_budget", "realized_budget_status",
            )},
            budget_utilization_ratio=_budget_ratio(money["realized_spend_minor"], money["budget_minor"]),
            allocation_objective=plan.get("score_definition_id"),
            planned_expected_net_value=solver.get("expected_net_value"),
            gross_4w_model_version=solver.get("objective_evidence", {}).get("gross_model", {}).get("model_version"),
            solver_kind=plan["solver_kind"], solver_status=solver.get("solver_status"),
            plan_status=solver.get("status"), accepted_for_planning=plan["accepted_for_planning"],
            solver_time=solver.get("solver_time"), execution_time=solver.get("execution_time"),
            planning_budget_minor=plan.get("planning_budget", money["budget_minor"]),
            **{key: value for key, value in economics[arm].items() if key != "purchase_rate_itt"},
        ))
    return rows


def _csv(path, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, columns)
        writer.writeheader()
        writer.writerows(rows)


def _plot(path, arms):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    figure = Figure(figsize=(10, 9), layout="constrained")
    FigureCanvasAgg(figure)
    panels = (
        ("purchase_rate_itt", "28-day purchase rate", "Percent", 100),
        ("churn_rate_itt", "28-day no-session rate", "Percent", 100),
        ("itt_paid_minor", "Amount paid after discounts", "Source minor units", 1),
        ("realized_spend_minor", "Realized marketing cost", "Source minor units", 1),
        ("budget_utilization_ratio", "Realized budget utilization", "Percent", 100),
    )
    for ax, (key, title, unit, scale) in zip(figure.subplots(3, 2).flat, panels, strict=False):
        for index, row in enumerate(arms):
            value = row[key]
            if value is None:
                ax.text(index, 0.06, "N/A", transform=ax.get_xaxis_transform(), ha="center", color="dimgray")
            else:
                shown = float(value) * scale
                ax.bar(index, shown, color="#27647b")
                if shown == 0:
                    ax.plot(index, 0, "o", color="#27647b", clip_on=False)
        ax.set_xticks(range(len(arms)), [row["arm_id"] for row in arms])
        ax.set_xlim(-0.6, len(arms) - 0.4)
        ax.set_title(title)
        ax.set_ylabel(unit)
        if key in ("purchase_rate_itt", "churn_rate_itt"):
            ax.set_ylim(0, 105)
        else:
            ax.set_ylim(bottom=0)
            if key == "budget_utilization_ratio":
                ax.axhline(100, color="dimgray", linestyle="--", linewidth=1)
            else:
                ax.set_ylim(top=max(1, ax.get_ylim()[1]))
                ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    figure.axes[-1].set_axis_off()
    figure.suptitle("Five-arm simulation verification")
    figure.savefig(path, dpi=160)


def export_experiment_report(bundle: str | Path, output: str | Path) -> Path:
    """Verify a Runner bundle and create a separate, write-once report directory."""
    bundle, output = Path(bundle).resolve(), Path(output).resolve()
    if output.is_relative_to(bundle):
        raise ValueError("report output must be outside the experiment bundle")
    receipt = verify_experiment_receipt(bundle)
    documents = []
    for name in ("spec.json", "manifest.json", "analysis.json"):
        published = (bundle / name).read_bytes()
        if sha256(published).hexdigest() != receipt["files"][name]:
            raise ValueError(f"verified experiment artifact changed: {name}")
        documents.append(json.loads(published))
    spec, manifest, analysis = documents
    arms = _arm_rows(spec, analysis, manifest)
    comparisons = [
        row for key in ("primary_comparisons", "secondary_comparisons", "exploratory_churn_comparisons")
        for row in analysis[key]
    ]
    comparison_rows = []
    for row in comparisons:
        interval = row["confidence_interval"]
        comparison_rows.append({key: value for key, value in row.items() if key != "confidence_interval"} | {
            "ci_lower": interval[0] if interval is not None else None,
            "ci_upper": interval[1] if interval is not None else None,
        })
    output.mkdir(parents=True, exist_ok=False)
    _csv(output / "arms.csv", arms)
    _csv(output / "comparisons.csv", comparison_rows)
    _plot(output / "metrics.png", arms)
    _publish(output / "summary.json", {
        "experiment_id": analysis["experiment_id"], "evaluation_dataset_id": analysis["evaluation_dataset_id"],
        "currency": analysis["currency"], "amount_unit": analysis["amount_unit"], "metrics": analysis["metrics"],
        "execution_id": receipt["execution_id"], "elapsed_seconds": receipt["elapsed_seconds"],
        "design_status": receipt["design_status"], "causal_interpretation": receipt["causal_interpretation"],
        "dispatch_authorized": receipt["dispatch_authorized"], "holm": analysis["holm"],
        "limitations": analysis["limitations"], "roi": None,
        "roi_reason": ("roi_definition_unresolved" if "roi_definition" in spec["unresolved_policy_items"]
                       else "verified_five_arm_roi_contract_unavailable"),
        "allocation_objective": manifest.get("allocation_objective"),
        "expected_net_value_definition": "4-week purchase uplift × conditional gross less expected coupon cost",
        "no_session_interpretation": manifest.get("no_session_interpretation") or (
            "producer_definition_confirmation_pending" if receipt.get("generation_inputs", {}).get("raw_schema_version") == 6 else None),
        "arms": arms, "comparisons": comparisons,
    })
    return output
