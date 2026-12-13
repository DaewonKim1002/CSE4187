"""통합 대시보드(dashboard/app.py)의 데이터 받기, 읽기, 집계. 화면 코드는 app.py에만 둔다.

데이터는 Final Strategy가 GitHub Release `final-strategy-datasets-v1`에 올린 공식 V2 실험 결과다.
FINAL-EVAL B01~B05의 합성 고객 50,000명(블록당 10,000명, 5개 군 × 2,000명)과 28일 관측 결과,
그리고 같은 고객의 Baseline(쿠폰 미발송) 52주 실제 매출이다.

    python src/dashboard_data.py                     # config/config.yaml의 dashboard 섹션대로 받는다
    python src/dashboard_data.py --data-dir <폴더>    # 다른 폴더에 받는다

받은 파일은 Release의 체크섬 목록(SHA256SUMS, dashboard_SHA256SUMS)과 대조하고, 맞지 않으면 쓰지 않는다.
이미 받은 파일은 체크섬이 맞으면 다시 받지 않는다. 금액은 원본 minor 단위(통화 SOURCE_UNSPECIFIED, 0.01)다.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "config" / "config.yaml"
# config/config.yaml의 dashboard 섹션과 같은 기본값
DEFAULTS = {
    "data_dir": "results/dashboard",
    "release_url": "https://github.com/DaewonKim1002/CSE4187/releases/download/final-strategy-datasets-v1",
    "churn_bin_width": 0.05,       # 이탈 확률 분포의 구간 폭
    "quadrant_grid_step": 0.01,    # p0 × p1 분포의 칸 크기
    "quadrant_grid_limit": 0.4,    # p0 × p1 분포의 축 끝. 넘는 값은 가장자리 칸에 넣는다
    "clv_top_fraction": 0.05,      # CLV 매출 집중도를 보는 상위 고객 비율
}
BLOCKS = ("B01", "B02", "B03", "B04", "B05")
# Release Asset 이름과 그 체크섬이 적힌 목록. 감사 CSV와 요약은 dashboard_SHA256SUMS, 원장 Feature는 SHA256SUMS에 있다.
FILES = {
    "decision_audit_v2.csv": "dashboard_SHA256SUMS",
    "arm_summary.csv": "dashboard_SHA256SUMS",
    "segment_summary.csv": "dashboard_SHA256SUMS",
    "policy_segment_summary.csv": "dashboard_SHA256SUMS",
    "budget_summary.json": "dashboard_SHA256SUMS",
    "what-if-v2.csv": "dashboard_SHA256SUMS",
    "v2-aggregate.json": "dashboard_SHA256SUMS",
    "dashboard_manifest.json": "dashboard_SHA256SUMS",
    **{f"final-eval--{block.lower()}--baseline--features--clv_labels.parquet": "SHA256SUMS" for block in BLOCKS},
}
CHECKSUM_LISTS = ("SHA256SUMS", "dashboard_SHA256SUMS")

ARMS = ("A", "B", "C", "D1", "D2")
ARM_LABELS = {"A": "미발송", "B": "무작위", "C": "Uplift 기반", "D1": "예상 순가치 · Greedy", "D2": "예상 순가치 · MILP"}
QUADRANTS = ("Persuadables", "Sure Things", "Lost Causes", "Sleeping Dogs")
QUADRANT_LABELS = {
    "Persuadables": "쿠폰을 주면 산다",
    "Sure Things": "쿠폰 없이도 산다",
    "Lost Causes": "쿠폰을 줘도 안 산다",
    "Sleeping Dogs": "쿠폰을 주면 오히려 안 산다",
}
BUSINESS_LABELS = {
    "newly_observed": "신규 관측", "high_value_persuadable": "고가치 · 설득 가능", "low_value_persuadable": "저가치 · 설득 가능",
    "high_value_sure_thing": "고가치 · 이미 구매", "high_value_no_action": "고가치 · 발송 보류", "low_value_no_action": "저가치 · 발송 보류",
}
_SEGMENT_WORDS = {"High risk": "고위험", "Low risk": "저위험", "Positive uplift": "Uplift 양수",
                  "Negative uplift": "Uplift 음수", "Neutral/low uplift": "Uplift 중립", "High Value": "고가치",
                  "Standard Value": "일반 가치"}


def segment_label(name: str) -> str:
    """정책 세그먼트 표시명(예: Low risk / Positive uplift / High Value)을 한글로 바꾼다. 모르는 단어는 그대로 둔다."""
    return " · ".join(_SEGMENT_WORDS.get(part.strip(), part.strip()) for part in str(name).split("/"))


SORT_KEYS = {"expected_net_value": "예상 순가치 (4주)", "priority_score": "Priority (Uplift × CLV)"}
# 감사 CSV에서 화면이 쓰는 열
AUDIT_COLUMNS = (
    "block_id", "arm_id", "customer_id", "churn_prob", "p0", "p1", "uplift_score", "predicted_clv_12m",
    "priority_score", "priority_rank", "segment_id", "segment_name", "churn_band", "uplift_band", "clv_band",
    "business_segment", "expected_cost", "strategy_expected_cost", "expected_net_value", "candidate", "selected",
    "actual_sent", "purchase_occurred", "session_occurred", "paid_minor", "actual_marketing_cost",
)


# --- 설정과 받기 ---

def read_settings(config: Path = DEFAULT_CONFIG) -> dict:
    """config/config.yaml의 dashboard 섹션. 섹션이나 키가 없으면 DEFAULTS를 쓴다."""
    section = {}
    if Path(config).is_file():
        import yaml
        document = yaml.safe_load(Path(config).read_text(encoding="utf-8")) or {}
        section = document.get("dashboard") or {}
    unknown = sorted(set(section) - set(DEFAULTS))
    if unknown:
        raise ValueError(f"알 수 없는 dashboard 설정: {unknown}")
    settings = {**DEFAULTS, **section}
    for key in ("churn_bin_width", "quadrant_grid_step", "quadrant_grid_limit", "clv_top_fraction"):
        value = settings[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= 1:
            raise ValueError(f"dashboard.{key}는 0보다 크고 1 이하인 숫자여야 한다: {value!r}")
        settings[key] = float(value)
    if settings["quadrant_grid_limit"] <= settings["quadrant_grid_step"]:
        raise ValueError("dashboard.quadrant_grid_limit는 quadrant_grid_step보다 커야 한다")
    data_dir = Path(settings["data_dir"])
    settings["data_dir"] = data_dir if data_dir.is_absolute() else ROOT / data_dir
    return settings


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_sums(text: str) -> dict:
    sums = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 2:
            sums[parts[1].lstrip("*")] = parts[0].lower()
    return sums


def _download(url: str, target: Path) -> None:
    partial = target.with_name(target.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "cse4187-dashboard"})
    with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as handle:
        while chunk := response.read(1 << 20):
            handle.write(chunk)
    partial.replace(target)


def fetch(data_dir: Path, release_url: str, log=print) -> list[Path]:
    """Release에서 FILES를 받아 체크섬을 확인한다. 이미 있고 체크섬이 맞는 파일은 건너뛴다."""
    data_dir.mkdir(parents=True, exist_ok=True)
    sums = {}
    for name in CHECKSUM_LISTS:
        _download(f"{release_url}/{name}", data_dir / name)
        sums[name] = _parse_sums((data_dir / name).read_text(encoding="utf-8"))
    written = []
    for name, listing in FILES.items():
        expected = sums[listing].get(name)
        if expected is None:
            raise ValueError(f"{listing}에 {name}의 체크섬이 없다")
        target = data_dir / name
        if target.is_file() and _sha256(target) == expected:
            log(f"있음  {name}")
            continue
        log(f"받기  {name}")
        _download(f"{release_url}/{name}", target)
        if _sha256(target) != expected:
            target.unlink()
            raise ValueError(f"{name}의 체크섬이 {listing}와 다르다")
        written.append(target)
    return written


def missing_files(data_dir: Path) -> list[str]:
    return [name for name in FILES if not (Path(data_dir) / name).is_file()]


# --- 읽기 ---

@dataclass(frozen=True)
class DashboardData:
    customers: pd.DataFrame        # 고객 1명당 1행(50,000). 감사 CSV + 실제 52주 매출(actual_clv_52w) + 4분면
    arms: pd.DataFrame             # 군별 관측 결과(arm_summary.csv) + 예산 사용
    business_segments: pd.DataFrame
    policy_segments: pd.DataFrame
    budget_cells: pd.DataFrame     # 블록 × 발송군 20칸의 공식 예산·계획·실현 비용
    what_if: pd.DataFrame          # 군 × 예산 50·100·200% 계획상 예상값
    aggregate: dict                # 공식 A/B 집계(v2-aggregate.json)
    quadrant_threshold: float      # 4분면 기준선: 미발송군(A)의 실제 28일 구매율
    reporting: dict                # 세그먼트를 나눈 기준(dashboard_manifest.json의 reporting): 이탈·CLV·Uplift 기준값
    reserve_ratio: float           # 공식 예산 중 계획에서 남겨 둔 예비비 비율(budget_summary.json)
    unit: str                      # 금액 단위(budget_summary.json)
    loaded_at: datetime
    data_dir: Path


def _flag(series: pd.Series) -> pd.Series:
    return series.astype(str).str.lower().eq("true")


def classify_quadrants(p0: pd.Series, p1: pd.Series, threshold: float) -> pd.Series:
    """쿠폰 없을 때(p0)와 쿠폰을 받을 때(p1)의 28일 구매 확률로 4분면을 나눈다.

    p1 < p0이면 쿠폰이 구매를 줄이므로 Sleeping Dogs다. 나머지(p1 ≥ p0)는 기준선 threshold로 나눈다.
    p0 ≥ threshold면 쿠폰 없이도 사는 Sure Things, p1 ≥ threshold > p0이면 쿠폰을 받으면 사는 Persuadables,
    p1 < threshold면 쿠폰을 받아도 사지 않는 Lost Causes다.
    """
    values = np.select([p1 < p0, p0 >= threshold, p1 >= threshold],
                       ["Sleeping Dogs", "Sure Things", "Persuadables"], default="Lost Causes")
    return pd.Series(pd.Categorical(values, categories=QUADRANTS), index=p0.index)


def load(data_dir: Path) -> DashboardData:
    data_dir = Path(data_dir)
    missing = missing_files(data_dir)
    if missing:
        raise FileNotFoundError(f"{data_dir}에 없는 파일: {', '.join(missing)}")
    customers = pd.read_csv(data_dir / "decision_audit_v2.csv", usecols=list(AUDIT_COLUMNS),
                            dtype={"customer_id": str, "block_id": str, "arm_id": str}, low_memory=False)
    for column in ("candidate", "selected", "actual_sent", "purchase_occurred", "session_occurred"):
        customers[column] = _flag(customers[column])
    labels = pd.concat([pd.read_parquet(data_dir / f"final-eval--{block.lower()}--baseline--features--clv_labels.parquet",
                                        columns=["customer_id", "future_revenue_12m"]) for block in BLOCKS])
    customers = customers.merge(labels.rename(columns={"future_revenue_12m": "actual_clv_52w"}),
                                on="customer_id", how="left", validate="one_to_one")

    customers["segment_label"] = customers.segment_name.map(segment_label)
    customers["business_label"] = customers.business_segment.map(BUSINESS_LABELS).fillna(customers.business_segment)
    arms = pd.read_csv(data_dir / "arm_summary.csv", dtype={"arm_id": str})
    threshold = float(arms.set_index("arm_id").loc["A", "purchase_rate"])
    customers["quadrant"] = classify_quadrants(customers.p0, customers.p1, threshold)

    budget = json.loads((data_dir / "budget_summary.json").read_text(encoding="utf-8"))
    cells = pd.DataFrame(budget["cells"])
    for column in ("official_budget", "expected_spend", "realized_spend", "planning_limit"):
        cells[column] = cells[column].astype(float)
    spend = cells.groupby("arm").agg(official_budget=("official_budget", "sum"), planning_limit=("planning_limit", "sum"),
                                     expected_spend=("expected_spend", "sum"), realized_spend=("realized_spend", "sum"),
                                     blocks_within=("verified_within", "sum"), blocks=("block", "count"))
    arms = arms.merge(spend, left_on="arm_id", right_index=True, how="left")
    arms["budget_utilization"] = arms.realized_spend / arms.official_budget
    arms["label"] = arms.arm_id.map(ARM_LABELS)

    what_if = pd.read_csv(data_dir / "what-if-v2.csv")
    for column in what_if.columns.drop(["arm", "scenario", "all_blocks_approved"]):
        what_if[column] = pd.to_numeric(what_if[column], errors="coerce")
    what_if["budget_ratio"] = what_if.scenario.str.extract(r"(\d+)$")[0].astype(int)

    stamp = max((data_dir / name).stat().st_mtime for name in FILES)
    return DashboardData(
        customers=customers, arms=arms,
        business_segments=pd.read_csv(data_dir / "segment_summary.csv").assign(
            label=lambda f: f.business_segment.map(BUSINESS_LABELS).fillna(f.business_segment)),
        policy_segments=pd.read_csv(data_dir / "policy_segment_summary.csv"),
        budget_cells=cells, what_if=what_if,
        aggregate=json.loads((data_dir / "v2-aggregate.json").read_text(encoding="utf-8")),
        quadrant_threshold=threshold,
        reporting=json.loads((data_dir / "dashboard_manifest.json").read_text(encoding="utf-8"))["reporting"],
        reserve_ratio=float(budget["reserve_ratio"]), unit=str(budget["unit"]),
        loaded_at=datetime.fromtimestamp(stamp, tz=timezone.utc),
        data_dir=data_dir,
    )


# --- 집계 ---

def histogram(values: pd.Series, edges: np.ndarray) -> pd.DataFrame:
    """구간별 고객 수와 비율. 마지막 구간은 오른쪽 끝을 포함한다."""
    counts, _ = np.histogram(values.dropna().clip(edges[0], edges[-1]), bins=edges)
    frame = pd.DataFrame({"start": edges[:-1], "end": edges[1:], "customers": counts})
    frame["share"] = frame.customers / max(int(counts.sum()), 1)
    return frame


def churn_calibration(customers: pd.DataFrame, bins: int = 10) -> pd.DataFrame:
    """미발송군(A)의 예측 이탈 확률 10분위별 평균 예측값과 실제 28일 무세션 비율.

    쿠폰을 받은 군은 쿠폰이 방문을 바꾸므로 비교에서 뺀다. 무세션은 관측 28일의 결과이고 영구 이탈이 아니다.
    """
    control = customers[customers.arm_id.eq("A")]
    decile = pd.qcut(control.churn_prob.rank(method="first"), bins, labels=False) + 1
    return (control.assign(decile=decile, no_session=~control.session_occurred).groupby("decile")
            .agg(predicted=("churn_prob", "mean"), actual=("no_session", "mean"), customers=("customer_id", "size"))
            .reset_index())


def power_reference(aggregate: dict) -> pd.DataFrame:
    rows = (aggregate.get("power_reference") or {}).get("results") or []
    frame = pd.DataFrame(rows)
    if len(frame):
        frame["pair"] = frame.comparison.map(lambda pair: f"{pair[1]} − {pair[0]}")
    return frame


def density(customers: pd.DataFrame, step: float = 0.01, limit: float = 0.4) -> pd.DataFrame:
    """p0 × p1 격자 칸별 고객 수. limit을 넘는 값은 가장자리 칸에 넣는다."""
    edges = np.round(np.arange(0, limit + step / 2, step), 6)
    x = np.clip(customers.p0.to_numpy(), 0, limit - step / 2)
    y = np.clip(customers.p1.to_numpy(), 0, limit - step / 2)
    counts, _, _ = np.histogram2d(x, y, bins=[edges, edges])
    ix, iy = np.nonzero(counts)
    return pd.DataFrame({"p0_start": edges[ix], "p0_end": edges[ix + 1], "p1_start": edges[iy],
                         "p1_end": edges[iy + 1], "customers": counts[ix, iy].astype(int)})


def quadrant_summary(customers: pd.DataFrame) -> pd.DataFrame:
    frame = customers.groupby("quadrant", observed=False).agg(
        customers=("customer_id", "size"), mean_p0=("p0", "mean"), mean_p1=("p1", "mean"),
        mean_uplift=("uplift_score", "mean"), mean_actual_clv=("actual_clv_52w", "mean"),
        selected=("selected", "sum")).reset_index()
    frame["share"] = frame.customers / len(customers)
    frame["meaning"] = frame.quadrant.map(QUADRANT_LABELS)
    return frame


def clv_summary(customers: pd.DataFrame, top_fraction: float = 0.05) -> dict:
    """실제 52주 매출의 요약. 52주에 산 고객이 20% 안팎이라 매출 집중도는 상위 5% 기준으로 본다."""
    actual = customers.actual_clv_52w.fillna(0)
    ordered = actual.sort_values(ascending=False)
    top_n = int(round(len(actual) * top_fraction))
    total = float(actual.sum())
    return {
        "customers": len(actual), "buyers": int(actual.gt(0).sum()), "buyer_share": float(actual.gt(0).mean()),
        "mean": float(actual.mean()), "mean_buyers": float(actual[actual.gt(0)].mean()),
        "top_fraction": top_fraction, "top_threshold": float(ordered.iloc[top_n - 1]) if top_n else float("nan"),
        "top_revenue_share": float(ordered.iloc[:top_n].sum() / total) if total else float("nan"),
        "max": float(actual.max()),
    }


def clv_buyer_histogram(customers: pd.DataFrame) -> pd.DataFrame:
    """52주에 한 번이라도 산 고객의 실제 매출을 로그 간격 구간으로 센다."""
    actual = customers.actual_clv_52w
    buyers = actual[actual.gt(0)]
    low, high = np.floor(np.log10(buyers.min())), np.ceil(np.log10(buyers.max()))
    edges = 10 ** np.arange(low, high + 0.125, 0.25)
    frame = histogram(buyers, edges)
    frame["share"] = frame.customers / len(customers)
    return frame


def clv_by_predicted_decile(customers: pd.DataFrame) -> pd.DataFrame:
    """예측 CLV 10분위(1이 가장 높음)별 평균 예측값과 평균 실제값."""
    rank = customers.predicted_clv_12m.rank(method="first", ascending=False)
    decile = np.ceil(rank / len(customers) * 10).astype(int)
    return (customers.assign(decile=decile).groupby("decile")
            .agg(predicted=("predicted_clv_12m", "mean"), actual=("actual_clv_52w", "mean")).reset_index())


def segment_allocation(customers: pd.DataFrame, arm: str) -> pd.DataFrame:
    """한 발송군에서 정책 세그먼트별 발송 수와 계획 비용."""
    group = customers[customers.arm_id.eq(arm)]
    chosen = group[group.selected]
    frame = group.groupby("segment_label").agg(customers=("customer_id", "size")).join(
        chosen.groupby("segment_label").agg(selected=("customer_id", "size"),
                                           planned_cost=("strategy_expected_cost", "sum"),
                                           expected_net_value=("expected_net_value", "sum")), how="left")
    frame = frame.fillna({"selected": 0, "planned_cost": 0.0, "expected_net_value": 0.0}).reset_index()
    frame["selected"] = frame.selected.astype(int)
    frame["cost_share"] = frame.planned_cost / max(frame.planned_cost.sum(), 1e-12)
    return frame.sort_values("planned_cost", ascending=False)


def priority_by_segment(customers: pd.DataFrame) -> pd.DataFrame:
    """정책 세그먼트별 priority_score 합계와 평균."""
    frame = customers.groupby("segment_label").agg(
        customers=("customer_id", "size"), priority_sum=("priority_score", "sum"),
        priority_mean=("priority_score", "mean"), churn_mean=("churn_prob", "mean"),
        uplift_mean=("uplift_score", "mean"), clv_mean=("predicted_clv_12m", "mean"),
        selected=("selected", "sum")).reset_index()
    frame["share"] = frame.customers / len(customers)
    frame["priority_share"] = frame.priority_sum / frame.priority_sum.clip(lower=0).sum()
    return frame.sort_values("priority_sum", ascending=False)


def targets(customers: pd.DataFrame, sort_by: str, arms=(), quadrants=(), segments=(),
            selected_only: bool = False, query: str = "") -> pd.DataFrame:
    """대상 고객 목록. sort_by(SORT_KEYS) 내림차순이고 순위는 필터 뒤에 매긴다."""
    if sort_by not in SORT_KEYS:
        raise ValueError(f"정렬 기준은 {list(SORT_KEYS)} 중 하나다")
    frame = customers
    if arms:
        frame = frame[frame.arm_id.isin(arms)]
    if quadrants:
        frame = frame[frame.quadrant.isin(quadrants)]
    if segments:
        frame = frame[frame.segment_label.isin(segments)]
    if selected_only:
        frame = frame[frame.selected]
    if query.strip():
        frame = frame[frame.customer_id.str.contains(query.strip(), case=False, regex=False)]
    frame = frame.sort_values([sort_by, "customer_id"], ascending=[False, True]).reset_index(drop=True)
    frame.insert(0, "rank", np.arange(1, len(frame) + 1))
    return frame


def comparisons(aggregate: dict) -> pd.DataFrame:
    """공식 A/B 집계의 군 간 28일 구매율 차이(주 비교 + 탐색 비교)."""
    rows = []
    for kind, items in (("주 비교", aggregate.get("primary_comparisons") or []),
                        ("탐색", aggregate.get("exploratory_purchase") or [])):
        for item in items:
            low, high = item.get("confidence_interval") or (None, None)
            rows.append({"kind": kind, "pair": f"{item['comparison_arm']} − {item['baseline_arm']}",
                         "difference": item.get("absolute_difference"), "ci_low": low, "ci_high": high,
                         "raw_p": item.get("raw_p_value"), "adjusted_p": item.get("adjusted_p_value"),
                         "decision": item.get("confirmatory_decision")})
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="대시보드 데이터를 Release에서 받아 체크섬을 확인한다.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--release-url")
    args = parser.parse_args(argv)
    settings = read_settings(args.config)
    data_dir = args.data_dir or settings["data_dir"]
    fetch(Path(data_dir), args.release_url or settings["release_url"])
    print(f"완료: {data_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
