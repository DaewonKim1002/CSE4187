"""src/dashboard_data.py: 설정 읽기, Release 파일 받기와 체크섬 확인, 4분면 규칙, 받은 데이터의 불변식."""
import hashlib
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("dashboard_data", ROOT / "src" / "dashboard_data.py")
D = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = D   # dataclass가 자기 모듈을 sys.modules에서 찾는다
_spec.loader.exec_module(D)


def test_quadrants_follow_coupon_and_purchase_axes():
    p0 = pd.Series([0.30, 0.02, 0.02, 0.10, 0.09, 0.05])
    p1 = pd.Series([0.20, 0.15, 0.05, 0.12, 0.09, 0.09])
    got = D.classify_quadrants(p0, p1, threshold=0.09)
    # p1 < p0 → Sleeping Dogs, p0 ≥ 기준 → Sure Things, p1 ≥ 기준 > p0 → Persuadables, 나머지 → Lost Causes
    assert list(got) == ["Sleeping Dogs", "Persuadables", "Lost Causes", "Sure Things", "Sure Things", "Persuadables"]
    assert list(got.cat.categories) == list(D.QUADRANTS)


def test_shared_config_section_is_read_and_unknown_keys_stop(tmp_path):
    shared = yaml.safe_load((ROOT / "config" / "config.yaml").read_text(encoding="utf-8"))["dashboard"]
    assert set(shared) == set(D.DEFAULTS)            # 공용 설정의 키를 모두 코드가 읽는다
    settings = D.read_settings(ROOT / "config" / "config.yaml")
    assert settings["data_dir"] == ROOT / shared["data_dir"]
    assert settings["release_url"] == shared["release_url"]

    config = tmp_path / "config.yaml"
    config.write_text("dashboard:\n  data_dir: elsewhere\n  extra: 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="extra"):
        D.read_settings(config)
    config.write_text("outputs:\n  results_dir: results\n", encoding="utf-8")
    assert D.read_settings(config)["data_dir"] == ROOT / D.DEFAULTS["data_dir"]


@pytest.mark.parametrize("body", ["clv_top_fraction: 0", "churn_bin_width: 1.5", "quadrant_grid_step: x",
                                  "quadrant_grid_step: 0.2\n  quadrant_grid_limit: 0.1"])
def test_screen_settings_outside_their_range_stop(tmp_path, body):
    config = tmp_path / "config.yaml"
    config.write_text(f"dashboard:\n  {body}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="dashboard"):
        D.read_settings(config)


def _release(folder: Path, corrupt: str | None = None) -> str:
    """FILES의 모든 파일과 두 체크섬 목록을 가진 가짜 Release 폴더를 만들고 file:// 주소를 돌려준다."""
    folder.mkdir()
    lists = {name: [] for name in D.CHECKSUM_LISTS}
    for name, listing in D.FILES.items():
        body = f"content of {name}".encode()
        (folder / name).write_bytes(body)
        digest = hashlib.sha256(b"something else" if name == corrupt else body).hexdigest()
        lists[listing].append(f"{digest}  {name}")
    for listing, lines in lists.items():
        (folder / listing).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return folder.as_uri()


def test_fetch_verifies_checksums_and_skips_verified_files(tmp_path):
    url = _release(tmp_path / "release")
    data_dir = tmp_path / "data"
    written = D.fetch(data_dir, url, log=lambda _: None)
    assert sorted(p.name for p in written) == sorted(D.FILES)
    assert D.missing_files(data_dir) == []
    assert not list(data_dir.glob("*.part"))
    assert D.fetch(data_dir, url, log=lambda _: None) == []   # 이미 확인된 파일은 다시 받지 않는다


def test_fetch_rejects_and_removes_a_file_with_the_wrong_checksum(tmp_path):
    bad = next(iter(D.FILES))
    url = _release(tmp_path / "release", corrupt=bad)
    data_dir = tmp_path / "data"
    with pytest.raises(ValueError, match="체크섬"):
        D.fetch(data_dir, url, log=lambda _: None)
    assert not (data_dir / bad).exists()


def test_segment_labels_are_korean_and_keep_unknown_words():
    assert D.segment_label("Low risk / Positive uplift / High Value") == "저위험 · Uplift 양수 · 고가치"
    assert D.segment_label("High risk / Something new") == "고위험 · Something new"


_DATA_DIR = D.read_settings()["data_dir"]


@pytest.mark.skipif(bool(D.missing_files(_DATA_DIR)), reason="python src/dashboard_data.py로 Release 파일을 받은 뒤 확인한다")
def test_downloaded_release_matches_the_dashboard_contract():
    data = D.load(_DATA_DIR)
    c = data.customers
    assert len(c) == 50_000 and c.customer_id.is_unique
    assert c.groupby(["block_id", "arm_id"]).size().eq(2_000).all()   # 5개 블록 × 5개 군, 칸마다 2,000명
    assert c.actual_clv_52w.notna().all()                               # Baseline 실제 매출이 모두 붙었다
    arm_a = data.arms.set_index("arm_id").loc["A"]
    assert data.quadrant_threshold == pytest.approx(arm_a.purchase_rate)
    assert set(c.quadrant.unique()) <= set(D.QUADRANTS)
    assert (c.quadrant.eq("Sleeping Dogs") == c.p1.lt(c.p0)).all()
    assert {"churn_threshold", "high_value_threshold", "uplift_tolerance"} <= set(data.reporting)
    assert 0 < data.reserve_ratio < 1 and data.unit
    assert np.allclose(c.priority_score, c.uplift_score * c.predicted_clv_12m, rtol=1e-6, atol=1e-6)
    assert c.loc[c.arm_id.eq("A"), "selected"].sum() == 0
    ranked = D.targets(c, "expected_net_value", arms=["D2"], selected_only=True)
    assert ranked.expected_net_value.is_monotonic_decreasing and ranked.arm_id.eq("D2").all()
