"""Read shared point-in-time predictors from the simulator's features.sqlite."""

import hashlib
import json
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path

import pandas as pd


SNAPSHOT_KEYS = ["dataset_id", "customer_id", "as_of_at", "snapshot_id"]


@contextmanager
def open_feature_store(path):
    """Open a materialized directory or SQLite file, checking its manifest when present."""
    path = Path(path)
    database = path / "features.sqlite" if path.is_dir() else path
    manifest = database.parent / "manifest.json"
    if manifest.is_file():
        expected = json.loads(manifest.read_text(encoding="utf-8"))["file_sha256"][database.name]
        digest = hashlib.sha256()
        with database.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"SQLite checksum differs from {manifest}")
    with closing(sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True)) as connection:
        yield connection


def read_kit_features(connection, names):
    """Return snapshot keys and requested KIT39 v3 predictors in registry order."""
    registry = connection.execute(
        "SELECT feature_name, feature_set_version FROM feature_registry ORDER BY ordinal"
    ).fetchall()
    versions = {version for _, version in registry}
    from simulate.v4.weekly_features import feature_names_for_version
    from simulate.v4.time_spec import WEEKLY_FEATURE_VERSION, LEGACY_WEEKLY_FEATURE_VERSION
    if len(versions) != 1:
        raise ValueError("Expected one registered KIT39 feature version")
    version = next(iter(versions))
    if version not in ("kit39-review-cart-v3", WEEKLY_FEATURE_VERSION, LEGACY_WEEKLY_FEATURE_VERSION):
        raise ValueError("Expected a supported public KIT39 feature registry")
    expected = feature_names_for_version(version)
    if version in (WEEKLY_FEATURE_VERSION, LEGACY_WEEKLY_FEATURE_VERSION):
        from simulate.v4.time_spec import WEEKLY_TIME_SPEC, is_weekly
        metadata = dict(connection.execute("SELECT key, value_json FROM metadata").fetchall())
        metadata = {key: json.loads(value) for key, value in metadata.items()}
        if not is_weekly(metadata) or metadata.get("time_windows_days") != WEEKLY_TIME_SPEC:
            raise ValueError("Weekly KIT39 requires the explicit 4/8/13-week contract")
        if version == WEEKLY_FEATURE_VERSION:
            from simulate.v4.time_spec import weekly_metadata
            if any(metadata.get(key) != value for key, value in weekly_metadata().items()):
                raise ValueError("Weekly KIT39 v2 requires week names and magnitudes")
    if tuple(name for name, _ in registry) != expected:
        raise ValueError("Expected the registered KIT39 names and order for its version")
    requested = set(names)
    selected = [name for name, _ in registry if name in requested]
    if set(selected) != requested or not all(name.isidentifier() for name in selected):
        raise ValueError("Requested predictors must be registered KIT39 columns")
    columns = ", ".join(f'f."{name}"' for name in [*SNAPSHOT_KEYS, *selected])
    return pd.read_sql_query(f"SELECT {columns} FROM features AS f", connection)
