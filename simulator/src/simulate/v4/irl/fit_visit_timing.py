"""Joint native session-count/start-time banks on strictly mature source windows."""
from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from itertools import accumulate, compress
import hashlib
import json
import math
import numbers
from pathlib import Path

import numpy as np
import pandas as pd

TYPE = "source_native_joint_visit_timing"
HORIZON_SECONDS = 30 * 86400
CUTOFF = "2020-01-29T00:00:00+00:00"
COUNT_BIN_LOWER_BOUNDS = (0, 1, 2, 3, 5, 9, 17)
COUNT_BIN_LABELS = ("0", "1", "2", "3-4", "5-8", "9-16", "17+")
COUNT_MIN_USERS = 30


def _utc(value):
    at = pd.Timestamp(value)
    if pd.isna(at) or at.tzinfo is None:
        raise ValueError("visit timing clocks must be timezone-aware")
    return at.tz_convert("UTC")


def _pack(counter):
    templates = sorted(counter)
    frequencies = [int(counter[value]) for value in templates]
    return {"offsets_seconds": [list(value) for value in templates], "frequencies": frequencies,
            "cumulative_frequencies": list(accumulate(frequencies)), "observed_windows": sum(frequencies)}


def count_bin_index(model, prior_session_count):
    """Use the frozen strict-past START-count bins, including an open upper tail."""
    if (model.get("schema_version") not in (3, 4) or isinstance(prior_session_count, bool)
            or not isinstance(prior_session_count, numbers.Integral) or prior_session_count < 0):
        raise ValueError("schema 3/4 regular timing requires a nonnegative integer prior_session_count")
    return bisect_right(model['count_conditioning']['bin_lower_bounds'], int(prior_session_count)) - 1


def _count_conditioning(banks, users, prior_counts, pool):
    support, smoothed = {}, {}
    total = sum(pool.values())
    for index in range(len(COUNT_BIN_LOWER_BOUNDS)):
        key = str(index)
        observed, people = sum(banks[key].values()), len(users[key])
        supported = people >= COUNT_MIN_USERS
        support[key] = {"active_windows": observed, "distinct_users": people, "supported": supported,
                        "prior_count_min": min(prior_counts[key]) if observed else None,
                        "prior_count_max": max(prior_counts[key]) if observed else None}
        if supported:
            # Dirichlet posterior predictive: one pooled empirical window, never hidden epsilon.
            weighted = Counter({template: count * total for template, count in banks[key].items()})
            weighted.update(pool)
            smoothed[key] = _pack(weighted)
    metadata = {"schema_version": 1, "feature": "prior_session_count", "history_window_weeks": 4,
                "history_interval": "[as_of-4w,as_of)", "bin_lower_bounds": list(COUNT_BIN_LOWER_BOUNDS),
                "bin_labels": list(COUNT_BIN_LABELS), "min_distinct_users": COUNT_MIN_USERS,
                "alpha_windows": 1, "fallback": "regular_pool", "pool_active_windows": total,
                "frequency_rule": "n_bin(template)*N_pool+n_pool(template); total=(N_bin+1)*N_pool",
                "observed_windows_semantics": "proportional integer frequency total, not original data support",
                "support": support}
    return metadata, smoothed


def fit_visit_timing(rows, observation_start, observation_end, seed=42, cutoff=CUTOFF, *,
                     domain="cosmetics", horizon_weeks=None, condition_on_count=False,
                     count_memory=False, training_fold_seed=None):
    """Fit conditional schedules on native four-week or historical 30-day windows."""
    if horizon_weeks is not None and (type(horizon_weeks) is not int or horizon_weeks != 4):
        raise ValueError("visit timing horizon_weeks must be 4")
    if type(condition_on_count) is not bool or condition_on_count and horizon_weeks != 4:
        raise ValueError("count-conditioned timing requires a native four-week horizon")
    if type(count_memory) is not bool or count_memory and (not condition_on_count or horizon_weeks != 4 or seed != 42):
        raise ValueError("count memory requires count-conditioned four-week timing and seed42")
    if training_fold_seed is not None and (type(training_fold_seed) is not int or training_fold_seed != 73):
        raise ValueError("the frozen additional timing training fold seed must be73")
    fold_seed = 73 if count_memory else training_fold_seed
    days = 28 if horizon_weeks == 4 else 30
    horizon = pd.Timedelta(days=days)
    start, end, cutoff = map(_utc, (observation_start, observation_end, cutoff))
    if domain not in {"cosmetics", "electronics"}:
        raise ValueError("retail visit timing requires an identified source domain")
    if not start < cutoff <= end or not {"user_id", "session", "at"} <= set(rows) or rows.empty:
        raise ValueError("visit timing needs prepared source and ordered observation bounds")
    if (rows[["user_id", "session", "at"]].isna().any().any()
            or not isinstance(rows['at'].dtype, pd.DatetimeTZDtype)
            or rows['at'].lt(start).any() or rows['at'].ge(end).any()):
        raise ValueError("visit timing source IDs/clocks must be known inside observation")
    sessions = (rows.groupby(["user_id", "session"], sort=False)['at'].min().reset_index()
                .sort_values(["user_id", "at", "session"], kind="stable"))
    anchors = [at for at in pd.date_range(start.floor('D') + horizon + pd.Timedelta(hours=15),
                end - horizon, freq=f"{days}D") if at + horizon < cutoff]
    entry_profiles, regular_profiles = defaultdict(Counter), defaultdict(lambda: defaultdict(Counter))
    entry_pool, regular_pool, strata = Counter(), Counter(), defaultdict(Counter)
    count_banks, count_users, prior_counts = defaultdict(Counter), defaultdict(set), defaultdict(list)
    counts = Counter(); active_counts = {"entry": [], "regular": []}; firsts = {"entry": [], "regular": []}
    availability, source_ids = [], set()
    memory_rows, class_banks, class_users = [], defaultdict(Counter), defaultdict(set)
    for uid, user in sessions.groupby("user_id", sort=True):
        uid = str(uid)
        if hashlib.sha256(f"{seed}:{uid}".encode()).digest()[0] >= 205:
            continue
        if fold_seed is not None and hashlib.sha256(f"{fold_seed}:{uid}".encode()).digest()[0] >= 205:
            continue
        source_ids.add(uid)
        times = user['at'].tolist(); first = times[0]
        profile_id = hashlib.sha256(f"{domain}:{uid}".encode()).hexdigest()[:16]
        windows = [(first.floor('D'), True), *((at, False) for at in anchors if first < at)]
        for at, entry in windows:
            until = at + horizon
            if at < start or until > end or not until < cutoff:
                continue
            kind = "entry" if entry else "regular"
            counts[f"{kind}_complete_windows"] += 1
            offsets = tuple((time - at).total_seconds() for time in times if at <= time < until)
            if not offsets:
                continue
            previous_count = sum(at - horizon <= time < at for time in times)
            previous = previous_count > 0
            counts[f"{kind}_active_windows"] += 1
            counts[f"{kind}_session_starts"] += len(offsets)
            counts[f"{kind}_duplicate_start_clocks"] += len(offsets) - len(set(offsets))
            counts[f"{kind}_templates_with_ties"] += int(len(offsets) != len(set(offsets)))
            active_counts[kind].append(len(offsets)); firsts[kind].append(offsets[0]); availability.append(until)
            if entry:
                entry_profiles[profile_id][offsets] += 1; entry_pool[offsets] += 1
            else:
                flag = str(int(previous))
                regular_profiles[profile_id][flag][offsets] += 1
                regular_pool[offsets] += 1; strata[flag][offsets] += 1
                counts[f"regular_active_previous{days}_{flag}_windows"] += 1
                if condition_on_count:
                    key = str(bisect_right(COUNT_BIN_LOWER_BOUNDS, previous_count) - 1)
                    count_banks[key][offsets] += 1
                    count_users[key].add(uid)
                    prior_counts[key].append(previous_count)
                if count_memory and at - 2 * horizon >= start:
                    from simulate.v4.irl.visit_count_memory import count_class
                    older = sum(at - 2 * horizon <= time < at - horizon for time in times)
                    memory_rows.append((previous_count, older, len(offsets), uid))
                    key = str(count_class(len(offsets)))
                    class_banks[key][offsets] += 1
                    class_users[key].add(uid)
    if not entry_pool or not regular_pool:
        raise ValueError("visit timing requires observed complete entry and regular active windows")
    model = {"schema_version": 4 if count_memory else 3 if condition_on_count else 2 if horizon_weeks else 1,
        "type": TYPE, "horizon_days": days, "cutoff_at": cutoff.isoformat(),
        **({"horizon_weeks": 4} if horizon_weeks else {}),
        "fit_available_rule": "window_end < cutoff", "seed": int(seed),
        "observation_start_at": start.isoformat(), "observation_end_at": end.isoformat(),
        "entry_anchor": "first-observed UTC day; source time-of-day retained; not actual signup",
        "regular_anchor_hour_utc": 15, "regular_anchors": [at.isoformat() for at in anchors],
        "entry_profile_banks": {pid: _pack(bank) for pid, bank in entry_profiles.items()},
        "entry_pool": _pack(entry_pool),
        "regular_profile_banks": {pid: {flag: _pack(bank) for flag, bank in groups.items()} for pid, groups in regular_profiles.items()},
        "regular_stratum_banks": {flag: _pack(bank) for flag, bank in strata.items()},
        "regular_pool": _pack(regular_pool),
        "training": {"user_rule": "sha256(seed:user_id).digest()[0] < 205", "source_train_partition_users": len(source_ids),
            "source_training_users": len(set(entry_profiles) | set(regular_profiles)),
            **dict(counts), "max_window_end_at": max(availability).isoformat(),
            "entry_profile_coverage": len(entry_profiles), "regular_profile_coverage": len(regular_profiles),
            "active_window_count_summary": {kind: {"mean": float(np.mean(values)), "max": max(values),
                "p99": float(np.quantile(values, .99))} for kind, values in active_counts.items()},
            "pooled_first_offset_lt_28d_share": {kind: float(np.mean(np.asarray(values) < 28 * 86400)) for kind, values in firsts.items()}},
        "contract": f"Draw a complete active{days} template once; retain offsets inside actual exposure without time compression, jitter, retry or count forcing.",
        "limitations": ["Conditional empirical timing, not newly identified activity hazard or IRL reward.",
            "First-observed day is left-truncated observation entry, not verified registration.",
            "Only source training users and strict mature windows; missing profile support falls back to observed train pools.",
            "Equal-clock starts are retained; engine must separately enforce nonoverlapping sessions and report actor right censoring.",
            "Does not correct signup/enrollment donor-composition bias or prove long-term extrapolation."]}
    if condition_on_count:
        model['count_conditioning'], model['regular_count_banks'] = _count_conditioning(
            count_banks, count_users, prior_counts, regular_pool)
        model['limitations'].append("Regular timing conditions only on strict-past START counts; sparse count support uses the global active-window pool, without home-group or donor reweighting.")
    if fold_seed is not None:
        model['training']['user_rule'] += f" AND sha256({fold_seed}:user_id).digest()[0] < 205"
        model['training']['additional_training_fold_seed'] = fold_seed
    if count_memory:
        from simulate.v4.irl.visit_count_memory import fit_count_memory
        prior, older, future, users = zip(*memory_rows) if memory_rows else ([], [], [], [])
        model['count_memory'] = fit_count_memory(prior, older, future, users)
        model['regular_class_banks'] = {key: _pack(bank) for key, bank in class_banks.items()}
        model['count_memory']['training_support']['history_available_rule'] = 'as_of-8w >= observation_start; outcome_end < cutoff'
        model['count_memory']['training_support']['user_rule'] = model['training']['user_rule']
        model['limitations'].append('Two-window softmax mixes observed within-class schedules only when both past4w windows are fully observed; incomplete8w history explicitly uses the four-week count-bank fallback.')
    validate_model(model)
    if domain != "cosmetics":
        model["source_domain"] = domain
    return model


def validate_model(model):
    version, days = model.get("schema_version"), model.get("horizon_days")
    if (type(version) is not int or version not in (1, 2, 3, 4)
            or model.get("type") != TYPE or type(days) is not int
            or (version == 1 and days != 30)
            or (version in (2, 3, 4) and (days != 28 or type(model.get("horizon_weeks")) is not int or model['horizon_weeks'] != 4))
            or model.get("fit_available_rule") != "window_end < cutoff" or model.get("regular_anchor_hour_utc") != 15):
        raise ValueError("incompatible native visit-timing model")
    cutoff = _utc(model.get("cutoff_at"))
    if not _utc(model["observation_start_at"]) < cutoff <= _utc(model["observation_end_at"]):
        raise ValueError("invalid visit-timing source observation bounds")
    if not _utc(model['training']['max_window_end_at']) < cutoff:
        raise ValueError("visit-timing windows must be strictly mature before cutoff")
    blocks = [model['entry_pool'], model['regular_pool'], *model['entry_profile_banks'].values(),
              *model['regular_stratum_banks'].values(),
              *(block for groups in model['regular_profile_banks'].values() for block in groups.values())]
    if set(model['regular_stratum_banks']) - {'0', '1'} or any(set(groups) - {'0', '1'} for groups in model['regular_profile_banks'].values()):
        raise ValueError("invalid prior-activity visit-timing stratum")
    if version in (3, 4):
        conditioning, banks = model.get('count_conditioning'), model.get('regular_count_banks')
        if (not isinstance(conditioning, dict) or type(conditioning.get('schema_version')) is not int or conditioning['schema_version'] != 1
                or conditioning.get('feature') != 'prior_session_count' or conditioning.get('history_window_weeks') != 4
                or conditioning.get('history_interval') != '[as_of-4w,as_of)'
                or conditioning.get('bin_lower_bounds') != list(COUNT_BIN_LOWER_BOUNDS)
                or conditioning.get('bin_labels') != list(COUNT_BIN_LABELS)
                or type(conditioning.get('min_distinct_users')) is not int or conditioning['min_distinct_users'] != COUNT_MIN_USERS
                or type(conditioning.get('alpha_windows')) is not int or conditioning['alpha_windows'] != 1
                or conditioning.get('fallback') != 'regular_pool'
                or not isinstance(conditioning.get('support'), dict) or not isinstance(banks, dict)
                or set(conditioning['support']) != {str(i) for i in range(len(COUNT_BIN_LOWER_BOUNDS))}):
            raise ValueError("invalid count-conditioned visit-timing contract")
        supported, total = set(), 0
        for key, support in conditioning['support'].items():
            if (not isinstance(support, dict) or any(type(support.get(name)) is not int or support[name] < 0
                    for name in ('active_windows', 'distinct_users'))
                    or support['distinct_users'] > support['active_windows']
                    or type(support.get('supported')) is not bool
                    or support['supported'] != (support['distinct_users'] >= COUNT_MIN_USERS)):
                raise ValueError("invalid count-conditioned source support")
            total += support['active_windows']
            if support['supported']:
                supported.add(key)
            bounds = support.get('prior_count_min'), support.get('prior_count_max')
            index = int(key)
            if support['active_windows']:
                if (any(type(value) is not int for value in bounds) or not COUNT_BIN_LOWER_BOUNDS[index] <= bounds[0] <= bounds[1]
                        or index + 1 < len(COUNT_BIN_LOWER_BOUNDS) and bounds[1] >= COUNT_BIN_LOWER_BOUNDS[index + 1]):
                    raise ValueError("count-conditioned support differs from its frozen prior-count bin")
            elif bounds != (None, None):
                raise ValueError("empty count support cannot declare observed counts")
        if (type(conditioning.get('pool_active_windows')) is not int or total != conditioning['pool_active_windows']
                or total <= 0 or set(banks) != supported):
            raise ValueError("count-conditioned banks must retain their original source support")
        blocks.extend(banks.values())
    if version == 4:
        from simulate.v4.irl.visit_count_memory import validate_count_memory, count_class
        head = validate_count_memory(model.get('count_memory'))
        banks = model.get('regular_class_banks')
        if not isinstance(banks, dict) or set(banks) != {str(i) for i in range(6)}:
            raise ValueError('count memory needs six empirical class banks')
        for key, bank in banks.items():
            if any(count_class(len(template)) != int(key) for template in bank['offsets_seconds']):
                raise ValueError('count-memory template is outside its positive-count class')
            support = head['training_support']['classes'][int(key)]['windows']
            if not isinstance(bank.get('observed_windows'), int) or bank['observed_windows'] < support or bank['observed_windows'] % support:
                raise ValueError('count-memory bank frequency total must preserve source support up to integer scaling')
        blocks.extend(banks.values())
    for block in blocks:
        offsets, frequencies = block['offsets_seconds'], block['frequencies']
        if not offsets or len(offsets) != len(frequencies):
            raise ValueError("visit timing bank needs matched nonempty templates/frequencies")
        if any(isinstance(n, bool) or not isinstance(n, numbers.Integral) or n <= 0 for n in frequencies):
            raise ValueError("visit timing frequencies must be positive integers")
        if (type(block['observed_windows']) is not int or block['cumulative_frequencies'] != list(accumulate(frequencies))
                or block['observed_windows'] != sum(frequencies)):
            raise ValueError("visit timing empirical frequencies disagree")
        for values in offsets:
            if (not values or any(isinstance(t, bool) or not isinstance(t, numbers.Real) or not math.isfinite(t)
                    or not 0 <= t < days * 86400 for t in values) or values != sorted(values)):
                raise ValueError(f"visit timing offsets must be ordered finite source starts in [0,{days}d)")


_MEMORY_BANKS = {}
_MEMORY_BANK_LIMIT = 64


def _memory_bank(model, prior_session_count, older_session_count):
    """Count-memory mixture of the class banks, shared read-only by equal count pairs.

    The mixture is a pure function of the fitted head, the class banks and the two counts. Its
    template list is the fixed concatenation of the class banks; only the frequencies vary. The
    element-wise products and quotients and the left-to-right sums are those of the scalar recipe
    `probability * n / observed_windows`, `sum`, `n / total` and `accumulate`.
    """
    from simulate.v4.irl.visit_count_memory import predict_count_probabilities
    head, class_banks = model['count_memory'], model['regular_class_banks']
    counts = (prior_session_count, older_session_count)
    exact = all(type(count) is int for count in counts)
    cached = _MEMORY_BANKS.get(id(model))
    if cached is None or cached[0] is not head or cached[1] is not class_banks:
        if len(_MEMORY_BANKS) >= 2:
            _MEMORY_BANKS.clear()
        cached = _MEMORY_BANKS[id(model)] = (head, class_banks, {}, {})
    _, _, classes, banks = cached
    if exact and counts in banks:
        bank = banks[counts] = banks.pop(counts)  # keep the most recently used pairs
        return bank
    probabilities = predict_count_probabilities(head, prior_session_count, older_session_count)
    if not classes:
        offsets, weights = [], []
        for i in range(len(probabilities)):
            bank = class_banks[str(i)]
            offsets.extend(bank['offsets_seconds'])
            weights.append((np.asarray(bank['frequencies'], dtype=float), bank['observed_windows']))
        classes.update(offsets=offsets, weights=weights)
    frequencies = np.concatenate([probability * n / windows
                                  for probability, (n, windows) in zip(probabilities, classes['weights'])])
    total = float(frequencies.cumsum()[-1])
    frequencies = frequencies / total
    cumulative = frequencies.cumsum().tolist()
    frequencies = frequencies.tolist()
    cumulative[-1] = math.fsum(frequencies)
    bank = {'offsets_seconds': classes['offsets'], 'frequencies': frequencies, 'cumulative_frequencies': cumulative,
            'observed_windows': cumulative[-1], 'dynamic_probability_bank': True}
    if exact:
        if len(banks) >= _MEMORY_BANK_LIMIT:
            del banks[next(iter(banks))]
        banks[counts] = bank
    return bank


def _bank(model, profile_id, entry, active_previous30, *, prior_session_count=None, older_session_count=None):
    if not isinstance(entry, (bool, np.bool_)) or not isinstance(active_previous30, (bool, np.bool_)):
        raise ValueError("visit timing requires boolean entry and past-activity flags")
    if not isinstance(profile_id, str):
        raise ValueError("visit timing profile identity must be a string")
    if entry:
        block = model['entry_profile_banks'].get(profile_id)
        return (block, "entry_profile") if block else (model['entry_pool'], "entry_pool")
    if model.get('schema_version') == 4 and older_session_count is not None:
        return _memory_bank(model, prior_session_count, older_session_count), 'regular_count_memory'
    if model.get('schema_version') in (3, 4):
        index = count_bin_index(model, prior_session_count)
        block = model['regular_count_banks'].get(str(index))
        return (block, f"regular_count_bin_{index}") if block else (model['regular_pool'], "regular_count_pool_fallback")
    flag = str(int(active_previous30))
    block = model['regular_profile_banks'].get(profile_id, {}).get(flag)
    if block:
        return block, f"regular_profile_active{model['horizon_days']}_{flag}"
    if flag in model['regular_stratum_banks']:
        return model['regular_stratum_banks'][flag], f"regular_active{model['horizon_days']}_{flag}_pool"
    return model['regular_pool'], "regular_pool"


def sample_session_offsets(model, profile_id, entry, active_previous30, rng, *, prior_session_count=None, older_session_count=None):
    """Return one joint source schedule; caller intersects its actual visible exposure."""
    bank, scope = _bank(model, profile_id, entry, active_previous30, prior_session_count=prior_session_count, older_session_count=older_session_count)
    index = bisect_right(bank['cumulative_frequencies'], rng.random() * bank['observed_windows'] if bank.get('dynamic_probability_bank') else int(rng.integers(bank['observed_windows'])))
    return list(bank['offsets_seconds'][index]), scope


def first_session_share(model, profile_id, active_previous30, outcome_days, *, prior_session_count=None, older_session_count=None):
    """Exact conditional CDF of the same regular bank used by the runtime sampler."""
    if isinstance(outcome_days, bool) or not isinstance(outcome_days, numbers.Real) or not math.isfinite(outcome_days) or not 0 <= outcome_days <= model['horizon_days']:
        raise ValueError(f"visit timing outcome_days must be finite in [0,{model['horizon_days']}]")
    bank, _ = _bank(model, profile_id, False, active_previous30, prior_session_count=prior_session_count, older_session_count=older_session_count)
    limit = outcome_days * 86400
    weights = compress(bank['frequencies'], [offsets[0] < limit for offsets in bank['offsets_seconds']])
    return (math.fsum(weights) if bank.get('dynamic_probability_bank') else sum(weights)) / bank['observed_windows']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=Path('data/models/shopping_profiles_aligned_v6.json'))
    parser.add_argument('--source-cache', type=Path, default=Path('artifacts/v4/source_sample.parquet'))
    parser.add_argument('--cutoff-at')
    parser.add_argument('--domain', choices=('cosmetics', 'electronics'))
    parser.add_argument('--horizon-weeks', type=int, default=4, choices=(4,))
    parser.add_argument('--condition-on-count', action='store_true', help='Fit schema 3 strict-past four-week START-count banks.')
    parser.add_argument('--count-memory', action='store_true', help='Fit schema4 two-window count softmax; requires --condition-on-count.')
    parser.add_argument('--output', type=Path, default=Path('data/models/visit_timing_v4.json'))
    parser.add_argument('--report', type=Path, default=Path('docs/audit/simulator/visit_timing_training_v4.json'))
    args = parser.parse_args()
    if args.output.resolve() == args.report.resolve() or any(path.exists() for path in (args.output, args.report)):
        raise FileExistsError("visit timing output/report must be separate unused paths")
    from simulate.v4.irl.fit_donor_prior import load_prior_source
    base = json.loads(args.base.read_text())
    rows, cache = load_prior_source(base, args.source_cache)
    contract = base.get('source_contract', {})
    declared_cutoff = contract.get('training_cutoff_at', contract.get('outer_cutoff_at', CUTOFF))
    cutoff = args.cutoff_at or declared_cutoff
    domain = args.domain or contract.get('domain', base.get('source', {}).get('domain', 'cosmetics'))
    if ((args.cutoff_at and contract
            and _utc(args.cutoff_at) != _utc(declared_cutoff))
            or (args.domain and contract.get('domain') and args.domain != contract['domain'])
            or contract.get('clock_resolution', 'second') != 'second'):
        raise ValueError("retail timing arguments differ from the prepared source contract")
    model = fit_visit_timing(rows, base['observation_start'], base['observation_end'],
                             int(base.get('seed', 42)), cutoff, domain=domain, horizon_weeks=args.horizon_weeks,
                             condition_on_count=args.condition_on_count, count_memory=args.count_memory)
    digest = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
    model.update(source=base['source'], provenance={'base_path': str(args.base), 'base_sha256': digest(args.base),
        'source_cache': cache, 'source_cache_sha256': digest(args.source_cache), 'fitter_sha256': digest(__file__)})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(model, stream, separators=(',', ':'), ensure_ascii=False, allow_nan=False)
    report = {"passed": True, "model_path": str(args.output), "model_sha256": digest(args.output),
        "type": model['type'], "training": model['training'], "provenance": model['provenance'],
        "regular_anchors": model['regular_anchors'], "entry_anchor": model['entry_anchor'],
        "regular_anchor_hour_utc": 15, "limitations": model['limitations'],
        "adoption": "candidate; requires generated timing/fidelity and raw-integrity checks"}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open('x') as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
    print(json.dumps({key: report[key] for key in ('model_path', 'model_sha256', 'training')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
