"""Execute the frozen Tianchi retention protocol without overwriting artifacts."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from threadpoolctl import threadpool_limits

from analysis.uplift.retention_decomposition import build_rows, run_analysis
from analysis.uplift.tianchi_events import (
    _V4_OUTPUT, _require_holdout_authorization, file_sha256,
    list_action2_receipt_calls, read_tianchi_events,
)

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / 'artifacts/retention_decomposition_20261130/protocol.json'
PROTOCOL_SHA = '854577ca2b7e8836505d7ddf2e214c699b3d3816e89edf4c2c96d65894a89187'
AMENDMENT = ROOT / 'artifacts/retention_decomposition_20261130/amendment_1.json'
AMENDMENT_SHA = 'ce44c7fa8845df5b4fe493b4ff43dab436fe587260df28d445870c48989b5cf3'
BRIDGE = ROOT / 'artifacts/tianchi_effect_head_20261130_v2/bridge.json'


def interval(item):
    if item['estimate'] is None:
        return '추정 불가'
    lo, hi = item['ci95']
    return f"{100 * item['estimate']:.2f} [{100 * lo:.2f}, {100 * hi:.2f}]"


def markdown(report):
    primary = report['primary']
    lines = [
        '# Tianchi 쿠폰 수령 후 재방문 분해', '',
        '단위: %p, 대괄호는 사용자 군집 부트스트랩 95% 신뢰구간. '
        '앵커 당일 클릭·구매가 있었고 직전 5주 수령이 없는 사용자 행 중 브리지 지원 범위만 분석했다.', '',
        '관찰 비교이며 사용자 주도 쿠폰 수령의 선택 편향이 제거된 인과효과로 해석할 수 없다. '
        '후기 차이는 지속적 선택의 지표, 초기−후기 차이는 쿠폰 기간에 한정된 초과 차이다.', '',
        '| 페르소나 | 결과 | 초기 1–28일 | 후기 36–63일 | DiD | 처치 행 | 처치 soft mass | 재방문 판정 |',
        '|---|---|---:|---:|---:|---:|---:|---|',
    ]
    for persona, group in primary['overlap']['groups'].items():
        for outcome in ('return', 'purchase'):
            result = group['contrasts']
            lines.append(f"| {persona} | {outcome} | {interval(result[outcome + '_early'])} | "
                         f"{interval(result[outcome + '_late'])} | {interval(result['DiD_' + outcome])} | "
                         f"{group['treated_rows']} | {group['treated_soft_mass']:.2f} | {group['verdict']} |")
    lines += ['', '처치 soft mass 30 미만 페르소나는 보고 기준 미충족. '
              '재방문 DiD 하한이 0보다 클 때만 기간 한정 효과를 지지한다.', '',
              '| 앵커 | 존재 행 | 사용자 | 1차 행 | 1차 사용자 | 1차 처치 | 지원 1차 행 | 지원 처치 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in report['counts']['anchors']:
        lines.append('| ' + ' | '.join(str(row[k]) for k in (
            'anchor', 'rows', 'users', 'primary_rows', 'primary_users', 'primary_treated',
            'supported_primary_rows', 'supported_primary_treated')) + ' |')
    lines += ['', '## 민감도 및 진단', '',
              '| 비교 | 결과 | 초기 | 후기 | DiD |', '|---|---|---:|---:|---:|']
    for label, analysis in [('1:1 매칭', primary['matching']),
                            ('구 Action 2 정의·동일 행', primary['old_definition']),
                            ('구 정의−수정 정의', primary['old_minus_corrected'])]:
        results = analysis['groups']['pooled']['contrasts']
        for outcome in ('return', 'purchase'):
            lines.append(f"| {label} | {outcome} | {interval(results[outcome + '_early'])} | "
                         f"{interval(results[outcome + '_late'])} | {interval(results['DiD_' + outcome])} |")
    diag = primary['diagnostics']
    lines += ['', f"매칭 쌍: {diag['matching']['pairs']:,}. "
              f"가중 후 최대 |SMD|: {diag['balance']['max_abs_after']:.6f}; "
              f"pre_placebo SMD: {diag['balance']['smd_after']['pre_placebo']:.6f}.",
              '추가 수령 비율 및 사용된 쿠폰 수령 비중은 report.json에 분모·신뢰구간과 함께 기록했다.', '',
              '## 잔존 Action 2 수령 정의', '']
    lines += [f"- `{x['path']}:{x['line']}`: `{x['text'].strip()}`"
              for x in report['action2_receipt_calls']]
    lines += ['', '## 재현 및 한계', '',
              '- 직전 수령이 있는 2차 층, 미지원 행, 페르소나별 균형과 표본 수는 report.json에 포함.',
              '- 부트스트랩은 사용자를 복원 추출하며 모든 앵커 행을 함께 유지한다. '
              '원표본의 propensity·브리지·매칭을 고정한 조건부 구간이다.',
              '- 모든 결과 창은 원본 관측 기간 안에서 완전히 관측된다. '
              '다중 페르소나 비교의 구간은 개별 95% 구간이다.',
              '- 프로토콜에서 지정하지 않은 구현 선택은 report.json의 implementation_details에 기록.',
              f"- 실행 명령: `{report['reproducibility']['command']}`",
              f"- 프로토콜 SHA256: `{report['provenance']['protocol_sha256']}`",
              f"- 원자료 SHA256: `{report['provenance']['raw_sha256']}`", '']
    return '\n'.join(lines)


def run(output, unit='original', *, _holdout_token=None):
    if _holdout_token is not None:
        _require_holdout_authorization(_holdout_token)
        if unit != 'amended' or Path(output).resolve() != (_V4_OUTPUT / 'holdout_source').resolve():
            raise ValueError('v4 holdout source requires its fixed output and amended unit')
    if unit == 'amended' and file_sha256(AMENDMENT) != AMENDMENT_SHA:
        raise ValueError('frozen amendment SHA256 mismatch')
    if file_sha256(PROTOCOL) != PROTOCOL_SHA:
        raise ValueError('frozen protocol SHA256 mismatch')
    requested_output = Path(output)
    output = requested_output.resolve()
    targets = ('rows.private.parquet', 'report.json', 'report.md')
    if output.exists() and (not output.is_dir() or any((output / name).exists() for name in targets)):
        raise FileExistsError(f'refusing to overwrite output: {output}')
    protocol = json.loads(PROTOCOL.read_text())
    bridge_sha = file_sha256(BRIDGE)
    bridge = json.loads(BRIDGE.read_text())
    code_paths = [Path(__file__).resolve(),
                  ROOT / 'src/analysis/uplift/retention_decomposition.py',
                  ROOT / 'src/analysis/uplift/tianchi_events.py',
                  ROOT / 'src/analysis/uplift/p1_transport.py',
                  ROOT / 'src/analysis/uplift/type_effect.py',
                  ROOT / 'src/analysis/persona/cluster.py',
                  ROOT / 'tests/test_retention_decomposition.py']
    initial_hashes = {str(p.relative_to(ROOT)): file_sha256(p) for p in code_paths}
    test_command = [sys.executable, '-m', 'pytest', '-q', 'tests/test_retention_decomposition.py']
    tests = subprocess.run(test_command, cwd=ROOT, text=True, capture_output=True)
    if tests.returncode or 'skipped' in tests.stdout:
        raise RuntimeError(f'required tests failed or skipped:\n{tests.stdout}\n{tests.stderr}')
    print(tests.stdout.strip(), flush=True)
    print('Verifying raw SHA256 and streaming ' + ('sealed holdout' if _holdout_token is not None else 'train') + ' events', flush=True)
    behavior, receipts, audit = read_tianchi_events(
        protocol['source']['raw_online_csv'], protocol['source']['raw_online_sha256'],
        **({'user_byte_range': (153, 205), '_holdout_token': _holdout_token}
           if _holdout_token is not None else {}))
    print(f"Building rows: {len(behavior):,} behavior events, {len(receipts):,} receipts", flush=True)
    rows = build_rows(behavior, receipts, bridge, unit=unit, _holdout_token=_holdout_token)
    del behavior, receipts
    print(f'Estimating {len(rows):,} anchor rows; clustered bootstrap B=2000 seed=107', flush=True)
    with threadpool_limits(limits=1):
        report, rows = run_analysis(rows, _holdout_token=_holdout_token)
    final_hashes = {str(p.relative_to(ROOT)): file_sha256(p) for p in code_paths}
    if (initial_hashes != final_hashes or file_sha256(PROTOCOL) != PROTOCOL_SHA
            or file_sha256(BRIDGE) != bridge_sha):
        raise RuntimeError('analysis code/protocol changed during execution; rerun required')
    report.update({
        'schema_version': 1, 'protocol': protocol, 'source_audit': audit,
        'unit': unit,
        'provenance': {'protocol_sha256': PROTOCOL_SHA,
                       'amendment_sha256': AMENDMENT_SHA if unit == 'amended' else None,
                       'raw_sha256': protocol['source']['raw_online_sha256'],
                       'bridge_sha256': bridge_sha, 'code_sha256': final_hashes,
                       'git_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                       'created_at_utc': datetime.now(timezone.utc).isoformat()},
        'reproducibility': {'command': (f'PYTHONPATH=src:.. {sys.executable} scripts/calibrate_coupon_effect_v4.py --stage holdout --output {_V4_OUTPUT.relative_to(ROOT)}'
                                        if _holdout_token is not None else
                                        f'PYTHONPATH=src {sys.executable} scripts/run_retention_decomposition.py --output {requested_output} --unit {unit}'),
                            'python': platform.python_version(), 'numpy': np.__version__,
                            'pandas': pd.__version__, 'scipy': scipy.__version__, 'sklearn': sklearn.__version__,
                            'tests': {'command': ' '.join(test_command), 'exit_code': tests.returncode,
                                      'stdout': tests.stdout, 'stderr': tests.stderr}},
        'action2_receipt_calls': list_action2_receipt_calls(ROOT),
        'protocol_deviations': [],
    })
    if _holdout_token is not None:
        report['user_byte_range'] = [153, 205]
        report['implementation_details']['bootstrap_se'] = 'sample standard deviation of finite user-cluster replicates, ddof=1'
    rows['user_key'] = rows.pop('user_id').map(
        lambda uid: hashlib.sha256(f'193:{uid}'.encode()).hexdigest())
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'rows.private.parquet').open('xb') as target:
        rows.to_parquet(target, index=False)
    with (output / 'report.json').open('x') as target:
        json.dump(report, target, ensure_ascii=False, indent=2, allow_nan=False)
        target.write('\n')
    with (output / 'report.md').open('x') as target:
        target.write(markdown(report))
    print(f'Complete: {output}', flush=True)
    return report


def run_coupon_effect_v4_holdout(output, *, _holdout_token):
    """Internal stage entry; the public CLI remains train-only."""
    return run(output, unit='amended', _holdout_token=_holdout_token)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--unit', choices=('original', 'amended'), default='original')
    args = parser.parse_args()
    run(args.output, args.unit)


if __name__ == '__main__':
    main()
