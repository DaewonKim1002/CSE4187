"""One approved B05 restart after the numerical MILP certificate fix."""

import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import re
from hashlib import sha256

from .block_experiment import SOURCE, _check_pins, _check_v2, _environment, _runtime_pins, load_declaration
from .block_runner import _attempt_result, _attempts, _child, _event, _report, _wait_for_resources, _worker
from .policy_execution import _publish, file_sha256, require
from .run_spec import _read_json

BLOCK = "B05"
CHANGES = {"final_strategy/budget.py", "final_strategy/block_runner.py", "final_strategy/solver_recovery.py"}


def _runtime(declaration, original_source, changes):
    previous = {Path(name).relative_to(original_source).as_posix(): digest
                for name, digest in declaration["runtime"].items()}
    current = {Path(name).relative_to(SOURCE).as_posix(): digest for name, digest in _runtime_pins().items()}
    require(changes.keys() == CHANGES and current == previous | changes,
            "recovery runtime differs from approved source changes")
    require({key for key in current if previous.get(key) != current[key]} == CHANGES,
            "unexpected recovery runtime change set")


def _load(path, digest, approval_path, approval_sha):
    payload = Path(approval_path).read_bytes()
    require(sha256(payload).hexdigest() == approval_sha, "solver recovery approval SHA mismatch")
    record = json.loads(payload)
    declaration = load_declaration(path, digest, verify_inputs=False)
    require(declaration["schema_version"] == 2 and declaration["evaluation_scope"] == "fixed_baseline_comparison"
            and record["authorization"] == "v2_b05_adjacent_binary64_once"
            and record["declaration_sha256"] == digest and record["block"] == BLOCK
            and record["attempt"] == "attempt-001" and record["outcome_access"] == "not_accessed"
            and isinstance(record["approved_by"], str) and bool(record["approved_by"].strip())
            and datetime.fromisoformat(record["approved_at"]).utcoffset() is not None,
            "solver recovery approval does not match the frozen B05 run")
    _runtime(declaration, Path(record["original_source"]).resolve(), record["runtime_changes"])
    _check_pins(declaration["pins"])
    _check_v2(declaration, verify_inputs=True)
    require(_environment() == declaration["environment"], "frozen Python environment changed")
    binding = Path(declaration["output_root"]) / "declaration.json"
    require(file_sha256(binding) == digest, "recovery output belongs to a different declaration")
    return declaration, record


def _failed_files(attempt, reason="D2: invalid or unapproved plan (gap_feasible)"):
    require(_attempt_result(attempt) == {"status": "blocked", "runner_stage": "planning",
                                        "reason_type": "solver_not_approved"},
            "B05 does not have the approved solver failure")
    bundle = attempt / "experiment/bundle"
    failure = _read_json(bundle / "failure.json")
    require(failure["stage"] == "planning" and failure["reason"] == reason
            and not (bundle / "receipt.json").exists() and not (bundle / "replay").exists(),
            "B05 failure evidence differs")
    files = {}
    for path in sorted(attempt.rglob("*")):
        require(not path.is_symlink(), "unexpected symlink in failed B05")
        if not path.is_dir():
            require(path.is_file(), "unexpected failed B05 artifact")
            files[path.relative_to(attempt).as_posix()] = file_sha256(path)
    return files


def _check_completed(root, declaration, approved):
    earlier = [b for b in declaration["blocks"] if b["block_id"] != BLOCK]
    require({block["block_id"] for block in earlier} == approved.keys(), "missing prior completed blocks")
    for block in earlier:
        block_id = block["block_id"]
        attempts = _attempts(root, block)
        require(attempts, "missing prior block attempt")
        attempt = attempts[-1]
        digest = approved[block_id]
        require(_attempt_result(attempt) == {"status": "completed_verified", "receipt_sha256": digest}
                and file_sha256(attempt / "experiment/bundle/receipt.json") == digest,
                f"{block_id}: prior success evidence changed")
        _event(block_id, "reused_success_receipt", receipt_sha256=digest)


def _prior_processes(record):
    prior = record["previous_processes"]
    pids = [prior["supervisor"], prior["worker"]]
    require(len(set(pids)) == 2 and all(type(pid) is int and pid > 1 for pid in pids)
            and re.fullmatch(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", prior["boot_id"]),
            "invalid original process identity")
    if prior["boot_id"] == Path("/proc/sys/kernel/random/boot_id").read_text().strip():
        require(not any(Path(f"/proc/{pid}").exists() for pid in pids), "original process is still present")


def _target_attempt(record):
    return "attempt-003" if "correction" in record else "attempt-002"


def _check_correction(attempts, correction):
    require(len(attempts) >= 2, "missing prior recovery attempt")
    earlier = attempts[1]
    authorization = _read_json(earlier / "recovery-authorization.json")
    require(authorization["approval_sha256"] == correction["prior_approval_sha256"],
            "corrective recovery does not bind the prior approval")
    require(_failed_files(earlier, "C: invalid or unapproved plan (feasible_uncertified)")
            == correction["attempt_files_sha256"], "prior recovery artifacts changed")
    _prior_processes(correction)


def _run(declaration, digest, record, approval):
    root = Path(declaration["output_root"])
    binding = root / "declaration.json"
    block = next(b for b in declaration["blocks"] if b["block_id"] == BLOCK)
    with (root / ".execution.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        _prior_processes(record)
        attempts = _attempts(root, block)
        target = _target_attempt(record)
        count = int(target.rsplit("-", 1)[-1])
        require(attempts and len(attempts) <= count and _failed_files(attempts[0]) == record["failed_files_sha256"],
                "B05 original attempt changed or recovery already consumed")
        if "correction" in record:
            _check_correction(attempts, record["correction"])
        _check_completed(root, declaration, record["prior_receipts_sha256"])
        if len(attempts) == count:
            attempt = attempts[-1]
            require(_read_json(attempt / "recovery-authorization.json")["approval_sha256"] == approval[1]
                    and _attempt_result(attempt)["status"] == "completed_verified",
                    "B05 restart already consumed")
        else:
            if not _wait_for_resources(root, BLOCK):
                return 1
            attempt = root / BLOCK / target
            attempt.mkdir(mode=0o700)
            _publish(attempt / "recovery-authorization.json",
                     {"approval_sha256": approval[1], "authorization": record})
            _event(BLOCK, "solver_recovery_started")
            code = _child("_worker", binding, digest, block, attempt, lock, solver_recovery=approval)
            if code or _attempt_result(attempt)["status"] != "completed_verified":
                result = _attempt_result(attempt)
                _event(BLOCK, result["status"], reason=result.get("reason_type"), stage_at_failure=result.get("runner_stage"))
                return 1
            _event(BLOCK, "completed_verified", receipt_verified=True, solver_approved=True)
        return _child("_report", binding, digest, None, None, lock, export=True, solver_recovery=approval)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("validate", "run", "_worker", "_report"))
    parser.add_argument("--declaration", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--approval", required=True, type=Path)
    parser.add_argument("--approval-sha256", required=True)
    parser.add_argument("--block")
    parser.add_argument("--attempt", type=Path)
    args = parser.parse_args(argv)
    declaration, record = _load(args.declaration, args.sha256, args.approval, args.approval_sha256)
    if args.action == "validate":
        _event(BLOCK, "solver_recovery_declaration_verified")
        return 0
    if args.action == "run":
        return _run(declaration, args.sha256, record, (args.approval.resolve(), args.approval_sha256))
    root = Path(declaration["output_root"])
    lock = root / ".execution.lock"
    require(any(fd.resolve() == lock for fd in Path("/proc/self/fd").iterdir() if int(fd.name) > 2),
            "missing inherited solver recovery lock")
    if args.action == "_report":
        _report(declaration, args.sha256, solver_recovery={"approval_sha256": args.approval_sha256,
                "block": BLOCK, "runtime_changes": record["runtime_changes"]})
    else:
        require(args.block == BLOCK and args.attempt.resolve() == root / BLOCK / _target_attempt(record),
                "worker outside the approved B05 attempt")
        require(_read_json(args.attempt / "recovery-authorization.json")["approval_sha256"] == args.approval_sha256,
                "worker recovery authorization differs")
        block = next(item for item in declaration["blocks"] if item["block_id"] == BLOCK)
        import resource
        try:
            _worker(declaration, block, args.attempt)
        finally:
            _publish(args.attempt / "worker-rss.json",
                     {"max_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
