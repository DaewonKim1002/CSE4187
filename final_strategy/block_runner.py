
"""WSL supervisor for sequential, independently verified five-arm blocks."""

import argparse
from datetime import datetime
import errno
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
from tempfile import NamedTemporaryFile
from time import monotonic, sleep

from .block_experiment import (
    SOURCE, block_spec, load_declaration, prepare_block_planning, prepare_declaration, prepare_v2_declaration,
    validate_block_set, verify_block, _check_pins, _environment, _runtime_pins,
)
from .block_experiment_analysis import analyze_verified_blocks
from .policy_execution import _publish, file_sha256, require
from .run_spec import _read_json, resolve_stage_inputs
from .experiment_sources import baseline_directory
from .run_workflow import run_workflow
from .validation import InputValidationError

_GIB = 1024**3
_RETRYABLE = {errno.ENOSPC, errno.EIO, errno.ENOMEM, errno.EDQUOT, errno.EAGAIN}
_RESOURCE_RECHECK_SECONDS = 30
_RESOURCE_WAIT_SECONDS = 30 * 60


class _ResourceShortage(InputValidationError):
    def __init__(self, resources):
        self.resources = resources
        super().__init__("insufficient available resources: " + ", ".join(resources))


def _event(block_id, stage, **details):
    print(json.dumps(dict(block_id=block_id, stage=stage, **details), allow_nan=False), flush=True)


def _memory_info():
    rows = Path("/proc/meminfo").read_text().splitlines()
    return {key.removesuffix(":"): int(value) * 1024 for key, value, *_ in map(str.split, rows)}


def _host_available():
    query = "[int64]((Get-CimInstance Win32_OperatingSystem -ErrorAction Stop).FreePhysicalMemory) * 1024"
    return int(subprocess.check_output(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", query],
                                       timeout=20, text=True).strip())


def _preflight(path):
    require(platform.system() == "Linux" and "microsoft" in platform.release().lower()
            and platform.python_version() == "3.12.3", "execution requires WSL Python 3.12.3")
    memory = _memory_info()
    disk = shutil.disk_usage(path)
    host = _host_available()
    _event(None, "resource_preflight", guest_available_bytes=memory["MemAvailable"],
           guest_total_bytes=memory["MemTotal"], swap_free_bytes=memory["SwapFree"],
           swap_total_bytes=memory["SwapTotal"], windows_available_bytes=host, disk_free_bytes=disk.free)
    require(memory["MemTotal"] >= 9 * _GIB and memory["SwapTotal"] >= 7 * _GIB,
            "WSL memory or Swap differs from the prepared environment")
    # Run only with headroom for one 10,000-person world and its retained inputs.
    shortfalls = [name for name, available, minimum in (
        ("windows_ram", host, 2 * _GIB),
        ("wsl_ram", memory["MemAvailable"], 6 * _GIB),
        ("swap", memory["SwapFree"], 6 * _GIB),
        ("disk", disk.free, 25 * _GIB),
    ) if available < minimum]
    if shortfalls:
        raise _ResourceShortage(shortfalls)


def _wait_for_resources(path, block_id):
    started = monotonic()
    deadline = started + _RESOURCE_WAIT_SECONDS
    shortfalls = None
    while True:
        checked_at = monotonic()
        try:
            _preflight(path)
        except _ResourceShortage as exc:
            shortfalls = exc.resources
        else:
            now = monotonic()
            if shortfalls is None or now <= deadline:
                if shortfalls is not None:
                    _event(block_id, "resources_restored", elapsed_seconds=round(now - started, 2))
                return True
        now = monotonic()
        remaining = deadline - now
        if remaining <= 0:
            _event(block_id, "blocked", reason="resource_wait_timeout",
                   elapsed_seconds=round(now - started, 2), resources=shortfalls)
            return False
        delay = min(max(0, checked_at + _RESOURCE_RECHECK_SECONDS - now), remaining)
        _event(block_id, "resource_wait", elapsed_seconds=round(now - started, 2),
               retry_in_seconds=round(delay, 2), resources=shortfalls)
        sleep(delay)


def _sample(pid, root, initial_free):
    # Sample the entire process tree, including external solver processes.
    queue, seen, rss, swap = [pid], set(), 0, 0
    for process in queue:
        if process in seen:
            continue
        seen.add(process)
        proc = Path(f"/proc/{process}")
        try:
            status = proc.joinpath("status").read_text().splitlines()
            values = {k: int(parts[0]) * 1024 for line in status
                      for k, *parts in [line.split()] if k in ("VmRSS:", "VmSwap:")}
            rss += values.get("VmRSS:", 0)
            swap += values.get("VmSwap:", 0)
            for task in proc.joinpath("task").iterdir():
                queue.extend(map(int, task.joinpath("children").read_text().split()))
        except (FileNotFoundError, ProcessLookupError):
            # Worker threads and children may exit during sampling.
            continue
    memory = _memory_info()
    io = {key: int(value) for key, value in (line.split() for line in Path("/proc/vmstat").read_text().splitlines())
          if key in ("pswpin", "pswpout")}
    stage_path = root / "progress.jsonl"
    try:
        with stage_path.open(encoding="utf-8") as stream:
            stage = next(reversed(list(stream)), "")
        phase = json.loads(stage)["stage"] if stage else "starting"
    except (FileNotFoundError, json.JSONDecodeError):
        phase = "starting"
    return dict(process_tree_rss_bytes=rss, process_tree_swap_bytes=swap, stage=phase,
                guest_swap_used_bytes=memory["SwapTotal"] - memory["SwapFree"],
                disk_growth_bytes=max(0, initial_free - shutil.disk_usage(root).free), **io)


def _progress(attempt, stage):
    with (attempt / "progress.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"stage": stage}) + "\n")


def _failure_reason(exc):
    message = str(exc)
    for fragment, reason in (
        ("pre-assignment eligible customer", "eligible_count_mismatch"),
        ("invalid or unapproved plan", "solver_not_approved"),
        ("unproven MILP plan", "solver_not_approved"),
        ("source", "source_or_provenance_validation_error"),
    ):
        if fragment in message:
            return reason
    return type(exc).__name__


def _worker(declaration, block, attempt):
    output = attempt / "experiment"
    spec = block_spec(declaration, block, output)
    baseline = baseline_directory(output / "bundle", spec.to_dict()["stages"]["final_runner"].get("baseline_source"))
    _progress(attempt, "baseline")

    def prepare(features, _history):
        _progress(attempt, "eligibility")
        result = prepare_block_planning(features, baseline / "dataset")
        _progress(attempt, "eligibility_verified")
        return result

    try:
        run_workflow(spec, "experiment", output=output, cost_source=declaration.get("cost_directory"),
                     prepare_planning=prepare)
        _progress(attempt, "runner_receipt_published")
        verify_block(declaration, block, output)
        receipt_sha = file_sha256(output / "bundle/receipt.json")
        _publish(attempt / "result.json", {"status": "completed_verified", "receipt_sha256": receipt_sha})
        _progress(attempt, "completed_verified")
    except Exception as exc:
        failure = output / "bundle/failure.json"
        runner_stage = _read_json(failure).get("stage") if failure.is_file() else None
        technical = isinstance(exc, MemoryError) or isinstance(exc, OSError) and exc.errno in _RETRYABLE
        _publish(attempt / "result.json",
                 {"status": "failed" if technical else "blocked", "runner_stage": runner_stage,
                  "reason_type": _failure_reason(exc)})
        # Detailed Runner exceptions remain in the private attempt artifacts.
        raise


def _child(command, path, digest, block, attempt, lock, *, export=False, recovery=None, resource_wait=None, solver_recovery=None):
    argv = [sys.executable, "-B", "-m", "final_strategy.block_runner", command,
            "--declaration", str(path), "--sha256", digest]
    if solver_recovery:
        argv[3] = "final_strategy.solver_recovery"
        argv += ["--approval", str(solver_recovery[0]), "--approval-sha256", solver_recovery[1]]
    if block:
        argv += ["--block", block["block_id"], "--attempt", str(attempt)]
    if recovery:
        argv += ["--recovery-approval", str(recovery[0]), "--recovery-approval-sha256", recovery[1]]
    if resource_wait:
        argv += ["--resource-wait-approval", str(resource_wait[0]), "--resource-wait-approval-sha256", resource_wait[1]]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (SOURCE, SOURCE / "simulator/src"))),
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUNBUFFERED="1")
    cwd = SOURCE
    if export:
        root = Path(path).parent
        with NamedTemporaryFile(dir=root, prefix=command.removeprefix("_") + "-", suffix=".log",
                                delete=False) as log:
            result = subprocess.run(argv, cwd=cwd, env=env, pass_fds=(lock.fileno(),),
                                    stdout=log, stderr=subprocess.STDOUT, check=False)
            if result.returncode:
                _event(None if block is None else block["block_id"], "blocked",
                       reason="report_or_receipt_verification_failed", private_log=log.name)
            elif command == "_report":
                _event(None, "all_blocks_verified", report=str(root / "blocked-experiment-report.json"))
            else:
                _event(block["block_id"], "reused_verified", receipt_verified=True, solver_approved=True)
            return result.returncode
    initial_free = shutil.disk_usage(attempt).free
    started = monotonic()
    peaks = dict(process_tree_rss_bytes=0, process_tree_swap_bytes=0, guest_swap_used_bytes=0,
                 disk_growth_bytes=0)
    first = None
    last_stage, last_notice = None, -60
    with (attempt / "worker.log").open("xb") as log, (attempt / "resources.jsonl").open("x", encoding="utf-8") as samples:
        with subprocess.Popen(argv, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT,
                              pass_fds=(lock.fileno(),)) as process:
            while process.poll() is None:
                sample = _sample(process.pid, attempt, initial_free)
                if first is None:
                    first = sample
                for key in peaks:
                    peaks[key] = max(peaks[key], sample[key])
                if sample["stage"] == "eligibility_verified":
                    bundle = attempt / "experiment/bundle"
                    if (bundle / "replay").is_dir():
                        sample["stage"] = "replay_and_runner_verification"
                    elif (bundle / "ledgers/assignments.parquet").is_file():
                        sample["stage"] = "solver_planning"
                elapsed = round(monotonic() - started, 2)
                record = sample | {"elapsed_seconds": elapsed}
                samples.write(json.dumps(record) + "\n")
                samples.flush()
                if sample["stage"] != last_stage or elapsed - last_notice >= 60:
                    _event(block["block_id"], sample["stage"], pid=process.pid, elapsed_seconds=elapsed,
                           process_tree_rss_bytes=sample["process_tree_rss_bytes"],
                           guest_swap_used_bytes=sample["guest_swap_used_bytes"],
                           disk_growth_bytes=sample["disk_growth_bytes"])
                    last_stage, last_notice = sample["stage"], elapsed
                sleep(2)
    elapsed = round(monotonic() - started, 2)
    _publish(attempt / "resources.json", dict(
        elapsed_seconds=elapsed, exit_status=process.returncode, sampled_peaks=peaks,
        worker_max_rss_bytes=_worker_rss(attempt),
        **{key + "_delta_pages": max(0, value - first[key])
           for key, value in _swap_counters().items() if first is not None},
    ))
    return process.returncode


def _swap_counters():
    return {key: int(value) for key, value in (line.split() for line in Path("/proc/vmstat").read_text().splitlines())
            if key in ("pswpin", "pswpout")}


def _worker_rss(attempt):
    path = attempt / "worker-rss.json"
    return _read_json(path)["max_rss_bytes"] if path.is_file() else None


def _attempts(root, block):
    parent = root / block["block_id"]
    attempts = sorted(parent.glob("attempt-*")) if parent.exists() else []
    require(not parent.is_symlink() and all(path.is_dir() and not path.is_symlink()
            and path.name == f"attempt-{i:03}" for i, path in enumerate(attempts, 1)),
            "unexpected attempt directory")
    return attempts


def _attempt_result(attempt):
    path = attempt / "result.json"
    if path.is_file():
        return _read_json(path)
    resources = attempt / "resources.json"
    if resources.is_file() and _read_json(resources)["exit_status"] == -9:
        return {"status": "failed", "reason_type": "worker_killed"}
    return {"status": "blocked", "reason_type": "incomplete_attempt"}


def _approved_recovery(path, digest, declaration_digest):
    require(path is not None and re.fullmatch(r"[0-9a-f]{64}", digest or ""),
            "recovery requires an approval file and its recorded SHA-256")
    payload = Path(path).read_bytes()
    require(sha256(payload).hexdigest() == digest, "recovery approval SHA-256 mismatch")
    record = json.loads(payload)
    require(record["schema_version"] == 1 and record["authorization"] == "restart_interrupted_once"
            and record["declaration_sha256"] == declaration_digest
            and record["attempt"] == "attempt-001"
            and record["outcome_access"] == "not_accessed"
            and isinstance(record["approved_by"], str) and bool(record["approved_by"].strip())
            and datetime.fromisoformat(record["approved_at"]).utcoffset() is not None,
            "invalid recovery approval, declaration binding or outcome attestation")
    return record


def _approved_resource_wait(path, digest, declaration_digest, recovery, prior_approval):
    require(path is not None and re.fullmatch(r"[0-9a-f]{64}", digest or "") and recovery is not None,
            "resource wait update requires its approval file, SHA-256 and the original recovery approval")
    payload = Path(path).read_bytes()
    require(sha256(payload).hexdigest() == digest, "resource wait approval SHA-256 mismatch")
    record = json.loads(payload)
    require(record["schema_version"] == 1 and record["authorization"] == "bounded_resource_wait"
            and record["declaration_sha256"] == declaration_digest
            and record["recovery_approval_sha256"] == recovery[1]
            and record["previous_runner_sha256"] == prior_approval["runner_sha256"]
            and record["interval_seconds"] == _RESOURCE_RECHECK_SECONDS
            and record["timeout_seconds"] == _RESOURCE_WAIT_SECONDS
            and isinstance(record["approved_by"], str) and bool(record["approved_by"].strip())
            and datetime.fromisoformat(record["approved_at"]).utcoffset() is not None,
            "invalid resource wait approval or original recovery binding")
    return record


def _load_run_declaration(path, digest, approval, resource_approval=None):
    if approval is None:
        return load_declaration(path, digest)
    declaration = load_declaration(path, digest, verify_inputs=False)
    require(declaration.get("schema_version", 1) == 1, "V2 requires a newly pinned runtime without legacy recovery approvals")
    runner = str(Path(__file__).resolve())
    replacement = (resource_approval or approval)["runner_sha256"]
    require(runner in declaration["runtime"] and re.fullmatch(r"[0-9a-f]{64}", replacement),
            "invalid approved supervisor fingerprint")
    require(_runtime_pins() == (declaration["runtime"] | {runner: replacement}),
            "runtime differs from frozen sources and the approved supervisor")
    _check_pins(declaration["pins"])
    require(_environment() == declaration["environment"], "frozen Python environment changed")
    return declaration


def _check_interrupted_attempt(attempt, approval):
    # Call only under the execution lock inherited by every official worker.
    require(_attempt_result(attempt).get("reason_type") == "incomplete_attempt"
            and not (attempt / "resources.json").exists(),
            "recovery applies only to an interruption without an exit record")
    artifacts = {}
    for path in sorted(attempt.rglob("*")):
        require(not path.is_symlink(), "interrupted attempt contains a symbolic link")
        require(path.name not in {"receipt.json", "failure.json", "blocked-experiment-report.json"},
                "interrupted attempt has an existing receipt or failure record")
        if not path.is_dir():
            require(path.is_file(), "unexpected interrupted attempt artifact")
            artifacts[path.relative_to(attempt).as_posix()] = file_sha256(path)
    require(artifacts and artifacts == approval["attempt_files_sha256"], "interrupted attempt artifact SHA-256 mismatch")
    prior = approval["previous_processes"]
    pids = [prior["supervisor"], prior["worker"]]
    require(len(set(pids)) == 2 and all(type(pid) is int and pid > 1 for pid in pids)
            and re.fullmatch(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", prior["boot_id"]),
            "invalid interrupted process identities")
    if prior["boot_id"] == Path("/proc/sys/kernel/random/boot_id").read_text().strip():
        require(not any(Path(f"/proc/{pid}").exists() for pid in pids), "interrupted process is still present")


def _recoverable_attempt(root, declaration, approval, approval_digest):
    block_id = approval["block_id"]
    block_ids = [block["block_id"] for block in declaration["blocks"]]
    require(block_id in block_ids, "recovery block is outside the frozen declaration")
    block = declaration["blocks"][block_ids.index(block_id)]
    attempts = _attempts(root, block)
    require(1 <= len(attempts) <= 2, "recovery attempt limit or missing original attempt")
    _check_interrupted_attempt(attempts[0], approval)
    if len(attempts) == 2:
        receipt = attempts[1] / "recovery-authorization.json"
        require(receipt.is_file() and _read_json(receipt)["approval_sha256"] == approval_digest,
                "recovery attempt limit or authorization already consumed")
        return None
    return block_id


def _latest_verified(declaration, block):
    attempts = _attempts(Path(declaration["output_root"]), block)
    require(attempts and _attempt_result(attempts[-1])["status"] == "completed_verified",
            f'{block["block_id"]}: missing verified block')
    attempt = attempts[-1]
    row = verify_block(declaration, block, attempt / "experiment")
    require(row["receipt_sha256"] == _attempt_result(attempt)["receipt_sha256"], "saved receipt digest mismatch")
    return row


def _report(declaration, digest, *, solver_recovery=None):
    root = Path(declaration["output_root"])
    rows = [_latest_verified(declaration, block) for block in declaration["blocks"]]
    validate_block_set(declaration, rows)
    # Source receipts keep the full individual ledgers, including censor/exclusion reasons.
    for row in rows:
        del row["customers"]
    result = analyze_verified_blocks(rows, family_alpha=.05)
    result.update(declaration_sha256=digest, design_status="planning_unapproved",
                  source_revision=declaration["source_revision"], simulator_tree=declaration["simulator_tree"],
                  frozen_cost_seal=declaration["frozen_cost_seal"], model_versions=declaration["model_versions"],
                  power_reference=declaration["power_reference"])
    if declaration.get("schema_version", 1) == 2:
        result.update(evaluation_scope=declaration["evaluation_scope"], calibrated_cost=declaration["calibrated_cost"],
                      reserve_percentage=declaration["reserve_percentage"],
                      block_planning_budget_by_arm=declaration["block_planning_budget_by_arm"])
    if solver_recovery is not None:
        result["solver_recovery"] = solver_recovery
    path = root / "blocked-experiment-report.json"
    if path.exists():
        previous = _read_json(path)
        if declaration.get("schema_version", 1) == 1 and "economic_metrics" not in previous:
            result.pop("economic_metrics", None)
        require(previous == json.loads(json.dumps(result, allow_nan=False)),
                "existing report differs from reverified results")
    else:
        _publish(path, result)


def _supervise(declaration, path, digest, retry, recovery=None, resource_wait=None):
    import fcntl

    root = Path(declaration["output_root"])
    os.umask(0o077)
    _preflight(root if root.exists() else root.parent)
    root.mkdir(mode=0o700, exist_ok=True)
    with (root / ".execution.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        binding = root / "declaration.json"
        recover_block = None
        child_options = {"recovery": recovery} if recovery else {}
        if resource_wait:
            child_options["resource_wait"] = resource_wait
        if recovery:
            require(binding.is_file() and file_sha256(binding) == digest,
                    "interrupted run is not bound to the frozen declaration")
            approval = _approved_recovery(*recovery, digest)
            recover_block = _recoverable_attempt(root, declaration, approval, recovery[1])
            require(recover_block is None or retry is None, "interruption recovery and technical retry are separate")
        if binding.exists():
            require(file_sha256(binding) == digest, "existing output belongs to a different declaration")
        else:
            require(not any(p.name != ".execution.lock" for p in root.iterdir()), "existing output is not claimable")
            contents = path.read_bytes()
            require(sha256(contents).hexdigest() == digest, "declaration changed before execution")
            with binding.open("xb") as stream:
                stream.write(contents)
        for block in declaration["blocks"]:
            block_id = block["block_id"]
            attempts = _attempts(root, block)
            status = _attempt_result(attempts[-1]) if attempts else {"status": "pending"}
            _event(block_id, status["status"], reason=status.get("reason_type"))
            if status["status"] == "completed_verified":
                if _child("_verify", binding, digest, block, attempts[-1], lock, export=True, **child_options):
                    _event(block_id, "blocked", reason="completed_receipt_no_longer_valid")
                    return 1
                continue
            if status["status"] != "pending" and block_id != recover_block and not (
                    status["status"] == "failed" and retry == block_id and len(attempts) == 1):
                _event(block_id, "blocked", reason="failed_or_interrupted_block_requires_resolution")
                return 1
            if not _wait_for_resources(root, block_id):
                return 1
            attempt = root / block_id / f"attempt-{len(attempts) + 1:03}"
            attempt.mkdir(mode=0o700, parents=True, exist_ok=False)
            if block_id == recover_block:
                _publish(attempt / "recovery-authorization.json",
                         {"approval_sha256": recovery[1], "authorization": approval})
            _event(block_id, "running")
            code = _child("_worker", binding, digest, block, attempt, lock, **child_options)
            result = _attempt_result(attempt)
            if code or result["status"] != "completed_verified":
                _event(block_id, result["status"], runner_stage=result.get("runner_stage"),
                       reason=result.get("reason_type"), resources=str(attempt / "resources.json"))
                return 1
            _event(block_id, "completed_verified", solver_approved=True, receipt_verified=True)
        return _child("_report", binding, digest, None, None, lock, export=True, **child_options)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--previous", required=True, type=Path)
    prepare.add_argument("--preflight-sha256", required=True)
    prepare.add_argument("--declaration", required=True, type=Path)
    prepare.add_argument("--output-root", required=True, type=Path)
    v2 = commands.add_parser("prepare-v2")
    v2.add_argument("--template", required=True, type=Path)
    v2.add_argument("--template-sha256", required=True)
    v2.add_argument("--calibrated-cost", required=True, type=Path)
    v2.add_argument("--reserve", required=True, type=int)
    v2.add_argument("--scope", required=True, choices=["fixed_baseline_comparison", "independent_simulator_cohort"])
    v2.add_argument("--declaration", required=True, type=Path)
    v2.add_argument("--output-root", required=True, type=Path)
    v2.add_argument("--source-revision", required=True)
    v2.add_argument("--simulator-tree", required=True)
    v2.add_argument("--prior-report", type=Path)
    v2.add_argument("--prior-report-sha256")
    for action in ("validate", "run", "_worker", "_verify", "_report"):
        sub = commands.add_parser(action)
        sub.add_argument("--declaration", required=True, type=Path)
        sub.add_argument("--sha256", required=True)
        sub.add_argument("--recovery-approval", type=Path)
        sub.add_argument("--recovery-approval-sha256")
        sub.add_argument("--resource-wait-approval", type=Path)
        sub.add_argument("--resource-wait-approval-sha256")
        if action == "run":
            sub.add_argument("--retry-technical", choices=[f"B{i:02}" for i in range(1, 6)])
        elif action in ("_worker", "_verify"):
            sub.add_argument("--block", required=True)
            sub.add_argument("--attempt", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.action == "prepare":
        digest = prepare_declaration(args.previous, args.preflight_sha256, args.declaration, args.output_root)
        _event(None, "declaration_prepared", sha256=digest, path=str(args.declaration))
        return 0
    if args.action == "prepare-v2":
        digest = prepare_v2_declaration(
            args.template, args.template_sha256, _read_json(args.calibrated_cost), args.reserve, args.scope,
            args.declaration, args.output_root, source_revision=args.source_revision, simulator_tree=args.simulator_tree,
            prior_report=args.prior_report, prior_report_sha256=args.prior_report_sha256)
        _event(None, "declaration_prepared", sha256=digest, path=str(args.declaration))
        return 0
    recovery = approval = None
    if args.recovery_approval is not None or args.recovery_approval_sha256 is not None:
        approval = _approved_recovery(args.recovery_approval, args.recovery_approval_sha256, args.sha256)
        recovery = (args.recovery_approval.resolve(), args.recovery_approval_sha256)
    resource_wait = resource_approval = None
    if args.resource_wait_approval is not None or args.resource_wait_approval_sha256 is not None:
        resource_approval = _approved_resource_wait(args.resource_wait_approval, args.resource_wait_approval_sha256,
                                                   args.sha256, recovery, approval)
        resource_wait = (args.resource_wait_approval.resolve(), args.resource_wait_approval_sha256)
    declaration = _load_run_declaration(args.declaration, args.sha256, approval, resource_approval)
    if args.action == "validate":
        for block in declaration["blocks"]:
            resolve_stage_inputs(block_spec(declaration, block, Path(declaration["output_root"])), "final_runner")
        _event(None, "declaration_verified", blocks=len(declaration["blocks"]), total_itt=50_000)
        return 0
    if args.action == "run":
        return _supervise(declaration, args.declaration, args.sha256, args.retry_technical, recovery, resource_wait)
    # Worker entry points must inherit the supervisor's exclusive lock.
    lock_path = Path(declaration["output_root"]) / ".execution.lock"
    expected = lock_path.stat()
    require(any(Path(f"/proc/self/fd/{fd}").resolve() == lock_path and
                Path(f"/proc/self/fd/{fd}").stat().st_ino == expected.st_ino
                for fd in os.listdir("/proc/self/fd") if int(fd) > 2
                and Path(f"/proc/self/fd/{fd}").exists()), "missing supervisor lock")
    if args.action == "_report":
        _report(declaration, args.sha256)
    else:
        block = next(b for b in declaration["blocks"] if b["block_id"] == args.block)
        require(args.attempt.resolve() in _attempts(Path(declaration["output_root"]), block),
                "attempt outside the declared block")
        if args.action == "_worker":
            import resource
            try:
                _worker(declaration, block, args.attempt)
            finally:
                _publish(args.attempt / "worker-rss.json",
                         {"max_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024})
        else:
            _latest_verified(declaration, block)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
