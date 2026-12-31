"""Detached job execution with an explicit state machine and atomic JSON status persistence."""

import base64
import datetime
import json
import os
import sys
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, FrozenSet, Optional, Sequence

from ..state import atomic_write_json, file_lock
from .poll_log import PollDiffLogger
from .runner import ColabAgentHarness

_LAUNCH_PREFIX = "__COLAB_JOB_LAUNCH__:"
_STATUS_PREFIX = "__COLAB_JOB_STATUS__:"
_LOGS_PREFIX = "__COLAB_JOB_LOGS__:"
_CANCEL_PREFIX = "__COLAB_JOB_CANCEL__:"


def _utc_now_iso() -> str:
    return (
        datetime.datetime.now(datetime.timezone.utc)
        .isoformat()
        .replace("+00:00", "Z")
    )


class JobState(str, Enum):
    """Explicit lifecycle states for a detached Colab job."""

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    UNKNOWN = "UNKNOWN"
    CANCELLED = "CANCELLED"


TERMINAL_JOB_STATES: FrozenSet[JobState] = frozenset(
    {JobState.SUCCEEDED, JobState.FAILED, JobState.CANCELLED}
)

VALID_JOB_TRANSITIONS: Dict[JobState, FrozenSet[JobState]] = {
    JobState.PENDING: frozenset(
        {JobState.RUNNING, JobState.FAILED, JobState.UNKNOWN, JobState.CANCELLED}
    ),
    JobState.RUNNING: frozenset(
        {JobState.SUCCEEDED, JobState.FAILED, JobState.UNKNOWN, JobState.CANCELLED}
    ),
    JobState.UNKNOWN: frozenset(
        {JobState.RUNNING, JobState.SUCCEEDED, JobState.FAILED, JobState.CANCELLED}
    ),
    JobState.SUCCEEDED: frozenset(),
    JobState.FAILED: frozenset(),
    JobState.CANCELLED: frozenset(),
}


class InvalidJobTransitionError(ValueError):
    """Raised when attempting a disallowed ``JobState`` transition."""

    def __init__(self, from_state: JobState, to_state: JobState) -> None:
        super().__init__(
            f"Invalid job state transition: {from_state.value} -> {to_state.value}"
        )
        self.from_state: JobState = from_state
        self.to_state: JobState = to_state


def can_transition(
    from_state: JobState,
    to_state: JobState,
    *,
    allow_noop: bool = True,
) -> bool:
    """Return True if transitioning from ``from_state`` to ``to_state`` is allowed."""
    if from_state == to_state:
        return allow_noop
    return to_state in VALID_JOB_TRANSITIONS.get(from_state, frozenset())


def validate_transition(
    from_state: JobState,
    to_state: JobState,
    *,
    allow_noop: bool = True,
) -> None:
    """Raise :class:`InvalidJobTransitionError` if the transition is disallowed."""
    if not can_transition(from_state, to_state, allow_noop=allow_noop):
        raise InvalidJobTransitionError(from_state, to_state)


@dataclass
class JobRecord:
    """Persistent status record describing a detached Colab job."""

    job_id: str
    state: JobState
    runtime: Optional[str] = None
    session: Optional[str] = None
    remote_dir: str = ""
    pid: Optional[int] = None
    exit_code: Optional[int] = None
    created_at: str = ""
    updated_at: str = ""
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    error: Optional[str] = None
    log_offset: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)
    schema_version: int = 1

    def to_dict(self) -> Dict[str, Any]:
        return {
            "job_id": self.job_id,
            "state": self.state.value,
            "runtime": self.runtime,
            "session": self.session,
            "remote_dir": self.remote_dir,
            "pid": self.pid,
            "exit_code": self.exit_code,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "error": self.error,
            "log_offset": self.log_offset,
            "metadata": dict(self.metadata),
            "schema_version": self.schema_version,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "JobRecord":
        raw_state = data.get("state", JobState.UNKNOWN.value)
        state = (
            raw_state
            if isinstance(raw_state, JobState)
            else JobState(str(raw_state))
        )
        raw_pid = data.get("pid")
        pid = raw_pid if isinstance(raw_pid, int) and not isinstance(raw_pid, bool) else None
        raw_exit = data.get("exit_code")
        exit_code = (
            raw_exit
            if isinstance(raw_exit, int) and not isinstance(raw_exit, bool)
            else None
        )
        raw_offset = data.get("log_offset", 0)
        log_offset = (
            max(0, raw_offset)
            if isinstance(raw_offset, int) and not isinstance(raw_offset, bool)
            else 0
        )
        raw_meta = data.get("metadata")
        metadata = dict(raw_meta) if isinstance(raw_meta, dict) else {}
        raw_schema = data.get("schema_version", 1)
        return cls(
            job_id=str(data.get("job_id", "")),
            state=state,
            runtime=data.get("runtime") if isinstance(data.get("runtime"), str) else None,
            session=data.get("session") if isinstance(data.get("session"), str) else None,
            remote_dir=str(data.get("remote_dir", "")),
            pid=pid,
            exit_code=exit_code,
            created_at=str(data.get("created_at", "")),
            updated_at=str(data.get("updated_at", "")),
            started_at=(
                data.get("started_at")
                if isinstance(data.get("started_at"), str)
                else None
            ),
            finished_at=(
                data.get("finished_at")
                if isinstance(data.get("finished_at"), str)
                else None
            ),
            error=data.get("error") if isinstance(data.get("error"), str) else None,
            log_offset=log_offset,
            metadata=metadata,
            schema_version=(
                raw_schema
                if isinstance(raw_schema, int) and not isinstance(raw_schema, bool)
                else 1
            ),
        )


class JobStatusStore:
    """Atomic, lock-guarded JSON store for a single detached job record."""

    def __init__(self, status_path: str) -> None:
        self.status_path: str = os.path.expanduser(status_path)
        self._lock_path: str = f"{self.status_path}.lock"

    def load(self) -> Optional[JobRecord]:
        """Load persisted job record, or return ``None`` if absent."""
        with file_lock(self._lock_path):
            return self._load_unlocked()

    def _load_unlocked(self) -> Optional[JobRecord]:
        if not os.path.isfile(self.status_path):
            return None
        with open(self.status_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError(f"Invalid job status JSON in {self.status_path}")
        return JobRecord.from_dict(data)

    def save(self, record: JobRecord) -> JobRecord:
        """Persist ``record`` atomically (temp file + fsync + ``os.replace``)."""
        with file_lock(self._lock_path):
            atomic_write_json(self.status_path, record.to_dict())
            return record

    def transition(
        self,
        to_state: JobState,
        *,
        runtime: Optional[str] = None,
        session: Optional[str] = None,
        pid: Optional[int] = None,
        exit_code: Optional[int] = None,
        error: Optional[str] = None,
        clear_error: bool = False,
        log_offset: Optional[int] = None,
        metadata_updates: Optional[Dict[str, Any]] = None,
        allow_noop: bool = True,
    ) -> JobRecord:
        """Validate a state transition and persist the updated record atomically."""
        with file_lock(self._lock_path):
            current = self._load_unlocked()
            if current is None:
                raise FileNotFoundError(
                    f"No job status record found at {self.status_path}"
                )
            validate_transition(current.state, to_state, allow_noop=allow_noop)
            now_iso = _utc_now_iso()
            current.state = to_state
            current.updated_at = now_iso
            if runtime is not None:
                current.runtime = runtime
            if session is not None:
                current.session = session
            if pid is not None:
                current.pid = pid
            if exit_code is not None:
                current.exit_code = exit_code
            if clear_error:
                current.error = None
            elif error is not None:
                current.error = error
            if log_offset is not None:
                current.log_offset = max(0, log_offset)
            if metadata_updates:
                current.metadata.update(metadata_updates)
            if to_state == JobState.RUNNING and current.started_at is None:
                current.started_at = now_iso
            if to_state in TERMINAL_JOB_STATES and current.finished_at is None:
                current.finished_at = now_iso
            atomic_write_json(self.status_path, current.to_dict())
            return current


def _extract_prefixed_json(output: str, prefix: str) -> Optional[Dict[str, Any]]:
    for line in reversed(output.splitlines()):
        if line.startswith(prefix):
            try:
                parsed = json.loads(line[len(prefix) :])
            except ValueError:
                return None
            if isinstance(parsed, dict):
                return parsed
            return None
    return None


def _safe_poll_log_record(poll_logger: Optional[PollDiffLogger], state: str) -> None:
    if poll_logger is None:
        return
    try:
        poll_logger.record(state)
    except OSError as exc:
        sys.stderr.write(f"[DetachedJobRunner] poll log write failed (ignored): {exc}\n")
        sys.stderr.flush()


def _safe_poll_log_close(poll_logger: Optional[PollDiffLogger], final_line: str) -> None:
    if poll_logger is None:
        return
    try:
        poll_logger.close(final_line)
    except OSError as exc:
        sys.stderr.write(f"[DetachedJobRunner] poll log close failed (ignored): {exc}\n")
        sys.stderr.flush()


class DetachedJobRunner:
    """Launch, poll, wait for, fetch logs from, and cancel detached Colab jobs."""

    def __init__(
        self,
        harness: ColabAgentHarness,
        status_path: str,
        *,
        job_id: Optional[str] = None,
        remote_base_dir: str = "/content/.colab_jobs",
    ) -> None:
        self.harness = harness
        self.store = JobStatusStore(status_path)
        self.job_id = job_id or f"job-{uuid.uuid4().hex[:12]}"
        self.remote_base_dir = remote_base_dir.rstrip("/")

    @property
    def status_path(self) -> str:
        return self.store.status_path

    def _build_launch_code(self, remote_dir: str, user_code: str) -> str:
        encoded_code = base64.b64encode(user_code.encode("utf-8")).decode("ascii")
        runner_script = (
            "import os, sys, runpy, traceback\n"
            f"job_dir = {remote_dir!r}\n"
            "exit_path = os.path.join(job_dir, 'exit_code.txt')\n"
            "tmp_exit = exit_path + '.tmp'\n"
            "script_path = os.path.join(job_dir, 'job_script.py')\n"
            "code = 0\n"
            "try:\n"
            "    runpy.run_path(script_path, run_name='__main__')\n"
            "except SystemExit as exc:\n"
            "    if isinstance(exc.code, int):\n"
            "        code = exc.code\n"
            "    elif exc.code is None:\n"
            "        code = 0\n"
            "    else:\n"
            "        sys.stderr.write(str(exc.code) + '\\n')\n"
            "        code = 1\n"
            "except BaseException:\n"
            "    traceback.print_exc()\n"
            "    code = 1\n"
            "finally:\n"
            "    with open(tmp_exit, 'w', encoding='utf-8') as f:\n"
            "        f.write(str(int(code)))\n"
            "        f.flush()\n"
            "        os.fsync(f.fileno())\n"
            "    os.replace(tmp_exit, exit_path)\n"
        )
        encoded_runner = base64.b64encode(runner_script.encode("utf-8")).decode("ascii")
        return (
            "def __colab_job_launch():\n"
            "    import base64, json, os, subprocess, sys\n"
            f"    job_dir = {remote_dir!r}\n"
            "    os.makedirs(job_dir, exist_ok=True)\n"
            "    script_path = os.path.join(job_dir, 'job_script.py')\n"
            "    wrapper_path = os.path.join(job_dir, 'job_wrapper.py')\n"
            "    log_path = os.path.join(job_dir, 'output.log')\n"
            "    pid_path = os.path.join(job_dir, 'pid.txt')\n"
            f"    with open(script_path, 'wb') as f:\n"
            f"        f.write(base64.b64decode({encoded_code!r}))\n"
            f"    with open(wrapper_path, 'wb') as f:\n"
            f"        f.write(base64.b64decode({encoded_runner!r}))\n"
            "    log_file = open(log_path, 'ab')\n"
            "    proc = subprocess.Popen(\n"
            "        [sys.executable, '-u', wrapper_path],\n"
            "        stdout=log_file,\n"
            "        stderr=subprocess.STDOUT,\n"
            "        stdin=subprocess.DEVNULL,\n"
            "        start_new_session=True,\n"
            "        close_fds=True,\n"
            "    )\n"
            "    log_file.close()\n"
            "    with open(pid_path, 'w', encoding='utf-8') as f:\n"
            "        f.write(str(proc.pid))\n"
            f"    print({(_LAUNCH_PREFIX)!r} + json.dumps({{'pid': proc.pid, 'remote_dir': job_dir}}))\n"
            "__colab_job_launch()\n"
            "del __colab_job_launch\n"
        )

    @staticmethod
    def _build_probe_code(remote_dir: str, pid: Optional[int]) -> str:
        return (
            "def __colab_job_probe():\n"
            "    import json, os\n"
            f"    job_dir = {remote_dir!r}\n"
            f"    pid = {pid!r}\n"
            "    exit_path = os.path.join(job_dir, 'exit_code.txt')\n"
            "    pid_path = os.path.join(job_dir, 'pid.txt')\n"
            "    log_path = os.path.join(job_dir, 'output.log')\n"
            "    if pid is None and os.path.isfile(pid_path):\n"
            "        try:\n"
            "            with open(pid_path, 'r', encoding='utf-8') as f:\n"
            "                pid = int(f.read().strip())\n"
            "        except (OSError, ValueError):\n"
            "            pid = None\n"
            "    exit_code = None\n"
            "    if os.path.isfile(exit_path):\n"
            "        try:\n"
            "            with open(exit_path, 'r', encoding='utf-8') as f:\n"
            "                exit_code = int(f.read().strip())\n"
            "        except (OSError, ValueError):\n"
            "            exit_code = None\n"
            "    alive = False\n"
            "    if exit_code is None and pid is not None:\n"
            "        try:\n"
            "            os.kill(pid, 0)\n"
            "            alive = True\n"
            "        except ProcessLookupError:\n"
            "            alive = False\n"
            "        except PermissionError:\n"
            "            alive = True\n"
            "    log_bytes = os.path.getsize(log_path) if os.path.isfile(log_path) else 0\n"
            f"    print({(_STATUS_PREFIX)!r} + json.dumps({{'pid': pid, 'alive': alive, 'exit_code': exit_code, 'log_bytes': log_bytes}}))\n"
            "__colab_job_probe()\n"
            "del __colab_job_probe\n"
        )

    @staticmethod
    def _build_logs_code(remote_dir: str, offset: int, max_bytes: int) -> str:
        return (
            "def __colab_job_logs():\n"
            "    import base64, json, os\n"
            f"    log_path = os.path.join({remote_dir!r}, 'output.log')\n"
            f"    offset = max(0, {int(offset)!r})\n"
            f"    max_bytes = max(1, {int(max_bytes)!r})\n"
            "    if not os.path.isfile(log_path):\n"
            f"        print({(_LOGS_PREFIX)!r} + json.dumps({{'data_b64': '', 'offset': offset, 'next_offset': offset, 'total_bytes': 0, 'eof': True}}))\n"
            "        return\n"
            "    total_bytes = os.path.getsize(log_path)\n"
            "    read_from = min(offset, total_bytes)\n"
            "    with open(log_path, 'rb') as f:\n"
            "        f.seek(read_from)\n"
            "        chunk = f.read(max_bytes)\n"
            "    next_offset = read_from + len(chunk)\n"
            "    b64 = base64.b64encode(chunk).decode('ascii')\n"
            f"    print({(_LOGS_PREFIX)!r} + json.dumps({{'data_b64': b64, 'offset': read_from, 'next_offset': next_offset, 'total_bytes': total_bytes, 'eof': next_offset >= total_bytes}}))\n"
            "__colab_job_logs()\n"
            "del __colab_job_logs\n"
        )

    @staticmethod
    def _build_cancel_code(remote_dir: str, pid: Optional[int]) -> str:
        return (
            "def __colab_job_cancel():\n"
            "    import json, os, signal\n"
            f"    job_dir = {remote_dir!r}\n"
            f"    pid = {pid!r}\n"
            "    pid_path = os.path.join(job_dir, 'pid.txt')\n"
            "    if pid is None and os.path.isfile(pid_path):\n"
            "        try:\n"
            "            with open(pid_path, 'r', encoding='utf-8') as f:\n"
            "                pid = int(f.read().strip())\n"
            "        except (OSError, ValueError):\n"
            "            pid = None\n"
            "    signaled = False\n"
            "    if pid is not None:\n"
            "        try:\n"
            "            os.kill(pid, signal.SIGTERM)\n"
            "            signaled = True\n"
            "        except OSError:\n"
            "            signaled = False\n"
            f"    print({(_CANCEL_PREFIX)!r} + json.dumps({{'pid': pid, 'signaled': signaled}}))\n"
            "__colab_job_cancel()\n"
            "del __colab_job_cancel\n"
        )

    def launch(
        self,
        code: str,
        *,
        accelerator: Optional[str] = None,
        shape: str = "SHAPE_STANDARD",
        accelerators: Optional[Sequence[str]] = None,
        min_vram_gb: Optional[float] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> JobRecord:
        """Persist ``PENDING``, launch detached code on Colab, and update status atomically."""
        if (
            accelerator is not None
            or accelerators is not None
            or min_vram_gb is not None
            or not self.harness.active_runtime
        ):
            self.harness.ensure_runtime(
                accelerator=accelerator,
                shape=shape,
                accelerators=accelerators,
                min_vram_gb=min_vram_gb,
            )
        session = self.harness.ensure_session()
        now_iso = _utc_now_iso()
        remote_dir = f"{self.remote_base_dir}/{self.job_id}"
        record = JobRecord(
            job_id=self.job_id,
            state=JobState.PENDING,
            runtime=self.harness.active_runtime,
            session=session,
            remote_dir=remote_dir,
            created_at=now_iso,
            updated_at=now_iso,
            metadata=dict(metadata) if metadata else {},
        )
        self.store.save(record)

        exec_res = self.harness.execute(
            self._build_launch_code(remote_dir, code),
            idempotent=False,
        )
        status = exec_res.get("status")
        output = exec_res.get("stdout") or exec_res.get("output") or ""
        payload = _extract_prefixed_json(output, _LAUNCH_PREFIX) if status == "SUCCESS" else None

        if status == "SUCCESS" and payload is not None and isinstance(payload.get("pid"), int):
            return self.store.transition(
                JobState.RUNNING,
                pid=payload["pid"],
                clear_error=True,
            )
        if status == "UNKNOWN":
            err_msg = str(exec_res.get("error") or "Launch response ambiguous; poll to reconcile")
            return self.store.transition(JobState.UNKNOWN, error=err_msg)
        err_msg = str(
            exec_res.get("error")
            or f"Detached job launch failed or produced unexpected output: {output[:200]}"
        )
        return self.store.transition(JobState.FAILED, error=err_msg)

    def poll(self, *, poll_logger: Optional[PollDiffLogger] = None) -> JobRecord:
        """Probe remote job state and reconcile the persisted status record."""
        record = self.store.load()
        if record is None:
            raise FileNotFoundError(
                f"No persisted job status record found at {self.status_path}"
            )
        if record.state in TERMINAL_JOB_STATES:
            _safe_poll_log_record(
                poll_logger, f"{record.state.value} exit_code={record.exit_code}"
            )
            return record

        if record.runtime and not self.harness.active_runtime:
            self.harness.active_runtime = record.runtime
        if record.session and not self.harness.active_session:
            self.harness.active_session = record.session

        exec_res = self.harness.execute(
            self._build_probe_code(record.remote_dir, record.pid),
            idempotent=True,
        )
        if exec_res.get("status") != "SUCCESS":
            err_msg = str(exec_res.get("error") or "Probe execution failed")
            updated = self.store.transition(JobState.UNKNOWN, error=err_msg)
            _safe_poll_log_record(poll_logger, f"{updated.state.value} probe_error")
            return updated

        output = exec_res.get("stdout") or exec_res.get("output") or ""
        payload = _extract_prefixed_json(output, _STATUS_PREFIX)
        if payload is None:
            updated = self.store.transition(
                JobState.UNKNOWN,
                error=f"Unable to parse job status probe output: {output[:200]}",
            )
            _safe_poll_log_record(poll_logger, f"{updated.state.value} parse_error")
            return updated

        raw_pid = payload.get("pid")
        pid = raw_pid if isinstance(raw_pid, int) and not isinstance(raw_pid, bool) else None
        raw_exit = payload.get("exit_code")
        exit_code = (
            raw_exit
            if isinstance(raw_exit, int) and not isinstance(raw_exit, bool)
            else None
        )
        alive = bool(payload.get("alive", False))
        log_bytes = payload.get("log_bytes", 0)

        if exit_code is not None:
            target = JobState.SUCCEEDED if exit_code == 0 else JobState.FAILED
            updated = self.store.transition(
                target,
                pid=pid,
                exit_code=exit_code,
                clear_error=(exit_code == 0),
                error=None if exit_code == 0 else f"Job exited with code {exit_code}",
            )
            _safe_poll_log_record(
                poll_logger, f"{updated.state.value} exit_code={exit_code}"
            )
            return updated

        if alive:
            updated = self.store.transition(
                JobState.RUNNING,
                pid=pid,
                clear_error=True,
            )
            _safe_poll_log_record(
                poll_logger, f"{updated.state.value} log_bytes={log_bytes}"
            )
            return updated

        updated = self.store.transition(
            JobState.UNKNOWN,
            pid=pid,
            error="Detached process is no longer running and exit code is missing",
        )
        _safe_poll_log_record(poll_logger, f"{updated.state.value} missing_exit_code")
        return updated

    def wait(
        self,
        *,
        poll_interval: float = 5.0,
        timeout: Optional[float] = None,
        max_unknown_polls: int = 3,
        poll_logger: Optional[PollDiffLogger] = None,
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> JobRecord:
        """Poll until terminal state, timeout, or consecutive ``UNKNOWN`` limit."""
        deadline = (clock() + timeout) if timeout is not None else None
        consecutive_unknown = 0
        record = self.poll(poll_logger=poll_logger)

        while record.state not in TERMINAL_JOB_STATES:
            if record.state == JobState.UNKNOWN:
                consecutive_unknown += 1
                if max_unknown_polls > 0 and consecutive_unknown >= max_unknown_polls:
                    _safe_poll_log_close(
                        poll_logger,
                        f"stopped=max_unknown_polls({consecutive_unknown}) state={record.state.value}",
                    )
                    return record
            else:
                consecutive_unknown = 0

            if deadline is not None and clock() >= deadline:
                _safe_poll_log_close(
                    poll_logger, f"stopped=timeout state={record.state.value}"
                )
                return record

            if poll_interval > 0:
                sleep_fn(poll_interval)
            record = self.poll(poll_logger=poll_logger)

        _safe_poll_log_close(
            poll_logger, f"state={record.state.value} exit_code={record.exit_code}"
        )
        return record

    def fetch_logs(
        self,
        *,
        offset: Optional[int] = None,
        max_bytes: int = 65536,
    ) -> Dict[str, Any]:
        """Fetch incremental log bytes from remote ``output.log`` and advance ``log_offset``."""
        record = self.store.load()
        if record is None:
            raise FileNotFoundError(
                f"No persisted job status record found at {self.status_path}"
            )
        if record.runtime and not self.harness.active_runtime:
            self.harness.active_runtime = record.runtime
        if record.session and not self.harness.active_session:
            self.harness.active_session = record.session

        start_offset = record.log_offset if offset is None else max(0, int(offset))
        exec_res = self.harness.execute(
            self._build_logs_code(record.remote_dir, start_offset, max_bytes),
            idempotent=True,
        )
        if exec_res.get("status") != "SUCCESS":
            raise RuntimeError(
                f"Failed to fetch job logs for {record.job_id}: {exec_res.get('error') or exec_res}"
            )
        output = exec_res.get("stdout") or exec_res.get("output") or ""
        payload = _extract_prefixed_json(output, _LOGS_PREFIX)
        if payload is None:
            raise RuntimeError(
                f"Unable to parse job log output for {record.job_id}: {output[:200]}"
            )
        raw_chunk = base64.b64decode(str(payload.get("data_b64", "")))
        text = raw_chunk.decode("utf-8", errors="replace")
        next_offset = int(payload.get("next_offset", start_offset))
        if next_offset > record.log_offset:
            self.store.transition(record.state, log_offset=next_offset)
        return {
            "content": text,
            "offset": int(payload.get("offset", start_offset)),
            "next_offset": next_offset,
            "total_bytes": int(payload.get("total_bytes", next_offset)),
            "eof": bool(payload.get("eof", True)),
        }

    def cancel(self) -> JobRecord:
        """Send SIGTERM to the detached process (if non-terminal) and mark ``CANCELLED``."""
        record = self.store.load()
        if record is None:
            raise FileNotFoundError(
                f"No persisted job status record found at {self.status_path}"
            )
        if record.state in TERMINAL_JOB_STATES:
            return record

        if record.runtime and not self.harness.active_runtime:
            self.harness.active_runtime = record.runtime
        if record.session and not self.harness.active_session:
            self.harness.active_session = record.session

        exec_res = self.harness.execute(
            self._build_cancel_code(record.remote_dir, record.pid),
            idempotent=True,
        )
        note = (
            None
            if exec_res.get("status") == "SUCCESS"
            else f"Cancelled locally; remote signal error: {exec_res.get('error')}"
        )
        return self.store.transition(
            JobState.CANCELLED,
            error=note,
            clear_error=(note is None),
        )
