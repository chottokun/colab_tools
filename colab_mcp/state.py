"""Atomic JSON persistence and cross-process circuit-breaker state store."""

import contextlib
import datetime
import json
import math
import os
import sys
import tempfile
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, Optional, Tuple

_fcntl: Any = None
try:
    import fcntl as _fcntl_mod

    _fcntl = _fcntl_mod
except ImportError:
    pass


def _utc_now_iso(epoch: float) -> str:
    return (
        datetime.datetime.fromtimestamp(epoch, tz=datetime.timezone.utc)
        .isoformat()
        .replace("+00:00", "Z")
    )


def _utc_compact_ts(epoch: float) -> str:
    return datetime.datetime.fromtimestamp(
        epoch, tz=datetime.timezone.utc
    ).strftime("%Y%m%dT%H%M%SZ")


def _parse_iso_epoch(value: Optional[str]) -> Optional[float]:
    if not value or not isinstance(value, str):
        return None
    try:
        dt = datetime.datetime.fromisoformat(value.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=datetime.timezone.utc)
        return dt.timestamp()
    except ValueError:
        return None


@contextlib.contextmanager
def file_lock(lock_path: str) -> Iterator[None]:
    """Acquire an exclusive advisory POSIX lock if ``fcntl`` is available."""
    parent = os.path.dirname(os.path.abspath(lock_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(lock_path, "a+", encoding="utf-8") as lock_file:
        if _fcntl is not None:
            _fcntl.flock(lock_file.fileno(), _fcntl.LOCK_EX)
        try:
            yield
        finally:
            if _fcntl is not None:
                _fcntl.flock(lock_file.fileno(), _fcntl.LOCK_UN)


def atomic_write_json(
    path: str,
    payload: Dict[str, Any],
    *,
    mode: int = 0o600,
) -> None:
    """Write JSON atomically via temp file + fsync + ``os.replace``."""
    abs_path = os.path.abspath(os.path.expanduser(path))
    parent = os.path.dirname(abs_path) or "."
    basename = os.path.basename(abs_path) or "state"
    os.makedirs(parent, exist_ok=True)

    encoded = json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    tmp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=parent,
            prefix=f".{basename}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = tmp_file.name
            tmp_file.write(encoded)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        try:
            os.chmod(tmp_path, mode)
        except OSError:
            pass
        os.replace(tmp_path, abs_path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


@dataclass(frozen=True)
class CircuitBreakerState:
    """Serializable state snapshot for the cross-process circuit breaker."""

    circuit_open: bool = False
    reason: Optional[str] = None
    consecutive_503: int = 0
    opened_at: Optional[str] = None
    cooldown_until: Optional[str] = None
    updated_at: Optional[str] = None
    manual_reset_required: bool = False
    schema_version: int = 1

    def to_dict(self) -> Dict[str, Any]:
        return {
            "circuit_open": self.circuit_open,
            "reason": self.reason,
            "consecutive_503": self.consecutive_503,
            "opened_at": self.opened_at,
            "cooldown_until": self.cooldown_until,
            "updated_at": self.updated_at,
            "manual_reset_required": self.manual_reset_required,
            "schema_version": self.schema_version,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CircuitBreakerState":
        raw_503 = data.get("consecutive_503", 0)
        consecutive_503 = (
            max(0, raw_503)
            if isinstance(raw_503, int) and not isinstance(raw_503, bool)
            else 0
        )
        raw_reason = data.get("reason")
        raw_opened = data.get("opened_at")
        raw_cooldown = data.get("cooldown_until")
        raw_updated = data.get("updated_at")
        raw_schema = data.get("schema_version", 1)
        return cls(
            circuit_open=bool(data.get("circuit_open", False)),
            reason=raw_reason if isinstance(raw_reason, str) else None,
            consecutive_503=consecutive_503,
            opened_at=raw_opened if isinstance(raw_opened, str) else None,
            cooldown_until=raw_cooldown if isinstance(raw_cooldown, str) else None,
            updated_at=raw_updated if isinstance(raw_updated, str) else None,
            manual_reset_required=bool(data.get("manual_reset_required", False)),
            schema_version=(
                raw_schema
                if isinstance(raw_schema, int) and not isinstance(raw_schema, bool)
                else 1
            ),
        )


class CircuitBreakerStore:
    """File-backed, lock-guarded circuit breaker shared across processes."""

    def __init__(
        self,
        path: str,
        *,
        cooldown_seconds: Optional[float] = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if cooldown_seconds is not None:
            if isinstance(cooldown_seconds, bool):
                raise ValueError("cooldown_seconds must be a finite number >= 0")
            parsed = float(cooldown_seconds)
            if not math.isfinite(parsed) or parsed < 0:
                raise ValueError("cooldown_seconds must be a finite number >= 0")
            self.cooldown_seconds: Optional[float] = parsed
        else:
            self.cooldown_seconds = None
        self.path: str = os.path.expanduser(path)
        self._lock_path: str = f"{self.path}.lock"
        self._clock: Callable[[], float] = clock

    def _quarantine_corrupt_unlocked(self) -> Optional[str]:
        """Move a corrupt state file to ``<path>.corrupt.<UTC_TS>`` for forensics."""
        base_dst = f"{self.path}.corrupt.{_utc_compact_ts(self._clock())}"
        dst = base_dst
        suffix = 1
        while os.path.exists(dst):
            dst = f"{base_dst}.{suffix}"
            suffix += 1
        try:
            os.replace(self.path, dst)
            return dst
        except OSError:
            return None

    def _load_unlocked(self) -> Tuple[CircuitBreakerState, bool]:
        """Load state and return ``(state, expired_now)`` without acquiring lock."""
        if not os.path.isfile(self.path):
            return CircuitBreakerState(), False
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except OSError as exc:
            sys.stderr.write(
                f"[CircuitBreakerStore] WARNING: Failed to load state file {self.path}: {exc}\n"
            )
            sys.stderr.flush()
            return CircuitBreakerState(), False
        except (ValueError, TypeError) as exc:
            quarantined = self._quarantine_corrupt_unlocked()
            suffix = f" (quarantined to {quarantined})" if quarantined else ""
            sys.stderr.write(
                f"[CircuitBreakerStore] WARNING: Failed to load state file {self.path}: {exc}{suffix}\n"
            )
            sys.stderr.flush()
            return CircuitBreakerState(), False
        if not isinstance(data, dict):
            quarantined = self._quarantine_corrupt_unlocked()
            suffix = f" (quarantined to {quarantined})" if quarantined else ""
            sys.stderr.write(
                f"[CircuitBreakerStore] WARNING: Invalid state payload in {self.path}{suffix}; treating as closed.\n"
            )
            sys.stderr.flush()
            return CircuitBreakerState(), False

        state = CircuitBreakerState.from_dict(data)
        if (
            state.circuit_open
            and not state.manual_reset_required
            and state.cooldown_until
        ):
            cooldown_epoch = _parse_iso_epoch(state.cooldown_until)
            if cooldown_epoch is not None and self._clock() >= cooldown_epoch:
                return CircuitBreakerState(updated_at=state.updated_at), True
        return state, False

    def load(self) -> CircuitBreakerState:
        """Load current state, honoring automatic cooldown expiration if applicable."""
        with file_lock(self._lock_path):
            state, _ = self._load_unlocked()
            return state

    def is_open(self) -> Tuple[bool, Optional[str]]:
        """Return ``(circuit_open, reason)`` from persistent state."""
        state = self.load()
        return state.circuit_open, state.reason

    def record_503(
        self,
        reason: str,
        *,
        max_consecutive_503: int,
    ) -> CircuitBreakerState:
        """Increment persisted consecutive HTTP 503 count and trip if threshold reached."""
        with file_lock(self._lock_path):
            current, _ = self._load_unlocked()
            now = self._clock()
            now_iso = _utc_now_iso(now)
            count = current.consecutive_503 + 1

            should_trip = max_consecutive_503 > 0 and count >= max_consecutive_503
            if current.circuit_open or should_trip:
                manual_reset = (
                    current.manual_reset_required
                    if current.circuit_open
                    else (self.cooldown_seconds is None)
                )
                cooldown_until = (
                    None
                    if manual_reset or self.cooldown_seconds is None
                    else _utc_now_iso(now + self.cooldown_seconds)
                )
                new_state = CircuitBreakerState(
                    circuit_open=True,
                    reason=current.reason if current.circuit_open else reason,
                    consecutive_503=count,
                    opened_at=current.opened_at or now_iso,
                    cooldown_until=current.cooldown_until if current.circuit_open else cooldown_until,
                    updated_at=now_iso,
                    manual_reset_required=manual_reset,
                )
            else:
                new_state = CircuitBreakerState(
                    circuit_open=False,
                    reason=None,
                    consecutive_503=count,
                    opened_at=None,
                    cooldown_until=None,
                    updated_at=now_iso,
                    manual_reset_required=False,
                )
            atomic_write_json(self.path, new_state.to_dict())
            return new_state

    def trip(
        self,
        reason: str,
        *,
        manual_reset_required: bool = True,
        consecutive_503: Optional[int] = None,
    ) -> CircuitBreakerState:
        """Open the circuit breaker and persist state atomically."""
        with file_lock(self._lock_path):
            current, _ = self._load_unlocked()
            now = self._clock()
            now_iso = _utc_now_iso(now)
            cooldown_until = (
                None
                if manual_reset_required or self.cooldown_seconds is None
                else _utc_now_iso(now + self.cooldown_seconds)
            )
            count = (
                max(current.consecutive_503, consecutive_503)
                if consecutive_503 is not None
                else current.consecutive_503
            )
            new_state = CircuitBreakerState(
                circuit_open=True,
                reason=reason,
                consecutive_503=count,
                opened_at=now_iso,
                cooldown_until=cooldown_until,
                updated_at=now_iso,
                manual_reset_required=manual_reset_required,
            )
            atomic_write_json(self.path, new_state.to_dict())
            return new_state

    def record_success(self) -> CircuitBreakerState:
        """Reset persisted consecutive HTTP 503 count after a successful provision."""
        with file_lock(self._lock_path):
            if not os.path.isfile(self.path):
                return CircuitBreakerState()
            current, expired = self._load_unlocked()
            if current.consecutive_503 == 0 and not expired:
                return current
            now_iso = _utc_now_iso(self._clock())
            new_state = CircuitBreakerState(
                circuit_open=current.circuit_open,
                reason=current.reason,
                consecutive_503=0,
                opened_at=current.opened_at,
                cooldown_until=current.cooldown_until,
                updated_at=now_iso,
                manual_reset_required=current.manual_reset_required,
            )
            atomic_write_json(self.path, new_state.to_dict())
            return new_state

    def reset(self) -> CircuitBreakerState:
        """Explicitly clear the circuit breaker and persist the closed state."""
        with file_lock(self._lock_path):
            now_iso = _utc_now_iso(self._clock())
            new_state = CircuitBreakerState(updated_at=now_iso)
            atomic_write_json(self.path, new_state.to_dict())
            return new_state
