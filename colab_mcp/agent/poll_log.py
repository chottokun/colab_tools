"""Diff-based polling logger to prevent repetitive status log bloat."""

import datetime
import time
from typing import Callable, Optional, TextIO


class PollDiffLogger:
    """Emit only state transitions, periodic heartbeats, and a final summary line.

    Event kinds:
    - ``CHANGE``: First observed state or any transition from the previous state.
      Resets both the heartbeat poll counter and heartbeat timer.
    - ``HEARTBEAT``: Emitted when the state is unchanged and either
      ``heartbeat_every_polls`` or ``heartbeat_every_sec`` is reached.
    - ``FINAL``: Single summary line emitted by :meth:`close` containing
      total poll count, suppressed duplicate count, and elapsed seconds.

    All internal state mutations happen *after* ``sink.write(...)`` and
    ``sink.flush()`` succeed. If the sink raises ``OSError``, state stays
    unchanged so a subsequent call can retry cleanly.

    In production driver loops, wrap calls so transient log I/O errors do not
    abort monitoring::

        try:
            poll_log.record(state)
        except OSError as exc:
            sys.stderr.write(f"poll log write failed (ignored): {exc}\\n")
    """

    def __init__(
        self,
        sink: TextIO,
        *,
        heartbeat_every_polls: int = 20,
        heartbeat_every_sec: float = 300.0,
        clock: Callable[[], float] = time.monotonic,
        include_wall_clock: bool = False,
        wall_clock: Optional[Callable[[], str]] = None,
    ) -> None:
        self._sink = sink
        self._heartbeat_every_polls = heartbeat_every_polls
        self._heartbeat_every_sec = heartbeat_every_sec
        self._clock = clock
        self._include_wall_clock = include_wall_clock
        self._wall_clock = wall_clock or (
            lambda: datetime.datetime.now(datetime.timezone.utc).strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            )
        )

        self._start_time: float = self._clock()
        self._last_state: Optional[str] = None
        self._last_emit_time: Optional[float] = None
        self._polls_since_emit: int = 0
        self._total_polls: int = 0
        self._suppressed_polls: int = 0
        self._closed: bool = False

    def __enter__(self) -> "PollDiffLogger":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    @property
    def total_polls(self) -> int:
        return self._total_polls

    @property
    def suppressed_polls(self) -> int:
        return self._suppressed_polls

    @property
    def closed(self) -> bool:
        return self._closed

    def _format_prefix(self, now: float) -> str:
        elapsed = max(0.0, now - self._start_time)
        if self._include_wall_clock:
            return f"[+{elapsed:.1f}s {self._wall_clock()}]"
        return f"[+{elapsed:.1f}s]"

    def _emit(self, line: str) -> None:
        self._sink.write(line + "\n")
        self._sink.flush()

    def record(self, state: str) -> Optional[str]:
        """Record one poll observation and return the emitted line, or ``None`` if suppressed."""
        if self._closed:
            return None

        now = self._clock()
        if self._last_state is None or state != self._last_state:
            line = f"{self._format_prefix(now)} CHANGE {state}"
            self._emit(line)
            self._last_state = state
            self._last_emit_time = now
            self._polls_since_emit = 0
            self._total_polls += 1
            return line

        poll_due = (
            self._heartbeat_every_polls > 0
            and (self._polls_since_emit + 1) >= self._heartbeat_every_polls
        )
        time_due = (
            self._heartbeat_every_sec > 0
            and self._last_emit_time is not None
            and (now - self._last_emit_time) >= self._heartbeat_every_sec
        )
        if poll_due or time_due:
            line = (
                f"{self._format_prefix(now)} HEARTBEAT {state} "
                f"(suppressed={self._suppressed_polls})"
            )
            self._emit(line)
            self._last_emit_time = now
            self._polls_since_emit = 0
            self._total_polls += 1
            return line

        self._total_polls += 1
        self._suppressed_polls += 1
        self._polls_since_emit += 1
        return None

    def close(self, final_line: str = "") -> bool:
        """Emit one ``FINAL`` summary line and close. Double ``close()`` is a no-op."""
        if self._closed:
            return False

        now = self._clock()
        elapsed = max(0.0, now - self._start_time)
        summary = (
            f"total_polls={self._total_polls} "
            f"suppressed={self._suppressed_polls} "
            f"elapsed={elapsed:.1f}s"
        )
        if final_line:
            line = f"{self._format_prefix(now)} FINAL {summary} {final_line}"
        else:
            line = f"{self._format_prefix(now)} FINAL {summary}"
        self._emit(line)
        self._closed = True
        return True
