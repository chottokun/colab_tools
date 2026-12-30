"""Unit tests for PollDiffLogger."""

import io
import unittest

from colab_mcp.agent.poll_log import PollDiffLogger


class _FakeClock:
    def __init__(self, start: float = 100.0):
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _FailingSink:
    """Text sink that can fail on write() or flush() to verify atomic state updates."""

    def __init__(self):
        self.lines = []
        self.fail_on_write = False
        self.fail_on_flush = False
        self.flush_calls = 0

    def write(self, data: str) -> int:
        if self.fail_on_write:
            raise OSError("disk full on write")
        self.lines.append(data)
        return len(data)

    def flush(self) -> None:
        self.flush_calls += 1
        if self.fail_on_flush:
            raise OSError("io error on flush")


class TestPollDiffLogger(unittest.TestCase):

    def test_change_suppress_and_final_double_close_noop(self):
        sink = io.StringIO()
        clock = _FakeClock(start=10.0)
        logger = PollDiffLogger(
            sink, heartbeat_every_polls=20, heartbeat_every_sec=300.0, clock=clock
        )

        line1 = logger.record("RUNNING step=1")
        self.assertEqual(line1, "[+0.0s] CHANGE RUNNING step=1")

        clock.advance(5.0)
        self.assertIsNone(logger.record("RUNNING step=1"))
        clock.advance(5.0)
        self.assertIsNone(logger.record("RUNNING step=1"))

        clock.advance(2.5)
        line2 = logger.record("RUNNING step=2")
        self.assertEqual(line2, "[+12.5s] CHANGE RUNNING step=2")

        clock.advance(7.5)
        self.assertTrue(logger.close("COMPLETED"))
        self.assertTrue(logger.closed)
        # Double close is a strict no-op
        self.assertFalse(logger.close("IGNORED"))
        self.assertIsNone(logger.record("RUNNING step=3"))

        lines = sink.getvalue().splitlines()
        self.assertEqual(len(lines), 3)
        self.assertIn("CHANGE RUNNING step=1", lines[0])
        self.assertIn("CHANGE RUNNING step=2", lines[1])
        self.assertEqual(
            lines[2], "[+20.0s] FINAL total_polls=4 suppressed=2 elapsed=20.0s COMPLETED"
        )

    def test_heartbeat_by_polls_and_time_and_reset_on_change(self):
        sink = io.StringIO()
        clock = _FakeClock(start=0.0)
        logger = PollDiffLogger(
            sink, heartbeat_every_polls=3, heartbeat_every_sec=60.0, clock=clock
        )

        # Poll 1: CHANGE
        self.assertIn("CHANGE S1", logger.record("S1"))
        # Poll 2, 3: suppressed
        clock.advance(10.0)
        self.assertIsNone(logger.record("S1"))
        clock.advance(10.0)
        self.assertIsNone(logger.record("S1"))
        # Poll 4: poll-count heartbeat (3rd poll since last emit)
        clock.advance(10.0)
        hb1 = logger.record("S1")
        self.assertEqual(hb1, "[+30.0s] HEARTBEAT S1 (suppressed=2)")

        # Poll 5: suppressed, then state change resets both poll counter and timer
        clock.advance(50.0)
        self.assertIsNone(logger.record("S1"))
        clock.advance(5.0)
        self.assertEqual(logger.record("S2"), "[+85.0s] CHANGE S2")

        # 55s elapsed since S2 CHANGE (< 60s) -> still suppressed
        clock.advance(55.0)
        self.assertIsNone(logger.record("S2"))
        # 60s elapsed since S2 CHANGE -> time-based HEARTBEAT
        clock.advance(5.0)
        self.assertEqual(logger.record("S2"), "[+145.0s] HEARTBEAT S2 (suppressed=4)")

    def test_include_wall_clock(self):
        sink = io.StringIO()
        clock = _FakeClock(start=50.0)
        logger = PollDiffLogger(
            sink,
            clock=clock,
            include_wall_clock=True,
            wall_clock=lambda: "2026-12-30T12:00:00Z",
        )
        line = logger.record("STARTING")
        self.assertEqual(line, "[+0.0s 2026-12-30T12:00:00Z] CHANGE STARTING")
        clock.advance(4.0)
        logger.close()
        self.assertIn(
            "[+4.0s 2026-12-30T12:00:00Z] FINAL total_polls=1 suppressed=0 elapsed=4.0s",
            sink.getvalue(),
        )

    def test_state_updates_only_after_write_and_flush_succeed(self):
        sink = _FailingSink()
        clock = _FakeClock(start=0.0)
        logger = PollDiffLogger(
            sink, heartbeat_every_polls=2, heartbeat_every_sec=100.0, clock=clock
        )

        # Write failure on initial CHANGE leaves state untouched
        sink.fail_on_write = True
        with self.assertRaises(OSError):
            logger.record("BOOTING")
        self.assertEqual(logger.total_polls, 0)
        self.assertEqual(logger.suppressed_polls, 0)
        self.assertIsNone(logger._last_state)

        # Flush failure on CHANGE also leaves state untouched
        sink.fail_on_write = False
        sink.fail_on_flush = True
        with self.assertRaises(OSError):
            logger.record("BOOTING")
        self.assertEqual(logger.total_polls, 0)
        self.assertIsNone(logger._last_state)

        # Once sink recovers, CHANGE is emitted and state advances
        sink.fail_on_flush = False
        line = logger.record("BOOTING")
        self.assertEqual(line, "[+0.0s] CHANGE BOOTING")
        self.assertEqual(logger.total_polls, 1)
        self.assertEqual(logger._last_state, "BOOTING")

        # Suppressed poll advances counts; failing HEARTBEAT does not advance
        self.assertIsNone(logger.record("BOOTING"))
        self.assertEqual(logger.total_polls, 2)
        self.assertEqual(logger.suppressed_polls, 1)

        sink.fail_on_flush = True
        with self.assertRaises(OSError):
            logger.record("BOOTING")
        self.assertEqual(logger.total_polls, 2)
        self.assertEqual(logger._polls_since_emit, 1)

        # Failing close() does not mark logger closed; retry succeeds
        with self.assertRaises(OSError):
            logger.close("DONE")
        self.assertFalse(logger.closed)

        sink.fail_on_flush = False
        self.assertTrue(logger.close("DONE"))
        self.assertTrue(logger.closed)
        self.assertFalse(logger.close("DONE"))


if __name__ == "__main__":
    unittest.main()
