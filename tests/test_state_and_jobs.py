"""Unit tests for cross-process CircuitBreakerStore and DetachedJobRunner (P0-1 / P0-2)."""

import base64
import io
import json
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from colab_mcp import cli
from colab_mcp.agent import (
    DetachedJobRunner,
    InvalidJobTransitionError,
    JobState,
    JobStatusStore,
    PollDiffLogger,
    can_transition,
    validate_transition,
)
from colab_mcp.agent.runner import ColabAgentHarness
from colab_mcp.config import ColabConfig
from colab_mcp.errors import AccountRestrictedError
from colab_mcp.state import CircuitBreakerStore, atomic_write_json


class _FakeClock:
    def __init__(self, start: float = 1_700_000_000.0):
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class TestCircuitBreakerPersistence(unittest.TestCase):

    def test_atomic_write_json_preserves_existing_on_replace_failure(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "state.json")
            atomic_write_json(path, {"ok": True, "v": 1})
            with open(path, "r", encoding="utf-8") as f:
                self.assertEqual(json.load(f), {"ok": True, "v": 1})

            with patch("os.replace", side_effect=OSError("replace failed")):
                with self.assertRaises(OSError):
                    atomic_write_json(path, {"ok": False, "v": 2})

            with open(path, "r", encoding="utf-8") as f:
                self.assertEqual(json.load(f), {"ok": True, "v": 1})
            self.assertEqual(os.listdir(tmpdir), ["state.json"])

    def test_cross_process_503_accumulation_and_success_reset(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            state_path = os.path.join(tmpdir, "cb.json")
            store_a = CircuitBreakerStore(state_path)
            s1 = store_a.record_503("503 #1", max_consecutive_503=2)
            self.assertFalse(s1.circuit_open)
            self.assertEqual(s1.consecutive_503, 1)

            # Separate instance simulates a new process reading the same JSON file
            store_b = CircuitBreakerStore(state_path)
            s2 = store_b.record_success()
            self.assertEqual(s2.consecutive_503, 0)
            self.assertFalse(s2.circuit_open)

            # Two consecutive 503s across separate instances trip the breaker
            self.assertFalse(
                store_a.record_503("503 a", max_consecutive_503=2).circuit_open
            )
            s_trip = store_b.record_503("503 b", max_consecutive_503=2)
            self.assertTrue(s_trip.circuit_open)
            self.assertTrue(s_trip.manual_reset_required)

            store_c = CircuitBreakerStore(state_path)
            is_open, reason = store_c.is_open()
            self.assertTrue(is_open)
            self.assertEqual(reason, "503 b")

            # Reset clears state for subsequent processes
            s_reset = store_c.reset()
            self.assertFalse(s_reset.circuit_open)
            self.assertEqual(s_reset.consecutive_503, 0)
            self.assertFalse(store_a.is_open()[0])

    def test_cooldown_auto_expires_only_for_non_manual_trips(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            state_path = os.path.join(tmpdir, "cb.json")
            clock = _FakeClock()
            store = CircuitBreakerStore(state_path, cooldown_seconds=60.0, clock=clock)

            # Consecutive-503 trip uses cooldown auto-expiry
            store.record_503("503 #1", max_consecutive_503=2)
            tripped = store.record_503("503 #2", max_consecutive_503=2)
            self.assertTrue(tripped.circuit_open)
            self.assertFalse(tripped.manual_reset_required)
            self.assertIsNotNone(tripped.cooldown_until)

            clock.advance(59.0)
            self.assertTrue(store.is_open()[0])
            clock.advance(2.0)
            self.assertFalse(store.is_open()[0])

            # Manual trip (DENYLISTED / outcome: 5) NEVER auto-expires
            manual = store.trip("DENYLISTED", manual_reset_required=True)
            self.assertTrue(manual.circuit_open)
            self.assertTrue(manual.manual_reset_required)
            self.assertIsNone(manual.cooldown_until)
            clock.advance(3600.0)
            self.assertTrue(store.is_open()[0])

            store.reset()
            self.assertFalse(store.is_open()[0])

    def test_corrupted_state_file_and_negative_cooldown(self):
        with self.assertRaises(ValueError):
            CircuitBreakerStore("/tmp/unused.json", cooldown_seconds=-1.0)
        with self.assertRaises(ValueError):
            CircuitBreakerStore("/tmp/unused.json", cooldown_seconds=float("nan"))

        with tempfile.TemporaryDirectory() as tmpdir:
            state_path = os.path.join(tmpdir, "cb.json")
            clock = _FakeClock(start=1_700_000_000.0)  # 2023-11-14T22:13:20Z
            with open(state_path, "w", encoding="utf-8") as f:
                f.write("{corrupted json")
            err = io.StringIO()
            with patch("sys.stderr", err):
                state = CircuitBreakerStore(state_path, clock=clock).load()
            self.assertFalse(state.circuit_open)
            self.assertIn("Failed to load state file", err.getvalue())
            expected_q1 = f"{state_path}.corrupt.20231114T221320Z"
            self.assertIn(expected_q1, err.getvalue())
            self.assertFalse(os.path.exists(state_path))
            self.assertTrue(os.path.isfile(expected_q1))
            with open(expected_q1, "r", encoding="utf-8") as f:
                self.assertEqual(f.read(), "{corrupted json")

            # Non-dict JSON at same timestamp gets .1 collision suffix
            with open(state_path, "w", encoding="utf-8") as f:
                f.write("[1, 2, 3]")
            err2 = io.StringIO()
            with patch("sys.stderr", err2):
                state2 = CircuitBreakerStore(state_path, clock=clock).load()
            self.assertFalse(state2.circuit_open)
            expected_q2 = f"{expected_q1}.1"
            self.assertIn(expected_q2, err2.getvalue())
            self.assertTrue(os.path.isfile(expected_q2))
            with open(expected_q2, "r", encoding="utf-8") as f:
                self.assertEqual(f.read(), "[1, 2, 3]")

    @patch("time.sleep", return_value=None)
    @patch("colab_mcp.mcp_client.ColabMCPClient.list_runtimes")
    @patch("colab_mcp.mcp_client.ColabMCPClient.create_runtime")
    def test_harness_shares_persistent_circuit_state_across_instances(
        self, mock_create, mock_list, _mock_sleep
    ):
        mock_list.return_value = {"result": {"structuredContent": {"runtimes": []}}}
        with tempfile.TemporaryDirectory() as tmpdir:
            state_path = os.path.join(tmpdir, "cb.json")

            # Harness 1 sees 1st 503 on single-GPU call
            mock_create.side_effect = RuntimeError(
                "Colab MCP call failed [HTTP 503]: UNAVAILABLE"
            )
            h1 = ColabAgentHarness(
                access_token="fake-token",
                circuit_state_path=state_path,
                max_consecutive_503=2,
            )
            with self.assertRaises(RuntimeError):
                h1.ensure_runtime(accelerator="T4")
            self.assertFalse(h1.circuit_open)

            # Harness 2 (simulating a new process) hits 2nd 503 -> trips persisted breaker
            h2 = ColabAgentHarness(
                access_token="fake-token",
                circuit_state_path=state_path,
                max_consecutive_503=2,
            )
            with self.assertRaises(AccountRestrictedError) as ctx:
                h2.ensure_runtime(accelerator="T4")
            self.assertTrue(ctx.exception.circuit_open)

            # Harness 3 is blocked immediately with 0 API calls
            mock_create.reset_mock()
            h3 = ColabAgentHarness(
                access_token="fake-token",
                circuit_state_path=state_path,
                max_consecutive_503=2,
            )
            self.assertTrue(h3.circuit_open)
            with self.assertRaises(AccountRestrictedError):
                h3.ensure_runtime(accelerator="T4")
            self.assertEqual(mock_create.call_count, 0)

            # Reset allows provisioning again
            h3.reset_circuit_breaker()
            mock_create.side_effect = [
                {"result": {"structuredContent": {"name": "runtimes/t4-ok"}}}
            ]
            self.assertEqual(h3.ensure_runtime(accelerator="T4"), "runtimes/t4-ok")
            self.assertEqual(mock_create.call_count, 1)

    def test_env_var_circuit_state_path_and_opt_out(self):
        with patch.object(ColabConfig, "load_env", return_value=None):
            with patch.dict(os.environ, {"COLAB_CIRCUIT_STATE_PATH": "/tmp/custom_cb.json"}):
                self.assertEqual(
                    ColabConfig.get_circuit_state_path(), "/tmp/custom_cb.json"
                )
            with patch.dict(os.environ, {"COLAB_CIRCUIT_STATE_PATH": "none"}):
                self.assertIsNone(
                    ColabConfig.get_circuit_state_path(default_enabled=True)
                )

    @patch("time.sleep", return_value=None)
    @patch("colab_mcp.cli.get_client")
    def test_cli_runtimes_create_and_circuit_status_reset(
        self, mock_get_client, _mock_sleep
    ):
        with tempfile.TemporaryDirectory() as tmpdir:
            state_path = os.path.join(tmpdir, "cb.json")
            mock_client = MagicMock()
            mock_client.create_runtime.side_effect = RuntimeError(
                "Colab MCP call failed [HTTP 503]: UNAVAILABLE"
            )
            mock_get_client.return_value = mock_client

            create_args = MagicMock(
                gpu="T4",
                tpu=None,
                shape="standard",
                id=None,
                show_secrets=False,
                fallback_delay=0.0,
                max_consecutive_503=2,
                circuit_state_path=state_path,
                no_circuit_state=False,
                circuit_cooldown=None,
            )
            with patch("sys.stderr", io.StringIO()):
                with self.assertRaises(RuntimeError):
                    cli.cmd_runtimes_create(create_args)
                with self.assertRaises(AccountRestrictedError):
                    cli.cmd_runtimes_create(create_args)

            # Third invocation stops before calling get_client / create_runtime
            mock_client.reset_mock()
            with self.assertRaises(AccountRestrictedError) as ctx:
                cli.cmd_runtimes_create(create_args)
            self.assertTrue(ctx.exception.circuit_open)
            self.assertEqual(mock_client.create_runtime.call_count, 0)

            # circuit status reports open
            c_args = MagicMock(circuit_state_path=state_path, circuit_cooldown=None)
            out_status = io.StringIO()
            with patch("sys.stdout", out_status):
                cli.cmd_circuit_status(c_args)
            status_payload = json.loads(out_status.getvalue())
            self.assertTrue(status_payload["circuit_open"])
            self.assertEqual(status_payload["consecutive_503"], 2)

            # circuit reset clears state
            out_reset = io.StringIO()
            with patch("sys.stdout", out_reset):
                cli.cmd_circuit_reset(c_args)
            reset_payload = json.loads(out_reset.getvalue())
            self.assertTrue(reset_payload["reset"])
            self.assertFalse(reset_payload["circuit_open"])
            self.assertEqual(reset_payload["consecutive_503"], 0)


class TestDetachedJobs(unittest.TestCase):

    def test_job_state_machine_transitions(self):
        self.assertTrue(can_transition(JobState.PENDING, JobState.RUNNING))
        self.assertTrue(can_transition(JobState.PENDING, JobState.UNKNOWN))
        self.assertTrue(can_transition(JobState.RUNNING, JobState.SUCCEEDED))
        self.assertTrue(can_transition(JobState.RUNNING, JobState.FAILED))
        self.assertTrue(can_transition(JobState.UNKNOWN, JobState.RUNNING))
        self.assertTrue(can_transition(JobState.UNKNOWN, JobState.SUCCEEDED))

        for terminal in (JobState.SUCCEEDED, JobState.FAILED, JobState.CANCELLED):
            self.assertFalse(can_transition(terminal, JobState.RUNNING))
            self.assertFalse(can_transition(terminal, JobState.PENDING))
            with self.assertRaises(InvalidJobTransitionError):
                validate_transition(terminal, JobState.RUNNING)

        self.assertFalse(
            can_transition(JobState.RUNNING, JobState.RUNNING, allow_noop=False)
        )

    def test_job_status_store_atomic_write_and_transition(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            status_path = os.path.join(tmpdir, "job.json")
            store = JobStatusStore(status_path)
            self.assertIsNone(store.load())

            harness = ColabAgentHarness(access_token="fake-token")
            harness.active_runtime = "runtimes/rt-1"
            harness.active_session = "runtimes/rt-1/sessions/s-1"
            runner = DetachedJobRunner(harness, status_path, job_id="job-atomic")
            with patch.object(
                harness,
                "execute",
                return_value={
                    "status": "SUCCESS",
                    "stdout": '__COLAB_JOB_LAUNCH__:{"pid": 1234, "remote_dir": "/content/.colab_jobs/job-atomic"}\n',
                },
            ):
                rec = runner.launch("print('hi')")
            self.assertEqual(rec.state, JobState.RUNNING)
            self.assertEqual(rec.pid, 1234)
            self.assertIsNotNone(rec.started_at)

            # Failing replace preserves the previous RUNNING record intact
            with patch("os.replace", side_effect=OSError("disk error")):
                with self.assertRaises(OSError):
                    store.transition(JobState.SUCCEEDED, exit_code=0)
            loaded = store.load()
            assert loaded is not None
            self.assertEqual(loaded.state, JobState.RUNNING)

    def test_detached_job_launch_unknown_recovery_wait_logs_and_cancel(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            status_path = os.path.join(tmpdir, "job.json")
            harness = ColabAgentHarness(access_token="fake-token")
            harness.active_runtime = "runtimes/rt-1"
            harness.active_session = "runtimes/rt-1/sessions/s-1"

            # Ambiguous launch persists UNKNOWN instead of blindly retrying
            runner1 = DetachedJobRunner(harness, status_path, job_id="job-recover")
            with patch.object(
                harness,
                "execute",
                return_value={"status": "UNKNOWN", "error": {"value": "timeout"}},
            ):
                launched = runner1.launch("print('long task')")
            self.assertEqual(launched.state, JobState.UNKNOWN)

            # New runner instance simulates restart and reconciles UNKNOWN -> RUNNING -> UNKNOWN -> SUCCEEDED
            harness2 = ColabAgentHarness(access_token="fake-token")
            runner2 = DetachedJobRunner(harness2, status_path, job_id="job-recover")
            sink = io.StringIO()
            poll_log = PollDiffLogger(sink, heartbeat_every_polls=10)
            clock = _FakeClock(start=0.0)
            with patch.object(
                harness2,
                "execute",
                side_effect=[
                    {
                        "status": "SUCCESS",
                        "stdout": '__COLAB_JOB_STATUS__:{"pid": 999, "alive": true, "exit_code": null, "log_bytes": 12}\n',
                    },
                    {"status": "UNKNOWN", "error": {"value": "transient disconnect"}},
                    {
                        "status": "SUCCESS",
                        "stdout": '__COLAB_JOB_STATUS__:{"pid": 999, "alive": false, "exit_code": 0, "log_bytes": 24}\n',
                    },
                ],
            ):
                final_rec = runner2.wait(
                    poll_interval=0.0,
                    poll_logger=poll_log,
                    clock=clock,
                    sleep_fn=lambda _s: None,
                )
            self.assertEqual(final_rec.state, JobState.SUCCEEDED)
            self.assertEqual(final_rec.exit_code, 0)
            self.assertIsNotNone(final_rec.finished_at)
            log_text = sink.getvalue()
            self.assertIn("CHANGE RUNNING log_bytes=12", log_text)
            self.assertIn("CHANGE UNKNOWN probe_error", log_text)
            self.assertIn("CHANGE SUCCEEDED exit_code=0", log_text)
            self.assertIn("FINAL ", log_text)

            # Incremental log fetch advances persisted log_offset
            chunk1 = base64.b64encode(b"hello world\n").decode("ascii")
            with patch.object(
                harness2,
                "execute",
                return_value={
                    "status": "SUCCESS",
                    "stdout": f'__COLAB_JOB_LOGS__:{{"data_b64": "{chunk1}", "offset": 0, "next_offset": 12, "total_bytes": 12, "eof": true}}\n',
                },
            ):
                logs = runner2.fetch_logs()
            self.assertEqual(logs["content"], "hello world\n")
            self.assertEqual(logs["next_offset"], 12)
            persisted = runner2.store.load()
            assert persisted is not None
            self.assertEqual(persisted.log_offset, 12)

            # Cancel on a separate RUNNING job transitions cleanly to CANCELLED
            cancel_path = os.path.join(tmpdir, "job_cancel.json")
            runner_c = DetachedJobRunner(harness, cancel_path, job_id="job-cancel")
            with patch.object(
                harness,
                "execute",
                side_effect=[
                    {
                        "status": "SUCCESS",
                        "stdout": '__COLAB_JOB_LAUNCH__:{"pid": 555, "remote_dir": "/content/.colab_jobs/job-cancel"}\n',
                    },
                    {
                        "status": "SUCCESS",
                        "stdout": '__COLAB_JOB_CANCEL__:{"pid": 555, "signaled": true}\n',
                    },
                ],
            ):
                runner_c.launch("import time; time.sleep(999)")
                cancelled = runner_c.cancel()
            self.assertEqual(cancelled.state, JobState.CANCELLED)
            self.assertIsNotNone(cancelled.finished_at)

    def test_wait_stops_on_max_unknown_polls(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            status_path = os.path.join(tmpdir, "job.json")
            harness = ColabAgentHarness(access_token="fake-token")
            harness.active_runtime = "runtimes/rt-1"
            harness.active_session = "runtimes/rt-1/sessions/s-1"
            runner = DetachedJobRunner(harness, status_path, job_id="job-unk")
            with patch.object(
                harness,
                "execute",
                side_effect=[
                    {
                        "status": "SUCCESS",
                        "stdout": '__COLAB_JOB_LAUNCH__:{"pid": 77, "remote_dir": "/content/.colab_jobs/job-unk"}\n',
                    },
                    {"status": "UNKNOWN", "error": {"value": "lost"}},
                    {"status": "UNKNOWN", "error": {"value": "lost"}},
                ],
            ):
                runner.launch("print(1)")
                sink = io.StringIO()
                res = runner.wait(
                    poll_interval=0.0,
                    max_unknown_polls=2,
                    poll_logger=PollDiffLogger(sink),
                    sleep_fn=lambda _s: None,
                )
            self.assertEqual(res.state, JobState.UNKNOWN)
            self.assertIn("stopped=max_unknown_polls(2)", sink.getvalue())


if __name__ == "__main__":
    unittest.main()
