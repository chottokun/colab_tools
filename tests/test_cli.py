"""Unit tests for colab-cli subcommands.
"""

import io
import json
import sys
import unittest
from unittest.mock import MagicMock, patch

from colab_mcp import cli
from colab_mcp.config import ColabConfig


class TestColabCLI(unittest.TestCase):

    def test_check_command_unconfigured(self):
        # .env が存在する環境でも未設定ケースを確実に検証できるよう get_token_with_source をモック化
        with (
            patch(
                "colab_mcp.config.ColabConfig.get_token_with_source",
                return_value=(None, "none"),
            ),
            patch("sys.stdout", new=io.StringIO()) as fake_out,
        ):
            args = MagicMock()
            cli.cmd_check(args)
            output = fake_out.getvalue()
            self.assertIn("[ACTION REQUIRED]", output)

    @patch("colab_mcp.cli.get_client")
    def test_subscription_command(self, mock_get_client):
        mock_client = MagicMock()
        mock_client.get_subscription.return_value = {"tier": "TIER_PRO"}
        mock_get_client.return_value = mock_client

        with patch("sys.stdout", new=io.StringIO()) as fake_out:
            args = MagicMock()
            cli.cmd_subscription(args)
            output = fake_out.getvalue()
            self.assertIn("TIER_PRO", output)

    @patch("colab_mcp.cli.get_client")
    def test_exec_command_code(self, mock_get_client):
        mock_client = MagicMock()
        mock_client.execute_code.return_value = {"output": "result ok"}
        mock_get_client.return_value = mock_client

        with patch("sys.stdout", new=io.StringIO()) as fake_out:
            args = MagicMock()
            args.code = "print(1)"
            args.file = None
            args.session = "sess-1"
            args.runtime = None
            cli.cmd_exec(args)
            output = fake_out.getvalue()
            self.assertIn("result ok", output)

    @patch("colab_mcp.cli.get_client")
    def test_runtimes_commands_mask_secrets_by_default(self, mock_get_client):
        """runtimes list/get の既定出力が token をマスクし、--show-secrets で解除することを検証する。"""
        mock_client = MagicMock()
        mock_client.get_runtime.return_value = {
            "result": {
                "structuredContent": {
                    "name": "runtimes/rt-1",
                    "connectionInfo": {"token": "raw-secret-token", "url": "https://rt-1.colab.dev"},
                }
            }
        }
        mock_client.list_runtimes.return_value = {
            "result": {
                "structuredContent": {
                    "runtimes": [
                        {
                            "name": "runtimes/rt-1",
                            "connectionInfo": {"token": "raw-secret-token", "url": "https://rt-1.colab.dev"},
                        }
                    ]
                }
            }
        }
        mock_get_client.return_value = mock_client

        args = MagicMock()
        args.name = "rt-1"
        args.show_secrets = False
        with patch("sys.stdout", new=io.StringIO()) as fake_out:
            cli.cmd_runtimes_get(args)
            out_masked = fake_out.getvalue()
            self.assertIn(ColabConfig.REDACTED_VALUE, out_masked)
            self.assertNotIn("raw-secret-token", out_masked)

        with patch("sys.stdout", new=io.StringIO()) as fake_out:
            cli.cmd_runtimes_list(args)
            self.assertIn(ColabConfig.REDACTED_VALUE, fake_out.getvalue())

        args.show_secrets = True
        with patch("sys.stdout", new=io.StringIO()) as fake_out:
            cli.cmd_runtimes_get(args)
            self.assertIn("raw-secret-token", fake_out.getvalue())

    def test_agent_run_cpu_flag_passes_none_accelerator(self):
        """agent run --cpu が NONE アクセラレータ（VARIANT_CPU）を渡すことを検証する。"""
        with patch("colab_mcp.agent.runner.ColabAgentHarness") as mock_harness_cls:
            mock_harness = mock_harness_cls.return_value.__enter__.return_value
            mock_harness.execute.return_value = {"status": "SUCCESS", "output": "ok"}

            args = MagicMock()
            args.code = "print(1)"
            args.file = None
            args.cpu = True
            args.gpu = None
            args.tpu = None
            args.shape = "standard"
            args.validate_spec = False
            args.teardown = True

            with patch("sys.stdout", new=io.StringIO()):
                cli.cmd_agent_run(args)

            mock_harness.ensure_runtime.assert_called_once_with(
                accelerator="NONE", shape="SHAPE_STANDARD"
            )

    def test_get_client_enables_401_auto_refresh(self):
        """get_client() が access_token を明示渡しせず _explicit_token=False にすることを検証する。"""
        with (
            patch.object(ColabConfig, "get_token", return_value="tok"),
            patch.object(ColabConfig, "get_quota_project", return_value="proj-1"),
        ):
            client = cli.get_client()
        self.assertFalse(client._explicit_token)

    @patch("colab_mcp.cli.get_client")
    def test_cli_separates_progress_to_stderr_and_json_to_stdout(self, mock_get_client):
        mock_client = MagicMock()
        mock_client.create_runtime.return_value = {
            "result": {"structuredContent": {"name": "runtimes/rt-1"}}
        }
        mock_client.get_runtime.return_value = {
            "result": {
                "structuredContent": {
                    "name": "runtimes/rt-1",
                    "connectionInfo": {"url": "https://rt-1.colab.dev", "token": "t"},
                }
            }
        }
        mock_get_client.return_value = mock_client

        # runtimes create
        args_rt = MagicMock(gpu="T4", tpu=None, shape="standard", id=None, show_secrets=False)
        out, err = io.StringIO(), io.StringIO()
        with patch("sys.stdout", out), patch("sys.stderr", err):
            cli.cmd_runtimes_create(args_rt)
        self.assertIn("Provisioning Colab runtime", err.getvalue())
        parsed_rt = json.loads(out.getvalue())
        self.assertEqual(parsed_rt["result"]["structuredContent"]["name"], "runtimes/rt-1")

        # files upload
        args_up = MagicMock(
            runtime="runtimes/rt-1",
            local_path="a.csv",
            remote_path="content/a.csv",
            show_secrets=False,
        )
        out, err = io.StringIO(), io.StringIO()
        with (
            patch("colab_mcp.jupyter_proxy.JupyterProxy.upload_file_path", return_value={"name": "a.csv"}),
            patch("sys.stdout", out),
            patch("sys.stderr", err),
        ):
            cli.cmd_files_upload(args_up)
        self.assertIn("Uploaded a.csv", err.getvalue())
        self.assertEqual(json.loads(out.getvalue()), {"name": "a.csv"})

        # files download
        args_dl = MagicMock(
            runtime="runtimes/rt-1",
            remote_path="content/a.csv",
            local_path="a.csv",
        )
        out, err = io.StringIO(), io.StringIO()
        with (
            patch("colab_mcp.jupyter_proxy.JupyterProxy.download_file_to_path", return_value=42),
            patch("sys.stdout", out),
            patch("sys.stderr", err),
        ):
            cli.cmd_files_download(args_dl)
        self.assertIn("Downloaded content/a.csv", err.getvalue())
        self.assertEqual(json.loads(out.getvalue())["bytes"], 42)

    def test_agent_run_mutually_exclusive_flags_and_timeout(self):
        with (
            patch.object(sys, "argv", ["colab-cli", "agent", "run", "-c", "1", "--cpu", "--gpu", "T4"]),
            patch("sys.stderr", new=io.StringIO()),
            self.assertRaises(SystemExit) as ctx,
        ):
            cli.main()
        self.assertNotEqual(ctx.exception.code, 0)

        with (
            patch.object(
                sys,
                "argv",
                ["colab-cli", "agent", "run", "-c", "1", "--gpu", "L4", "--timeout", "45"],
            ),
            patch("colab_mcp.agent.runner.ColabAgentHarness") as mock_harness_cls,
            patch("sys.stdout", new=io.StringIO()),
        ):
            mock_harness = mock_harness_cls.return_value.__enter__.return_value
            mock_harness.execute.return_value = {"status": "SUCCESS", "output": "ok"}
            cli.main()
            self.assertEqual(mock_harness_cls.call_args.kwargs["timeout"], 45)

    @patch("time.sleep", return_value=None)
    @patch("colab_mcp.cli.get_client")
    def test_runtimes_create_fallback_on_503_stderr_and_json_stdout(
        self, mock_get_client, mock_sleep
    ):
        mock_client = MagicMock()
        mock_client.create_runtime.side_effect = [
            RuntimeError("Colab MCP call failed [HTTP 503]: UNAVAILABLE"),
            {"result": {"structuredContent": {"name": "runtimes/a100-1"}}},
        ]
        mock_get_client.return_value = mock_client

        args = MagicMock(
            gpu="G4,A100,L4",
            tpu=None,
            shape="highmem",
            id=None,
            show_secrets=False,
        )
        out, err = io.StringIO(), io.StringIO()
        with patch("sys.stdout", out), patch("sys.stderr", err):
            cli.cmd_runtimes_create(args)

        self.assertEqual(mock_client.create_runtime.call_count, 2)
        self.assertEqual(
            mock_client.create_runtime.call_args_list[0].kwargs["spec"]["accelerator"], "G4"
        )
        self.assertEqual(
            mock_client.create_runtime.call_args_list[1].kwargs["spec"]["accelerator"], "A100"
        )
        self.assertIn("falling back to A100", err.getvalue())
        self.assertEqual(
            json.loads(out.getvalue())["result"]["structuredContent"]["name"],
            "runtimes/a100-1",
        )
        mock_sleep.assert_called_once_with(2.0)

    @patch("time.sleep", return_value=None)
    @patch("colab_mcp.cli.get_client")
    def test_runtimes_create_stops_immediately_on_outcome_5_and_consecutive_503(
        self, mock_get_client, mock_sleep
    ):
        from colab_mcp.errors import AccountRestrictedError

        # outcome: 5 / DENYLISTED aborts on first attempt with no fallback or sleep
        mock_client = MagicMock()
        mock_client.create_runtime.side_effect = AccountRestrictedError(
            'Colab MCP call failed [HTTP 503]: {"outcome": 5}',
            http_status=503,
            body='{"outcome": 5}',
            reason="account_restricted",
        )
        mock_get_client.return_value = mock_client

        args = MagicMock(
            gpu="G4,A100,L4,T4",
            tpu=None,
            shape="highmem",
            id=None,
            show_secrets=False,
        )
        err = io.StringIO()
        with patch("sys.stderr", err):
            with self.assertRaises(AccountRestrictedError):
                cli.cmd_runtimes_create(args)
        self.assertEqual(mock_client.create_runtime.call_count, 1)
        mock_sleep.assert_not_called()
        self.assertIn("Account restriction detected", err.getvalue())

        # Consecutive opaque 503s trip circuit breaker at max_consecutive_503=2
        mock_client.reset_mock()
        mock_sleep.reset_mock()
        mock_client.create_runtime.side_effect = RuntimeError(
            "Colab MCP call failed [HTTP 503]: UNAVAILABLE"
        )
        err2 = io.StringIO()
        with patch("sys.stderr", err2):
            with self.assertRaises(AccountRestrictedError) as ctx:
                cli.cmd_runtimes_create(args)
        self.assertTrue(ctx.exception.circuit_open)
        self.assertEqual(mock_client.create_runtime.call_count, 2)
        mock_sleep.assert_called_once_with(2.0)
        self.assertIn("Circuit breaker tripped", err2.getvalue())

    def test_agent_run_passes_fallback_list_and_min_vram_gb(self):
        with (
            patch.object(
                sys,
                "argv",
                [
                    "colab-cli",
                    "agent",
                    "run",
                    "-c",
                    "print(1)",
                    "--gpu",
                    "G4,A100",
                    "--shape",
                    "highmem",
                    "--min-vram-gb",
                    "48",
                ],
            ),
            patch("colab_mcp.agent.runner.ColabAgentHarness") as mock_harness_cls,
            patch("sys.stdout", new=io.StringIO()),
        ):
            mock_harness = mock_harness_cls.return_value.__enter__.return_value
            mock_harness.execute.return_value = {"status": "SUCCESS", "output": "ok"}
            cli.main()
            self.assertEqual(mock_harness_cls.call_args.kwargs["default_accelerator"], "G4")
            mock_harness.ensure_runtime.assert_called_once_with(
                accelerator="G4,A100",
                shape="SHAPE_HIGHMEM",
                min_vram_gb=48.0,
            )

    def test_cli_rejects_negative_fallback_delay_and_max_consecutive_503(self):
        bad_argvs = [
            ["colab-cli", "runtimes", "create", "--max-consecutive-503", "-1"],
            ["colab-cli", "runtimes", "create", "--fallback-delay", "-0.5"],
            ["colab-cli", "agent", "run", "-c", "print(1)", "--max-consecutive-503", "-1"],
            ["colab-cli", "agent", "run", "-c", "print(1)", "--fallback-delay", "-1"],
        ]
        for argv in bad_argvs:
            with (
                patch.object(sys, "argv", argv),
                patch("sys.stderr", new=io.StringIO()),
            ):
                with self.assertRaises(SystemExit) as ctx:
                    cli.main()
                self.assertEqual(ctx.exception.code, 2)

    @patch("time.sleep", return_value=None)
    @patch("colab_mcp.cli.get_client")
    def test_runtimes_create_max_consecutive_503_zero_boundary(
        self, mock_get_client, mock_sleep
    ):
        from colab_mcp.errors import AccountRestrictedError

        # max_consecutive_503=0 allows opaque 503 fallback across all candidates
        mock_client = MagicMock()
        mock_client.create_runtime.side_effect = [
            RuntimeError("Colab MCP call failed [HTTP 503]: UNAVAILABLE"),
            RuntimeError("Colab MCP call failed [HTTP 503]: UNAVAILABLE"),
            {"result": {"structuredContent": {"name": "runtimes/l4-ok"}}},
        ]
        mock_get_client.return_value = mock_client

        args = MagicMock(
            gpu="G4,A100,L4",
            tpu=None,
            shape="standard",
            id=None,
            show_secrets=False,
            fallback_delay=0.5,
            max_consecutive_503=0,
        )
        out = io.StringIO()
        with patch("sys.stdout", out), patch("sys.stderr", io.StringIO()):
            cli.cmd_runtimes_create(args)
        self.assertEqual(mock_client.create_runtime.call_count, 3)
        self.assertEqual(
            json.loads(out.getvalue())["result"]["structuredContent"]["name"],
            "runtimes/l4-ok",
        )

        # Explicit AccountRestrictedError STILL aborts immediately even when 0
        mock_client.reset_mock()
        mock_sleep.reset_mock()
        mock_client.create_runtime.side_effect = AccountRestrictedError(
            'Colab MCP call failed [HTTP 503]: {"outcome": 5}',
            http_status=503,
            body='{"outcome": 5}',
            reason="account_restricted",
        )
        with patch("sys.stderr", io.StringIO()):
            with self.assertRaises(AccountRestrictedError):
                cli.cmd_runtimes_create(args)
        self.assertEqual(mock_client.create_runtime.call_count, 1)
        mock_sleep.assert_not_called()


if __name__ == "__main__":
    unittest.main()
