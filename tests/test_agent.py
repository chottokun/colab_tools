"""Unit tests for Colab Agent Harness, ContextOptimizer, and Tool Schemas."""

import datetime
import http.client
import os
import socket
import tempfile
import unittest
import urllib.error
from unittest.mock import MagicMock, patch

from colab_mcp._http import (
    HTTPStatusError,
    classify_url_error_phase,
    request_with_auth_retry,
)
from colab_mcp.agent.context import ContextOptimizer
from colab_mcp.agent.runner import ColabAgentHarness
from colab_mcp.agent.tools import (
    execute_agent_tool,
    get_agent_tool_definitions,
    to_anthropic_tools,
    to_openai_tools,
)
from colab_mcp.config import ColabConfig
from colab_mcp.errors import AccountRestrictedError, TransportError
from colab_mcp.jupyter_proxy import JupyterProxy


class TestColabAgent(unittest.TestCase):

    def test_context_optimizer_official_schema_and_truncation(self):
        huge_stdout = "A" * 10000
        raw = {
            "jsonrpc": "2.0",
            "id": "1",
            "result": {
                "structuredContent": {
                    "stdout": huge_stdout,
                    "stderr": "warn: deprecated",
                    "result": "42",
                    "executionId": "exec-123",
                    "executionCount": 3,
                    "session": "runtimes/rt-1/sessions/s-1",
                    "outputTruncated": False,
                }
            },
        }
        res = ContextOptimizer.format_execution_result(raw)
        self.assertEqual(res["status"], "SUCCESS")
        self.assertEqual(res["execution_id"], "exec-123")
        self.assertEqual(res["execution_count"], 3)
        self.assertTrue(res["output_truncated"])
        self.assertLess(len(res["output"]), 5000)
        self.assertIn("TRUNCATED", res["output"])
        self.assertEqual(res["result"], "42")

    def test_context_optimizer_execution_error(self):
        raw = {
            "result": {
                "structuredContent": {
                    "stdout": "",
                    "stderr": "",
                    "executionError": {
                        "name": "ZeroDivisionError",
                        "value": "division by zero",
                        "traceback": ["line1", "line2", "ZeroDivisionError: division by zero"],
                    },
                }
            }
        }
        res = ContextOptimizer.format_execution_result(raw)
        self.assertEqual(res["status"], "ERROR")
        self.assertEqual(res["error"]["name"], "ZeroDivisionError")
        self.assertEqual(res["error"]["value"], "division by zero")

    def test_tool_schemas(self):
        openai_tools = to_openai_tools()
        self.assertEqual(len(openai_tools), 5)
        self.assertEqual(openai_tools[0]["type"], "function")
        self.assertEqual(openai_tools[0]["function"]["name"], "colab_run_code")
        self.assertIn("L4", openai_tools[0]["function"]["parameters"]["properties"]["accelerator"]["enum"])

        anthropic_tools = to_anthropic_tools()
        self.assertEqual(len(anthropic_tools), 5)
        self.assertEqual(anthropic_tools[0]["name"], "colab_run_code")
        self.assertIn("input_schema", anthropic_tools[0])

    @patch("colab_mcp.mcp_client.ColabMCPClient.list_runtimes")
    @patch("colab_mcp.mcp_client.ColabMCPClient.create_runtime")
    def test_harness_ensure_runtime_reuse(self, mock_create, mock_list):
        mock_list.return_value = {
            "result": {
                "structuredContent": {
                    "runtimes": [
                        {
                            "name": "runtimes/existing-t4",
                            "runtimeSpec": {"accelerator": "T4", "variant": "VARIANT_GPU"},
                        }
                    ]
                }
            }
        }
        harness = ColabAgentHarness(access_token="fake-token", default_accelerator="T4")
        rt = harness.ensure_runtime(accelerator="T4", reuse_existing=True)
        self.assertEqual(rt, "runtimes/existing-t4")
        mock_create.assert_not_called()

    @patch("colab_mcp.mcp_client.ColabMCPClient.list_runtimes")
    @patch("colab_mcp.mcp_client.ColabMCPClient.create_runtime")
    def test_harness_tpu_provisioning(self, mock_create, mock_list):
        mock_list.return_value = {"result": {"structuredContent": {"runtimes": []}}}
        mock_create.return_value = {
            "result": {"structuredContent": {"name": "runtimes/tpu-1"}}
        }
        harness = ColabAgentHarness(access_token="fake-token")
        rt = harness.ensure_runtime(accelerator="V6E1")
        self.assertEqual(rt, "runtimes/tpu-1")
        sent_spec = mock_create.call_args[1]["spec"]
        self.assertEqual(sent_spec["variant"], "VARIANT_TPU")
        self.assertEqual(sent_spec["accelerator"], "V6E1")

    @patch("colab_mcp.mcp_client.ColabMCPClient.list_runtime_specs")
    @patch("colab_mcp.mcp_client.ColabMCPClient.list_runtimes")
    def test_harness_spec_validation_rejects_ineligible(self, mock_list, mock_specs):
        mock_list.return_value = {"result": {"structuredContent": {"runtimes": []}}}
        mock_specs.return_value = {
            "result": {
                "structuredContent": {
                    "runtimeSpecs": [
                        {
                            "eligible": True,
                            "key": {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_STANDARD"},
                        },
                        {
                            "eligible": False,
                            "key": {"variant": "VARIANT_GPU", "accelerator": "H100", "shape": "SHAPE_HIGHMEM"},
                        },
                    ]
                }
            }
        }
        harness = ColabAgentHarness(access_token="fake-token", validate_spec=True)
        with self.assertRaises(ValueError) as ctx:
            harness.ensure_runtime(accelerator="H100", shape="SHAPE_HIGHMEM")
        self.assertIn("not eligible", str(ctx.exception))

    @patch("colab_mcp.mcp_client.ColabMCPClient.get_runtime")
    def test_harness_auto_refreshes_expired_proxy_token(self, mock_get_rt):
        expired_time = (
            datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(minutes=1)
        ).isoformat()
        fresh_time = (
            datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(minutes=50)
        ).isoformat()
        mock_get_rt.return_value = {
            "result": {
                "structuredContent": {
                    "name": "runtimes/rt-1",
                    "connectionInfo": {
                        "url": "https://rt-1.colab.google.com",
                        "token": "fresh-token",
                        "expireTime": fresh_time,
                    },
                }
            }
        }
        harness = ColabAgentHarness(access_token="fake-token")
        harness.active_runtime = "runtimes/rt-1"
        harness.runtime_connection = {
            "url": "https://rt-1.colab.google.com",
            "token": "stale-token",
            "expireTime": expired_time,
        }
        conn = harness._get_connection_info()
        self.assertEqual(conn["token"], "fresh-token")
        mock_get_rt.assert_called_once_with("runtimes/rt-1")

    @patch("colab_mcp.mcp_client.ColabMCPClient.create_session")
    @patch("colab_mcp.mcp_client.ColabMCPClient.execute_code")
    def test_harness_execute(self, mock_exec, mock_create_sess):
        mock_create_sess.return_value = {
            "result": {"structuredContent": {"name": "runtimes/rt-1/sessions/s-1"}}
        }
        mock_exec.return_value = {
            "result": {
                "structuredContent": {
                    "stdout": "Agent training complete: loss=0.01\n",
                    "stderr": "",
                }
            }
        }

        harness = ColabAgentHarness(access_token="fake-token")
        harness.active_runtime = "runtimes/rt-1"
        res = harness.execute("print('training')")

        self.assertEqual(res["status"], "SUCCESS")
        self.assertIn("loss=0.01", res["output"])

    @patch("colab_mcp.mcp_client.ColabMCPClient.list_runtimes")
    @patch("colab_mcp.mcp_client.ColabMCPClient.create_runtime")
    def test_harness_does_not_reuse_mismatched_shape(self, mock_create, mock_list):
        """既存ランタイムの shape が不一致の場合、再利用せず新規プロビジョニングすることを検証する。"""
        mock_list.return_value = {
            "result": {
                "structuredContent": {
                    "runtimes": [
                        {
                            "name": "runtimes/std-t4",
                            "runtimeSpec": {
                                "variant": "VARIANT_GPU",
                                "accelerator": "T4",
                                "shape": "SHAPE_STANDARD",
                            },
                        }
                    ]
                }
            }
        }
        mock_create.return_value = {
            "result": {"structuredContent": {"name": "runtimes/highmem-t4"}}
        }
        harness = ColabAgentHarness(access_token="fake-token")
        rt = harness.ensure_runtime(accelerator="T4", shape="SHAPE_HIGHMEM", reuse_existing=True)
        self.assertEqual(rt, "runtimes/highmem-t4")
        self.assertTrue(harness._owns_runtime)
        mock_create.assert_called_once()

    @patch("colab_mcp.mcp_client.ColabMCPClient.delete_session")
    @patch("colab_mcp.mcp_client.ColabMCPClient.delete_runtime")
    @patch("colab_mcp.mcp_client.ColabMCPClient.list_runtimes")
    def test_harness_teardown_ownership_and_error_handling(
        self, mock_list, mock_del_rt, mock_del_sess
    ):
        """未所有ランタイムの保護、force=True 削除、削除失敗時のエラー記録を検証する。"""
        mock_list.return_value = {
            "result": {
                "structuredContent": {
                    "runtimes": [
                        {
                            "name": "runtimes/shared-cpu",
                            "runtimeSpec": {
                                "variant": "VARIANT_CPU",
                                "accelerator": "NONE",
                                "shape": "SHAPE_STANDARD",
                            },
                        }
                    ]
                }
            }
        }
        harness = ColabAgentHarness(access_token="fake-token")
        harness.ensure_runtime(accelerator="NONE", reuse_existing=True)
        self.assertFalse(harness._owns_runtime)

        # 未所有ランタイムは通常 teardown で削除しない
        res_skip = harness.teardown()
        self.assertTrue(res_skip["skipped_unowned_runtime"])
        self.assertFalse(res_skip["runtime_deleted"])
        mock_del_rt.assert_not_called()

        # force=True なら未所有でも削除する
        harness.active_runtime = "runtimes/shared-cpu"
        harness.active_session = "runtimes/shared-cpu/sessions/s-1"
        res_force = harness.teardown(force=True)
        self.assertTrue(res_force["session_deleted"])
        self.assertTrue(res_force["runtime_deleted"])
        mock_del_sess.assert_called_once()
        mock_del_rt.assert_called_once()

        # 削除失敗時は例外黙殺せず errors に記録し active_runtime を保持する
        mock_del_rt.side_effect = RuntimeError("network error")
        harness.active_runtime = "runtimes/owned-rt"
        harness._owns_runtime = True
        with patch("time.sleep", return_value=None):
            res_err = harness.teardown(retries=1)
        self.assertFalse(res_err["runtime_deleted"])
        self.assertEqual(len(res_err["errors"]), 1)
        self.assertEqual(harness.active_runtime, "runtimes/owned-rt")

    @patch("colab_mcp.mcp_client.ColabMCPClient.list_runtime_specs")
    @patch("colab_mcp.mcp_client.ColabMCPClient.list_runtimes")
    def test_execute_agent_tool_dispatch(self, mock_list_rt, mock_specs):
        """execute_agent_tool のディスパッチと機密マスクを検証する。"""
        mock_specs.return_value = {"result": {"structuredContent": {"runtimeSpecs": []}}}
        mock_list_rt.return_value = {
            "result": {
                "structuredContent": {
                    "runtimes": [
                        {
                            "name": "runtimes/rt-1",
                            "connectionInfo": {"token": "secret-proxy-tok", "url": "https://rt-1.colab.dev"},
                        }
                    ]
                }
            }
        }

        harness = ColabAgentHarness(access_token="fake-token")
        with (
            patch.object(harness, "ensure_runtime", return_value="runtimes/rt-1") as mock_ensure,
            patch.object(harness, "execute", return_value={"status": "SUCCESS", "output": "2"}) as mock_exec,
            patch.object(harness, "sync_and_run", return_value={"status": "SUCCESS", "output": "ok"}) as mock_sync,
            patch.object(harness, "teardown", return_value={"runtime_deleted": True, "errors": []}) as mock_td,
        ):
            r1 = execute_agent_tool(harness, "colab_run_code", {"code": "print(2)", "accelerator": "NONE"})
            self.assertEqual(r1["status"], "SUCCESS")
            mock_ensure.assert_called_with(accelerator="NONE", shape="SHAPE_STANDARD")
            mock_exec.assert_called_once_with("print(2)")

            r2 = execute_agent_tool(
                harness,
                "colab_sync_and_run",
                {"code": "pass", "upload_files": {"a": "b"}, "download_files": {"c": "d"}},
            )
            self.assertEqual(r2["status"], "SUCCESS")
            mock_sync.assert_called_once()

            r3 = execute_agent_tool(harness, "colab_list_hardware_specs")
            self.assertEqual(r3, {"runtimeSpecs": []})

            r4 = execute_agent_tool(harness, "colab_list_runtimes")
            self.assertEqual(
                r4["runtimes"][0]["connectionInfo"]["token"], ColabConfig.REDACTED_VALUE
            )

            r5 = execute_agent_tool(harness, "colab_teardown")
            self.assertTrue(r5["runtime_deleted"])
            mock_td.assert_called_once_with(force=True)

            with self.assertRaises(ValueError):
                execute_agent_tool(harness, "unknown_tool")

    @patch("time.sleep", return_value=None)
    @patch("colab_mcp.mcp_client.ColabMCPClient.create_session")
    @patch("colab_mcp.mcp_client.ColabMCPClient.execute_code")
    def test_harness_execute_retries_lowercase_unavailable(
        self, mock_exec, mock_create_sess, _mock_sleep
    ):
        """execute() は既定で再送せず UNKNOWN を返し、idempotent=True 時のみ同一 execution_id で再試行する。"""
        mock_create_sess.return_value = {
            "result": {"structuredContent": {"name": "runtimes/rt-1/sessions/s-1"}}
        }
        harness = ColabAgentHarness(access_token="fake-token")
        harness.active_runtime = "runtimes/rt-1"

        mock_exec.side_effect = [
            RuntimeError("MCP tool execution error: The service is currently unavailable."),
            {
                "result": {
                    "structuredContent": {
                        "stdout": "should not run\n",
                        "stderr": "",
                    }
                }
            },
        ]
        res_default = harness.execute("print('ok')")
        self.assertEqual(res_default["status"], "UNKNOWN")
        self.assertEqual(res_default["failure_phase"], "server_error")
        self.assertEqual(res_default["attempts"], 1)
        self.assertFalse(res_default["retryable"])
        self.assertIsNone(res_default["probe_result"])
        self.assertEqual(mock_exec.call_count, 1)

        mock_exec.reset_mock()
        mock_exec.side_effect = [
            RuntimeError("MCP tool execution error: The service is currently unavailable."),
            {
                "result": {
                    "structuredContent": {
                        "stdout": "recovered ok\n",
                        "stderr": "",
                    }
                }
            },
        ]
        res = harness.execute("print('ok')", idempotent=True)

        self.assertEqual(res["status"], "SUCCESS")
        self.assertIn("recovered ok", res["output"])
        self.assertEqual(res["attempts"], 2)
        self.assertIsNone(res["failure_phase"])
        self.assertFalse(res["retryable"])
        self.assertIsNone(res["probe_result"])
        self.assertEqual(mock_exec.call_count, 2)
        exec_id_1 = mock_exec.call_args_list[0].kwargs["execution_id"]
        exec_id_2 = mock_exec.call_args_list[1].kwargs["execution_id"]
        self.assertEqual(exec_id_1, exec_id_2)

    @patch("time.sleep", return_value=None)
    @patch("colab_mcp.mcp_client.ColabMCPClient.create_session")
    def test_harness_ensure_session_retries_unavailable(
        self, mock_create_sess, _mock_sleep
    ):
        """ensure_session() が一時的 unavailable エラー時に同一 session_id で再試行することを検証する。"""
        mock_create_sess.side_effect = [
            RuntimeError("MCP tool execution error: The service is currently unavailable."),
            {"result": {"structuredContent": {"name": "runtimes/rt-1/sessions/agent-ok"}}},
        ]

        harness = ColabAgentHarness(access_token="fake-token")
        harness.active_runtime = "runtimes/rt-1"
        sess = harness.ensure_session()

        self.assertEqual(sess, "runtimes/rt-1/sessions/agent-ok")
        self.assertEqual(mock_create_sess.call_count, 2)
        sid_1 = mock_create_sess.call_args_list[0].kwargs["session_id"]
        sid_2 = mock_create_sess.call_args_list[1].kwargs["session_id"]
        self.assertEqual(sid_1, sid_2)

    @patch("colab_mcp.mcp_client.ColabMCPClient.delete_runtime")
    @patch("colab_mcp.mcp_client.ColabMCPClient.create_runtime")
    @patch("colab_mcp.mcp_client.ColabMCPClient.list_runtimes")
    def test_harness_ensure_runtime_preserves_ownership_on_second_call(
        self, mock_list, mock_create, mock_del_rt
    ):
        mock_list.return_value = {
            "result": {
                "structuredContent": {
                    "runtimes": [
                        {
                            "name": "runtimes/owned-t4",
                            "state": "RUNNING",
                            "runtimeSpec": {
                                "variant": "VARIANT_GPU",
                                "accelerator": "T4",
                                "shape": "SHAPE_STANDARD",
                            },
                        }
                    ]
                }
            }
        }
        mock_create.return_value = {
            "result": {"structuredContent": {"name": "runtimes/owned-t4"}}
        }
        with ColabAgentHarness(access_token="fake-token", auto_teardown=True) as harness:
            # 1回目は一覧にいない想定で新規作成
            mock_list.return_value = {"result": {"structuredContent": {"runtimes": []}}}
            rt1 = harness.ensure_runtime(accelerator="T4")
            self.assertEqual(rt1, "runtimes/owned-t4")
            self.assertTrue(harness._owns_runtime)

            # 2回目は一覧に自分が載っていても list_runtimes 自体をスキップし所有権を保持する
            mock_list.return_value = {
                "result": {
                    "structuredContent": {
                        "runtimes": [
                            {
                                "name": "runtimes/owned-t4",
                                "runtimeSpec": {
                                    "variant": "VARIANT_GPU",
                                    "accelerator": "T4",
                                    "shape": "SHAPE_STANDARD",
                                },
                            }
                        ]
                    }
                }
            }
            rt2 = harness.ensure_runtime(accelerator="T4")
            self.assertEqual(rt2, "runtimes/owned-t4")
            self.assertTrue(harness._owns_runtime)
            self.assertEqual(mock_list.call_count, 1)

        mock_del_rt.assert_called_once_with("runtimes/owned-t4", allow_missing=True)

    @patch("colab_mcp.mcp_client.ColabMCPClient.create_runtime")
    @patch("colab_mcp.mcp_client.ColabMCPClient.list_runtimes")
    def test_harness_ensure_runtime_skips_unhealthy_states(self, mock_list, mock_create):
        mock_list.return_value = {
            "result": {
                "structuredContent": {
                    "runtimes": [
                        {
                            "name": "runtimes/deleting-t4",
                            "state": "DELETING",
                            "runtimeSpec": {
                                "variant": "VARIANT_GPU",
                                "accelerator": "T4",
                                "shape": "SHAPE_STANDARD",
                            },
                        },
                        {
                            "name": "runtimes/failed-t4",
                            "state": "FAILED",
                            "runtimeSpec": {
                                "variant": "VARIANT_GPU",
                                "accelerator": "T4",
                                "shape": "SHAPE_STANDARD",
                            },
                        },
                    ]
                }
            }
        }
        mock_create.return_value = {
            "result": {"structuredContent": {"name": "runtimes/fresh-t4"}}
        }
        harness = ColabAgentHarness(access_token="fake-token")
        rt = harness.ensure_runtime(accelerator="T4", reuse_existing=True)
        self.assertEqual(rt, "runtimes/fresh-t4")
        self.assertTrue(harness._owns_runtime)
        mock_create.assert_called_once()

    @patch("colab_mcp.mcp_client.ColabMCPClient.execute_code")
    @patch("colab_mcp.mcp_client.ColabMCPClient.create_session")
    @patch("colab_mcp.mcp_client.ColabMCPClient.create_runtime")
    @patch("colab_mcp.mcp_client.ColabMCPClient.list_runtimes")
    def test_sync_and_run_preserves_accelerator_and_shape(
        self, mock_list, mock_create_rt, mock_create_sess, mock_exec
    ):
        mock_list.return_value = {"result": {"structuredContent": {"runtimes": []}}}
        mock_create_rt.return_value = {
            "result": {"structuredContent": {"name": "runtimes/a100-hm"}}
        }
        mock_create_sess.return_value = {
            "result": {"structuredContent": {"name": "runtimes/a100-hm/sessions/s-1"}}
        }
        mock_exec.return_value = {
            "result": {"structuredContent": {"stdout": "done\n", "stderr": ""}}
        }

        harness = ColabAgentHarness(access_token="fake-token", default_accelerator="T4")
        res = execute_agent_tool(
            harness,
            "colab_sync_and_run",
            {"code": "print('hi')", "accelerator": "A100", "shape": "SHAPE_HIGHMEM"},
        )
        self.assertEqual(res["status"], "SUCCESS")
        mock_create_rt.assert_called_once()
        sent_spec = mock_create_rt.call_args.kwargs["spec"]
        self.assertEqual(sent_spec["accelerator"], "A100")
        self.assertEqual(sent_spec["shape"], "SHAPE_HIGHMEM")

        # ツールスキーマにも shape が定義されていることを確認
        sync_def = next(
            t for t in get_agent_tool_definitions() if t["name"] == "colab_sync_and_run"
        )
        self.assertIn("shape", sync_def["parameters"]["properties"])

    @patch("time.sleep", return_value=None)
    @patch("colab_mcp.mcp_client.ColabMCPClient.create_session")
    @patch("colab_mcp.mcp_client.ColabMCPClient.execute_code")
    def test_harness_retries_timeout_and_url_errors(
        self, mock_exec, mock_create_sess, _mock_sleep
    ):
        mock_create_sess.side_effect = [
            urllib.error.URLError("temporary dns failure"),
            {"result": {"structuredContent": {"name": "runtimes/rt-1/sessions/s-1"}}},
        ]
        mock_exec.side_effect = [
            TimeoutError("read timed out"),
            {"result": {"structuredContent": {"stdout": "ok\n", "stderr": ""}}},
        ]

        harness = ColabAgentHarness(access_token="fake-token", timeout=30)
        harness.active_runtime = "runtimes/rt-1"
        self.assertEqual(harness.client.timeout, 30)
        res = harness.execute("print('ok')", timeout_retries=2, idempotent=True)
        self.assertEqual(res["status"], "SUCCESS")
        self.assertEqual(res["attempts"], 2)
        self.assertEqual(mock_create_sess.call_count, 2)
        self.assertEqual(
            mock_exec.call_args_list[0].kwargs["execution_id"],
            mock_exec.call_args_list[1].kwargs["execution_id"],
        )

        # リトライ枯渇時は例外を投げず UNKNOWN 辞書を返す
        mock_exec.side_effect = TimeoutError("still timed out")
        res_fail = harness.execute("print('fail')", timeout_retries=1, idempotent=True)
        self.assertEqual(res_fail["status"], "UNKNOWN")
        self.assertEqual(res_fail["failure_phase"], "maybe_sent")
        self.assertEqual(res_fail["error"]["name"], "TimeoutError")
        self.assertEqual(res_fail["attempts"], 2)
        self.assertTrue(res_fail["retryable"])

    def test_harness_allowed_local_dir_sandbox(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            allowed = os.path.join(tmpdir, "work")
            outside = os.path.join(tmpdir, "secret.txt")
            os.makedirs(allowed)
            with open(outside, "w", encoding="utf-8") as f:
                f.write("secret")
            inside = os.path.join(allowed, "data.txt")
            with open(inside, "w", encoding="utf-8") as f:
                f.write("ok")
            link = os.path.join(allowed, "escape_link")
            os.symlink(outside, link)

            harness = ColabAgentHarness(
                access_token="fake-token", allowed_local_dir=allowed
            )
            self.assertEqual(harness._validate_local_path(inside), os.path.realpath(inside))
            with self.assertRaises(ValueError):
                harness.sync_and_run(
                    "pass", upload_files={os.path.join(allowed, "..", "secret.txt"): "content/s"}
                )
            with self.assertRaises(ValueError):
                harness.sync_and_run("pass", upload_files={link: "content/s"})
            with self.assertRaises(ValueError):
                harness.sync_and_run("pass", download_files={"content/x": outside})

    @patch("time.sleep", return_value=None)
    @patch("colab_mcp.mcp_client.ColabMCPClient.list_runtimes")
    @patch("colab_mcp.mcp_client.ColabMCPClient.create_runtime")
    def test_harness_accelerator_fallback_on_503_and_no_fallback_on_403(
        self, mock_create, mock_list, mock_sleep
    ):
        """HTTP 503 では次候補へフォールバックし、非容量エラー（HTTP 403）では即時失敗することを検証する。"""
        mock_list.return_value = {"result": {"structuredContent": {"runtimes": []}}}
        mock_create.side_effect = [
            RuntimeError("Colab MCP call failed [HTTP 503]: UNAVAILABLE"),
            {"result": {"structuredContent": {"name": "runtimes/a100-rt"}}},
        ]
        harness = ColabAgentHarness(access_token="fake-token")
        rt = harness.ensure_runtime(
            accelerator="G4,A100,L4,T4", shape="SHAPE_HIGHMEM"
        )
        self.assertEqual(rt, "runtimes/a100-rt")
        self.assertEqual(mock_create.call_count, 2)
        self.assertEqual(mock_create.call_args_list[0].kwargs["spec"]["accelerator"], "G4")
        self.assertEqual(mock_create.call_args_list[1].kwargs["spec"]["accelerator"], "A100")
        mock_sleep.assert_called_once_with(2.0)

        # HTTP 403 はフォールバック対象外
        mock_create.reset_mock()
        mock_create.side_effect = [
            RuntimeError("Colab MCP call failed [HTTP 403]: PERMISSION_DENIED")
        ]
        with self.assertRaises(RuntimeError) as ctx:
            harness.ensure_runtime(
                accelerator="G4,A100", shape="SHAPE_HIGHMEM", reuse_existing=False
            )
        self.assertIn("403", str(ctx.exception))
        self.assertEqual(mock_create.call_count, 1)

    @patch("colab_mcp.mcp_client.ColabMCPClient.list_runtime_specs")
    @patch("colab_mcp.mcp_client.ColabMCPClient.list_runtimes")
    @patch("colab_mcp.mcp_client.ColabMCPClient.create_runtime")
    def test_harness_validate_spec_skips_ineligible_candidates(
        self, mock_create, mock_list, mock_specs
    ):
        mock_list.return_value = {"result": {"structuredContent": {"runtimes": []}}}
        mock_specs.return_value = {
            "result": {
                "structuredContent": {
                    "runtimeSpecs": [
                        {
                            "eligible": False,
                            "key": {"variant": "VARIANT_GPU", "accelerator": "G4", "shape": "SHAPE_STANDARD"},
                        },
                        {
                            "eligible": True,
                            "key": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"},
                        },
                    ]
                }
            }
        }
        mock_create.return_value = {
            "result": {"structuredContent": {"name": "runtimes/l4-rt"}}
        }
        harness = ColabAgentHarness(access_token="fake-token", validate_spec=True)
        rt = harness.ensure_runtime(accelerators=["G4", "L4"])
        self.assertEqual(rt, "runtimes/l4-rt")
        mock_create.assert_called_once()
        self.assertEqual(mock_create.call_args.kwargs["spec"]["accelerator"], "L4")

        # 全候補が非対象なら ValueError
        with self.assertRaises(ValueError):
            harness.ensure_runtime(accelerators=["G4", "H100"], reuse_existing=False)

    def test_harness_probe_hardware_parses_noisy_stdout_and_caches(self):
        harness = ColabAgentHarness(access_token="fake-token")
        harness.active_runtime = "runtimes/rt-1"
        noisy = (
            "WARNING: some unrelated stderr or banner\n"
            '__COLAB_HW_PROBE__:{"gpu_name": "NVIDIA L4", "gpu_count": 1, '
            '"vram_mib": 23034, "vram_gb": 22.49, "ram_gb": 52.96, '
            '"gpus": [{"name": "NVIDIA L4", "vram_mib": 23034}]}\n'
            "trailing log line\n"
        )
        # 名前空間を汚さない自己削除関数ラッパーになっていること
        self.assertIn("def __colab_hw_probe():", harness._HARDWARE_PROBE_CODE)
        self.assertIn("del __colab_hw_probe", harness._HARDWARE_PROBE_CODE)

        with patch.object(
            harness, "execute", return_value={"status": "SUCCESS", "stdout": noisy}
        ) as mock_exec:
            p1 = harness.probe_hardware()
            p2 = harness.probe_hardware()
            self.assertEqual(p1["gpu_name"], "NVIDIA L4")
            self.assertEqual(p1["vram_gb"], 22.49)
            self.assertEqual(p1, p2)
            mock_exec.assert_called_once()

            harness.probe_hardware(force=True)
            self.assertEqual(mock_exec.call_count, 2)

    @patch("colab_mcp.mcp_client.ColabMCPClient.delete_runtime")
    @patch("colab_mcp.mcp_client.ColabMCPClient.list_runtimes")
    @patch("colab_mcp.mcp_client.ColabMCPClient.create_runtime")
    def test_harness_min_vram_gb_guard_tears_down_on_40gb_a100(
        self, mock_create, mock_list, mock_delete
    ):
        """A100 40GB が割り当てられた際、min_vram_gb=48 未達なら即 teardown して失敗することを検証する。"""
        mock_list.return_value = {"result": {"structuredContent": {"runtimes": []}}}
        mock_create.return_value = {
            "result": {"structuredContent": {"name": "runtimes/a100-40g"}}
        }
        harness = ColabAgentHarness(access_token="fake-token")
        probe_out = (
            '__COLAB_HW_PROBE__:{"gpu_name": "NVIDIA A100-SXM4-40GB", '
            '"gpu_count": 1, "vram_mib": 40960, "vram_gb": 40.0, "ram_gb": 83.47, '
            '"gpus": [{"name": "NVIDIA A100-SXM4-40GB", "vram_mib": 40960}]}'
        )
        with (
            patch.object(
                harness, "execute", return_value={"status": "SUCCESS", "stdout": probe_out}
            ),
            self.assertRaises(RuntimeError) as ctx,
        ):
            harness.ensure_runtime(accelerator="A100", min_vram_gb=48.0)

        self.assertIn("40.0 GB VRAM", str(ctx.exception))
        mock_delete.assert_called_once_with("runtimes/a100-40g", allow_missing=True)
        self.assertIsNone(harness.active_runtime)
        self.assertIsNone(harness.active_runtime_spec)
        self.assertIsNone(harness.last_hardware_probe)

    @patch("colab_mcp.mcp_client.ColabMCPClient.delete_runtime")
    @patch("colab_mcp.mcp_client.ColabMCPClient.list_runtimes")
    @patch("colab_mcp.mcp_client.ColabMCPClient.create_runtime")
    def test_harness_skips_unowned_low_vram_runtime_and_provisions_new(
        self, mock_create, mock_list, mock_delete
    ):
        """reuse_existing=True で既存未所有ランタイムが min_vram_gb 未達なら削除せずスキップし新規確保する。"""
        mock_list.return_value = {
            "result": {
                "structuredContent": {
                    "runtimes": [
                        {
                            "name": "runtimes/shared-t4",
                            "state": "RUNNING",
                            "runtimeSpec": {
                                "variant": "VARIANT_GPU",
                                "accelerator": "T4",
                                "shape": "SHAPE_STANDARD",
                            },
                        }
                    ]
                }
            }
        }
        mock_create.return_value = {
            "result": {"structuredContent": {"name": "runtimes/new-a100-80g"}}
        }
        t4_probe = (
            '__COLAB_HW_PROBE__:{"gpu_name": "Tesla T4", "gpu_count": 1, '
            '"vram_mib": 15360, "vram_gb": 15.0, "ram_gb": 12.68, '
            '"gpus": [{"name": "Tesla T4", "vram_mib": 15360}]}'
        )
        a100_probe = (
            '__COLAB_HW_PROBE__:{"gpu_name": "NVIDIA A100-SXM4-80GB", "gpu_count": 1, '
            '"vram_mib": 81920, "vram_gb": 80.0, "ram_gb": 167.0, '
            '"gpus": [{"name": "NVIDIA A100-SXM4-80GB", "vram_mib": 81920}]}'
        )
        harness = ColabAgentHarness(access_token="fake-token")
        with patch.object(
            harness,
            "execute",
            side_effect=[
                {"status": "SUCCESS", "stdout": t4_probe},
                {"status": "SUCCESS", "stdout": a100_probe},
            ],
        ):
            rt = harness.ensure_runtime(
                accelerators=["T4", "A100"], min_vram_gb=48.0, reuse_existing=True
            )
        self.assertEqual(rt, "runtimes/new-a100-80g")
        self.assertTrue(harness._owns_runtime)
        mock_delete.assert_not_called()
        mock_create.assert_called_once()

    @patch("colab_mcp.mcp_client.ColabMCPClient.create_runtime")
    def test_harness_reuse_existing_false_ignores_active_runtime(self, mock_create):
        mock_create.return_value = {
            "result": {"structuredContent": {"name": "runtimes/fresh-t4"}}
        }
        harness = ColabAgentHarness(access_token="fake-token")
        harness.active_runtime = "runtimes/old-t4"
        harness.active_runtime_spec = {
            "variant": "VARIANT_GPU",
            "accelerator": "T4",
            "shape": "SHAPE_STANDARD",
        }
        rt = harness.ensure_runtime(accelerator="T4", reuse_existing=False)
        self.assertEqual(rt, "runtimes/fresh-t4")
        mock_create.assert_called_once()

    def test_execute_agent_tool_forwards_fallback_and_min_vram(self):
        harness = ColabAgentHarness(access_token="fake-token")
        with (
            patch.object(harness, "ensure_runtime", return_value="runtimes/rt-1") as mock_ensure,
            patch.object(harness, "execute", return_value={"status": "SUCCESS", "output": "ok"}),
            patch.object(harness, "sync_and_run", return_value={"status": "SUCCESS", "output": "ok"}) as mock_sync,
        ):
            execute_agent_tool(
                harness,
                "colab_run_code",
                {
                    "code": "print(1)",
                    "accelerator": "G4",
                    "fallback_accelerators": ["A100", "L4"],
                    "min_vram_gb": 20.0,
                },
            )
            mock_ensure.assert_called_once_with(
                accelerator="G4",
                shape="SHAPE_STANDARD",
                accelerators=["A100", "L4"],
                min_vram_gb=20.0,
            )

            execute_agent_tool(
                harness,
                "colab_sync_and_run",
                {
                    "code": "print(2)",
                    "accelerator": "A100",
                    "shape": "SHAPE_HIGHMEM",
                    "fallback_accelerators": ["L4", "T4"],
                    "min_vram_gb": 48.0,
                },
            )
            mock_sync.assert_called_once_with(
                code="print(2)",
                upload_files=None,
                download_files=None,
                accelerator="A100",
                shape="SHAPE_HIGHMEM",
                accelerators=["L4", "T4"],
                min_vram_gb=48.0,
            )

    @patch("time.sleep", return_value=None)
    @patch("colab_mcp.mcp_client.ColabMCPClient.create_session")
    @patch("colab_mcp.mcp_client.ColabMCPClient.execute_code")
    def test_execute_not_sent_retries_even_when_non_idempotent(
        self, mock_exec, mock_create_sess, _mock_sleep
    ):
        mock_create_sess.return_value = {
            "result": {"structuredContent": {"name": "runtimes/rt-1/sessions/s-1"}}
        }
        mock_exec.side_effect = [
            urllib.error.URLError(socket.gaierror(-2, "name or service not known")),
            urllib.error.URLError(ConnectionRefusedError("connection refused")),
            {"result": {"structuredContent": {"stdout": "ok\n", "stderr": ""}}},
        ]
        harness = ColabAgentHarness(access_token="fake-token")
        harness.active_runtime = "runtimes/rt-1"
        res = harness.execute("print('ok')", timeout_retries=2, idempotent=False)
        self.assertEqual(res["status"], "SUCCESS")
        self.assertEqual(res["attempts"], 3)
        self.assertIsNone(res["failure_phase"])
        self.assertFalse(res["retryable"])
        self.assertIsNone(res["probe_result"])
        ids = [c.kwargs["execution_id"] for c in mock_exec.call_args_list]
        self.assertEqual(len(set(ids)), 1)

    @patch("time.sleep", return_value=None)
    @patch("colab_mcp.mcp_client.ColabMCPClient.create_session")
    @patch("colab_mcp.mcp_client.ColabMCPClient.execute_code")
    def test_execute_401_refreshes_token_and_retries_as_not_sent(
        self, mock_exec, mock_create_sess, _mock_sleep
    ):
        mock_create_sess.return_value = {
            "result": {"structuredContent": {"name": "runtimes/rt-1/sessions/s-1"}}
        }
        mock_exec.side_effect = [
            HTTPStatusError(401, "expired", "Colab MCP call failed [HTTP 401]: expired"),
            {"result": {"structuredContent": {"stdout": "after refresh\n", "stderr": ""}}},
        ]
        with patch.object(ColabConfig, "get_token", side_effect=["stale-tok", "fresh-tok"]) as mock_tok:
            harness = ColabAgentHarness()
            harness.active_runtime = "runtimes/rt-1"
            res = harness.execute("print('ok')", idempotent=False)
        self.assertEqual(res["status"], "SUCCESS")
        self.assertEqual(res["attempts"], 2)
        self.assertEqual(mock_tok.call_args_list[-1].kwargs.get("force_refresh"), True)

    @patch("time.sleep", return_value=None)
    @patch("colab_mcp.mcp_client.ColabMCPClient.create_session")
    @patch("colab_mcp.mcp_client.ColabMCPClient.execute_code")
    def test_execute_maybe_sent_does_not_retry_by_default(
        self, mock_exec, mock_create_sess, _mock_sleep
    ):
        mock_create_sess.return_value = {
            "result": {"structuredContent": {"name": "runtimes/rt-1/sessions/s-1"}}
        }
        harness = ColabAgentHarness(access_token="fake-token")
        harness.active_runtime = "runtimes/rt-1"
        for err in (TimeoutError("read timed out"), BrokenPipeError("broken pipe")):
            mock_exec.reset_mock()
            mock_exec.side_effect = err
            res = harness.execute("print('mutate')")
            self.assertEqual(res["status"], "UNKNOWN")
            self.assertEqual(res["failure_phase"], "maybe_sent")
            self.assertEqual(res["attempts"], 1)
            self.assertFalse(res["retryable"])
            self.assertIsNone(res["probe_result"])
            self.assertEqual(mock_exec.call_count, 1)

    @patch("urllib.request.urlopen")
    def test_http_and_jupyter_proxy_response_partial_typed_error_no_reput(
        self, mock_urlopen
    ):
        # _http.request_with_auth_retry wraps IncompleteRead with partial_bytes
        mock_resp = MagicMock()
        mock_resp.read.side_effect = http.client.IncompleteRead(b"partial", expected=100)
        mock_urlopen.return_value.__enter__.return_value = mock_resp
        with self.assertRaises(TransportError) as ctx:
            request_with_auth_retry("https://colaboratory.googleapis.com/mcp", method="POST")
        self.assertEqual(ctx.exception.phase, "response_partial")
        self.assertEqual(ctx.exception.partial_bytes, 7)

        # RemoteDisconnected and ConnectionResetError also map to response_partial
        for exc in (http.client.RemoteDisconnected("closed"), ConnectionResetError("reset")):
            mock_resp.read.side_effect = exc
            with self.assertRaises(TransportError) as ctx2:
                request_with_auth_retry("https://colaboratory.googleapis.com/mcp", method="POST")
            self.assertEqual(ctx2.exception.phase, "response_partial")

        # JupyterProxy._put_file_chunk must NOT auto-re-PUT on response_partial
        mock_urlopen.reset_mock()
        mock_resp.read.side_effect = http.client.IncompleteRead(b"1234", expected=50)
        with self.assertRaises(TransportError) as ctx3:
            JupyterProxy._put_file_chunk(
                "https://rt.colab.google.com/api/contents/content/a.bin",
                "tok",
                b"payload",
                None,
                timeout=30,
            )
        self.assertEqual(ctx3.exception.phase, "response_partial")
        self.assertEqual(ctx3.exception.partial_bytes, 4)
        self.assertEqual(mock_urlopen.call_count, 1)

    @patch("time.sleep", return_value=None)
    @patch("colab_mcp.mcp_client.ColabMCPClient.create_session")
    @patch("colab_mcp.mcp_client.ColabMCPClient.execute_code")
    def test_execute_response_partial_never_returns_success(
        self, mock_exec, mock_create_sess, _mock_sleep
    ):
        mock_create_sess.return_value = {
            "result": {"structuredContent": {"name": "runtimes/rt-1/sessions/s-1"}}
        }
        harness = ColabAgentHarness(access_token="fake-token")
        harness.active_runtime = "runtimes/rt-1"

        mock_exec.side_effect = TransportError(
            "incomplete response",
            phase="response_partial",
            partial_bytes=7,
        )
        res = harness.execute("print('side_effect')")
        self.assertEqual(res["status"], "UNKNOWN")
        self.assertEqual(res["failure_phase"], "response_partial")
        self.assertEqual(res["attempts"], 1)
        self.assertFalse(res["retryable"])
        self.assertEqual(res["error"]["partial_bytes"], 7)

        mock_exec.side_effect = http.client.IncompleteRead(b"abcde", expected=20)
        res2 = harness.execute("print('side_effect')")
        self.assertEqual(res2["status"], "UNKNOWN")
        self.assertEqual(res2["failure_phase"], "response_partial")
        self.assertEqual(res2["error"]["partial_bytes"], 5)

    @patch("time.sleep", return_value=None)
    @patch("colab_mcp.mcp_client.ColabMCPClient.create_session")
    @patch("colab_mcp.mcp_client.ColabMCPClient.execute_code")
    def test_execute_server_error_unknown_vs_explicit_unexecuted(
        self, mock_exec, mock_create_sess, _mock_sleep
    ):
        mock_create_sess.return_value = {
            "result": {"structuredContent": {"name": "runtimes/rt-1/sessions/s-1"}}
        }
        harness = ColabAgentHarness(access_token="fake-token")
        harness.active_runtime = "runtimes/rt-1"

        for code in (429, 502, 503, 504):
            mock_exec.reset_mock()
            mock_exec.side_effect = HTTPStatusError(
                code, "temporary error", f"Colab MCP call failed [HTTP {code}]: temporary error"
            )
            res = harness.execute("print('x')")
            self.assertEqual(res["status"], "UNKNOWN")
            self.assertEqual(res["failure_phase"], "server_error")
            self.assertFalse(res["retryable"])
            self.assertEqual(res["attempts"], 1)

        for body in ("request was not executed", "キュー投入前に未実行で拒否"):
            mock_exec.reset_mock()
            mock_exec.side_effect = HTTPStatusError(
                503, body, f"Colab MCP call failed [HTTP 503]: {body}"
            )
            res = harness.execute("print('x')")
            self.assertEqual(res["status"], "ERROR")
            self.assertEqual(res["failure_phase"], "server_error")
            self.assertTrue(res["retryable"])
            self.assertEqual(res["attempts"], 1)

    @patch("time.sleep", return_value=None)
    @patch("colab_mcp.mcp_client.ColabMCPClient.create_session")
    @patch("colab_mcp.mcp_client.ColabMCPClient.execute_code")
    def test_execute_probe_hook_semantics(
        self, mock_exec, mock_create_sess, _mock_sleep
    ):
        mock_create_sess.return_value = {
            "result": {"structuredContent": {"name": "runtimes/rt-1/sessions/s-1"}}
        }
        harness = ColabAgentHarness(access_token="fake-token")
        harness.active_runtime = "runtimes/rt-1"

        # probe() returns False -> retry ONCE with NEW execution_id
        seen_ids = []

        def probe_false(eid):
            seen_ids.append(eid)
            return False

        mock_exec.side_effect = [
            TimeoutError("read timed out"),
            {"result": {"structuredContent": {"stdout": "retried once\n", "stderr": ""}}},
        ]
        res_retry = harness.execute("print('job')", probe=probe_false)
        self.assertEqual(res_retry["status"], "SUCCESS")
        self.assertEqual(res_retry["attempts"], 2)
        self.assertIs(res_retry["probe_result"], False)
        exec_id_1 = mock_exec.call_args_list[0].kwargs["execution_id"]
        exec_id_2 = mock_exec.call_args_list[1].kwargs["execution_id"]
        self.assertNotEqual(exec_id_1, exec_id_2)
        self.assertEqual(seen_ids, [exec_id_1])
        self.assertEqual(res_retry["execution_id"], exec_id_2)

        # probe() returns False then second attempt also fails -> no second probe, UNKNOWN
        probe_calls = []

        def probe_false_once():
            probe_calls.append(True)
            return False

        mock_exec.reset_mock()
        mock_exec.side_effect = [
            TimeoutError("first timeout"),
            TimeoutError("second timeout"),
        ]
        res_double_fail = harness.execute("print('job')", probe=probe_false_once)
        self.assertEqual(res_double_fail["status"], "UNKNOWN")
        self.assertEqual(res_double_fail["attempts"], 2)
        self.assertIs(res_double_fail["probe_result"], False)
        self.assertEqual(len(probe_calls), 1)
        self.assertNotEqual(
            mock_exec.call_args_list[0].kwargs["execution_id"],
            mock_exec.call_args_list[1].kwargs["execution_id"],
        )

        # probe() returning True, None, or raising -> fail-closed, no retry
        for probe_fn, expected_probe_res in (
            (lambda: True, True),
            (lambda: None, None),
            (lambda: (_ for _ in ()).throw(RuntimeError("probe boom")), None),
        ):
            mock_exec.reset_mock()
            mock_exec.side_effect = TimeoutError("read timed out")
            res_closed = harness.execute("print('job')", probe=probe_fn)
            self.assertEqual(res_closed["status"], "UNKNOWN")
            self.assertEqual(res_closed["failure_phase"], "maybe_sent")
            self.assertEqual(res_closed["attempts"], 1)
            self.assertFalse(res_closed["retryable"])
            self.assertIs(res_closed["probe_result"], expected_probe_res)
            self.assertEqual(mock_exec.call_count, 1)

    @patch("time.sleep", return_value=None)
    @patch("urllib.request.urlopen")
    @patch("colab_mcp.mcp_client.ColabMCPClient.create_session")
    @patch("colab_mcp.mcp_client.ColabMCPClient.execute_code")
    def test_unknown_url_error_defaults_to_maybe_sent_fail_closed(
        self, mock_exec, mock_create_sess, mock_urlopen, _mock_sleep
    ):
        mock_create_sess.return_value = {
            "result": {"structuredContent": {"name": "runtimes/rt-1/sessions/s-1"}}
        }
        harness = ColabAgentHarness(access_token="fake-token")
        harness.active_runtime = "runtimes/rt-1"

        for err in (
            urllib.error.URLError("unknown transport error"),
            urllib.error.URLError(OSError(99, "unknown")),
        ):
            self.assertEqual(classify_url_error_phase(err), "maybe_sent")

            mock_urlopen.side_effect = err
            with self.assertRaises(TransportError) as ctx:
                request_with_auth_retry(
                    "https://colaboratory.googleapis.com/mcp", method="POST"
                )
            self.assertEqual(ctx.exception.phase, "maybe_sent")

            mock_exec.reset_mock()
            mock_exec.side_effect = err
            res = harness.execute("print('mutate')", idempotent=False)
            self.assertEqual(res["status"], "UNKNOWN")
            self.assertEqual(res["failure_phase"], "maybe_sent")
            self.assertEqual(res["attempts"], 1)
            self.assertFalse(res["retryable"])
            self.assertEqual(mock_exec.call_count, 1)

    @patch("time.sleep", return_value=None)
    @patch("colab_mcp.mcp_client.ColabMCPClient.list_runtimes")
    @patch("colab_mcp.mcp_client.ColabMCPClient.create_runtime")
    def test_ensure_runtime_aborts_and_opens_circuit_on_outcome_5(
        self, mock_create, mock_list, mock_sleep
    ):
        mock_list.return_value = {"result": {"structuredContent": {"runtimes": []}}}
        mock_create.side_effect = AccountRestrictedError(
            'Colab MCP call failed [HTTP 503]: {"outcome": 5}',
            http_status=503,
            body='{"outcome": 5}',
            reason="account_restricted",
        )
        harness = ColabAgentHarness(access_token="fake-token")
        with self.assertRaises(AccountRestrictedError) as ctx:
            harness.ensure_runtime(accelerator="G4,A100,L4,T4")
        self.assertTrue(ctx.exception.circuit_open)
        self.assertTrue(harness.circuit_open)
        self.assertEqual(mock_create.call_count, 1)
        mock_sleep.assert_not_called()

        # Subsequent call is blocked immediately by the open circuit breaker
        mock_create.reset_mock()
        with self.assertRaises(AccountRestrictedError) as ctx2:
            harness.ensure_runtime(accelerator="T4", reuse_existing=False)
        self.assertTrue(ctx2.exception.circuit_open)
        self.assertEqual(mock_create.call_count, 0)

        # Explicit reset allows retrying again
        harness.reset_circuit_breaker()
        self.assertFalse(harness.circuit_open)
        self.assertIsNone(harness.circuit_reason)
        mock_create.side_effect = [
            {"result": {"structuredContent": {"name": "runtimes/t4-ok"}}}
        ]
        rt = harness.ensure_runtime(accelerator="T4", reuse_existing=False)
        self.assertEqual(rt, "runtimes/t4-ok")
        self.assertEqual(mock_create.call_count, 1)

    @patch("time.sleep", return_value=None)
    @patch("colab_mcp.mcp_client.ColabMCPClient.list_runtimes")
    @patch("colab_mcp.mcp_client.ColabMCPClient.create_runtime")
    def test_ensure_runtime_trips_circuit_after_consecutive_503(
        self, mock_create, mock_list, mock_sleep
    ):
        mock_list.return_value = {"result": {"structuredContent": {"runtimes": []}}}
        mock_create.side_effect = RuntimeError(
            "Colab MCP call failed [HTTP 503]: UNAVAILABLE"
        )
        harness = ColabAgentHarness(
            access_token="fake-token",
            fallback_delay_seconds=1.5,
            max_consecutive_503=2,
        )
        with self.assertRaises(AccountRestrictedError) as ctx:
            harness.ensure_runtime(accelerator="G4,A100,L4,T4")
        self.assertTrue(ctx.exception.circuit_open)
        self.assertTrue(harness.circuit_open)
        self.assertEqual(mock_create.call_count, 2)
        mock_sleep.assert_called_once_with(1.5)

    @patch("time.sleep", return_value=None)
    @patch("colab_mcp.mcp_client.ColabMCPClient.create_session")
    @patch("colab_mcp.mcp_client.ColabMCPClient.execute_code")
    def test_ensure_session_and_execute_do_not_retry_on_account_restriction(
        self, mock_exec, mock_create_sess, mock_sleep
    ):
        # ensure_session must not retry on AccountRestrictedError
        harness = ColabAgentHarness(access_token="fake-token")
        harness.active_runtime = "runtimes/rt-1"
        mock_create_sess.side_effect = AccountRestrictedError(
            'Colab MCP call failed [HTTP 503]: {"outcome": 5}',
            http_status=503,
            body='{"outcome": 5}',
            reason="account_restricted",
        )
        res_sess = harness.execute("print('x')", idempotent=True)
        self.assertEqual(res_sess["status"], "ERROR")
        self.assertFalse(res_sess["retryable"])
        self.assertTrue(res_sess["error"]["account_restricted"])
        self.assertTrue(res_sess["error"]["circuit_open"])
        self.assertEqual(mock_create_sess.call_count, 1)
        mock_sleep.assert_not_called()

        # execute(..., idempotent=True) must not retry on AccountRestrictedError
        harness2 = ColabAgentHarness(access_token="fake-token")
        harness2.active_runtime = "runtimes/rt-1"
        mock_create_sess.reset_mock()
        mock_create_sess.side_effect = None
        mock_create_sess.return_value = {
            "result": {"structuredContent": {"name": "runtimes/rt-1/sessions/s-1"}}
        }
        mock_exec.side_effect = AccountRestrictedError(
            "Colab MCP call failed [HTTP 503]: DENYLISTED",
            http_status=503,
            body="DENYLISTED",
            reason="account_restricted",
        )
        res_exec = harness2.execute("print('x')", idempotent=True)
        self.assertEqual(res_exec["status"], "ERROR")
        self.assertEqual(res_exec["failure_phase"], "server_error")
        self.assertFalse(res_exec["retryable"])
        self.assertTrue(res_exec["error"]["account_restricted"])
        self.assertTrue(res_exec["error"]["circuit_open"])
        self.assertTrue(harness2.circuit_open)
        self.assertEqual(mock_exec.call_count, 1)
        mock_sleep.assert_not_called()

    @patch("time.sleep", return_value=None)
    @patch("colab_mcp.mcp_client.ColabMCPClient.delete_session")
    @patch("colab_mcp.mcp_client.ColabMCPClient.delete_runtime")
    def test_teardown_does_not_retry_on_account_restriction(
        self, mock_del_rt, mock_del_sess, mock_sleep
    ):
        err = AccountRestrictedError(
            "Colab MCP call failed [HTTP 503]: DENYLISTED",
            http_status=503,
            body="DENYLISTED",
            reason="account_restricted",
        )
        mock_del_sess.side_effect = err
        mock_del_rt.side_effect = err
        harness = ColabAgentHarness(access_token="fake-token")
        harness.active_session = "runtimes/rt-1/sessions/s-1"
        harness.active_runtime = "runtimes/rt-1"
        harness._owns_runtime = True

        result = harness.teardown(retries=2)
        self.assertEqual(mock_del_sess.call_count, 1)
        self.assertEqual(mock_del_rt.call_count, 1)
        self.assertEqual(len(result["errors"]), 2)
        mock_sleep.assert_not_called()

    @patch("colab_mcp.mcp_client.ColabMCPClient.create_session")
    @patch("colab_mcp.mcp_client.ColabMCPClient.execute_code")
    def test_execute_does_not_false_positive_on_user_code_output(
        self, mock_exec, mock_create_sess
    ):
        mock_create_sess.return_value = {
            "result": {"structuredContent": {"name": "runtimes/rt-1/sessions/s-1"}}
        }
        harness = ColabAgentHarness(access_token="fake-token")
        harness.active_runtime = "runtimes/rt-1"

        # 1) stderr containing "outcome: 5" / "policy violation" -> normal SUCCESS
        mock_exec.return_value = {
            "result": {
                "structuredContent": {
                    "stdout": "",
                    "stderr": "debug log: outcome: 5 and policy violation",
                }
            }
        }
        res_ok = harness.execute("print('ok')")
        self.assertEqual(res_ok["status"], "SUCCESS")
        self.assertFalse(harness.circuit_open)

        # 2) executionError containing "policy violation" -> normal ERROR without restriction
        mock_exec.return_value = {
            "result": {
                "structuredContent": {
                    "executionError": {
                        "name": "ValueError",
                        "value": "policy violation in user dataset",
                        "traceback": [],
                    }
                }
            }
        }
        res_pyerr = harness.execute("raise ValueError('policy violation')")
        self.assertEqual(res_pyerr["status"], "ERROR")
        self.assertNotIn("account_restricted", res_pyerr["error"])
        self.assertFalse(harness.circuit_open)

        # 3) MCP result.isError with user-code text -> plain ERROR, no circuit trip
        mock_exec.return_value = {
            "result": {
                "isError": True,
                "content": [{"type": "text", "text": "policy violation / outcome: 5"}],
            }
        }
        res_is_err = harness.execute("print('x')")
        self.assertEqual(res_is_err["status"], "ERROR")
        self.assertFalse(res_is_err["retryable"])
        self.assertNotIn("account_restricted", res_is_err["error"])
        self.assertFalse(harness.circuit_open)

        # 4) Top-level JSON-RPC error with DENYLISTED -> DOES trip circuit breaker
        mock_exec.return_value = {
            "error": {"code": -32000, "message": "Account DENYLISTED"}
        }
        res_rpc_err = harness.execute("print('x')")
        self.assertEqual(res_rpc_err["status"], "ERROR")
        self.assertFalse(res_rpc_err["retryable"])
        self.assertTrue(res_rpc_err["error"]["account_restricted"])
        self.assertTrue(res_rpc_err["error"]["circuit_open"])
        self.assertTrue(harness.circuit_open)

    @patch("time.sleep", return_value=None)
    @patch("colab_mcp.mcp_client.ColabMCPClient.list_runtimes")
    @patch("colab_mcp.mcp_client.ColabMCPClient.create_runtime")
    def test_consecutive_503_resets_after_successful_provision(
        self, mock_create, mock_list, _mock_sleep
    ):
        mock_list.return_value = {"result": {"structuredContent": {"runtimes": []}}}
        harness = ColabAgentHarness(
            access_token="fake-token",
            max_consecutive_503=2,
            fallback_delay_seconds=0.1,
        )
        # First call: 1x 503 then success -> counter resets to 0
        mock_create.side_effect = [
            RuntimeError("Colab MCP call failed [HTTP 503]: UNAVAILABLE"),
            {"result": {"structuredContent": {"name": "runtimes/a100-1"}}},
        ]
        rt1 = harness.ensure_runtime(accelerator="G4,A100", reuse_existing=False)
        self.assertEqual(rt1, "runtimes/a100-1")
        self.assertFalse(harness.circuit_open)

        # Second call: another single 503 then success must NOT trip circuit breaker
        mock_create.side_effect = [
            RuntimeError("Colab MCP call failed [HTTP 503]: UNAVAILABLE"),
            {"result": {"structuredContent": {"name": "runtimes/l4-1"}}},
        ]
        rt2 = harness.ensure_runtime(accelerator="G4,L4", reuse_existing=False)
        self.assertEqual(rt2, "runtimes/l4-1")
        self.assertFalse(harness.circuit_open)

    @patch("time.sleep", return_value=None)
    @patch("colab_mcp.mcp_client.ColabMCPClient.list_runtimes")
    @patch("colab_mcp.mcp_client.ColabMCPClient.create_runtime")
    def test_harness_negative_validation_and_zero_disables_only_503_counter(
        self, mock_create, mock_list, mock_sleep
    ):
        with self.assertRaises(ValueError):
            ColabAgentHarness(access_token="fake-token", max_consecutive_503=-1)
        with self.assertRaises(ValueError):
            ColabAgentHarness(access_token="fake-token", fallback_delay_seconds=-0.5)
        with self.assertRaises(ValueError):
            ColabAgentHarness(access_token="fake-token", fallback_delay_seconds=float("nan"))

        # max_consecutive_503=0 disables opaque 503 tripping
        mock_list.return_value = {"result": {"structuredContent": {"runtimes": []}}}
        mock_create.side_effect = [
            RuntimeError("Colab MCP call failed [HTTP 503]: UNAVAILABLE"),
            RuntimeError("Colab MCP call failed [HTTP 503]: UNAVAILABLE"),
            RuntimeError("Colab MCP call failed [HTTP 503]: UNAVAILABLE"),
            {"result": {"structuredContent": {"name": "runtimes/t4-ok"}}},
        ]
        harness = ColabAgentHarness(
            access_token="fake-token",
            max_consecutive_503=0,
            fallback_delay_seconds=0.1,
        )
        rt = harness.ensure_runtime(accelerator="G4,A100,L4,T4")
        self.assertEqual(rt, "runtimes/t4-ok")
        self.assertEqual(mock_create.call_count, 4)
        self.assertFalse(harness.circuit_open)

        # Explicit AccountRestrictedError STILL aborts immediately when max_consecutive_503=0
        mock_create.reset_mock()
        mock_sleep.reset_mock()
        mock_create.side_effect = AccountRestrictedError(
            "Colab MCP call failed [HTTP 503]: DENYLISTED",
            http_status=503,
            body="DENYLISTED",
            reason="account_restricted",
        )
        with self.assertRaises(AccountRestrictedError) as ctx:
            harness.ensure_runtime(accelerator="G4,A100,L4", reuse_existing=False)
        self.assertTrue(ctx.exception.circuit_open)
        self.assertTrue(harness.circuit_open)
        self.assertEqual(mock_create.call_count, 1)
        mock_sleep.assert_not_called()


if __name__ == "__main__":
    unittest.main()
