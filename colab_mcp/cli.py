"""Google Colab CLI: Command-Line Interface for Google Colab API & MCP.

Usage:
  colab-cli check
  colab-cli subscription
  colab-cli specs
  colab-cli runtimes list
  colab-cli runtimes create [--gpu ACCELERATOR | --tpu ACCELERATOR] [--shape SHAPE] [--id ID]
                            [--fallback-delay SECONDS] [--max-consecutive-503 N]
                            [--circuit-state-path PATH | --no-circuit-state]
                            [--circuit-cooldown SECONDS]
  colab-cli runtimes get RUNTIME_NAME
  colab-cli runtimes delete RUNTIME_NAME
  colab-cli sessions create RUNTIME_NAME [--id SESSION_ID]
  colab-cli sessions list RUNTIME_NAME
  colab-cli sessions delete SESSION_NAME
  colab-cli exec (--session SESSION | --runtime RUNTIME) (-c CODE | -f FILE) [--timeout SECONDS]
  colab-cli files upload RUNTIME_NAME LOCAL_FILE REMOTE_PATH [--verify]
  colab-cli files download RUNTIME_NAME REMOTE_PATH LOCAL_FILE
  colab-cli circuit (status | reset) [--circuit-state-path PATH] [--circuit-cooldown SECONDS]
  colab-cli agent run [--cpu | --gpu ACCELERATOR | --tpu ACCELERATOR] [--shape SHAPE]
                      [--min-vram-gb GB] [--validate-spec] [--teardown]
                      [--timeout SECONDS] [--fallback-delay SECONDS] [--max-consecutive-503 N]
                      [--circuit-state-path PATH | --no-circuit-state]
                      [--circuit-cooldown SECONDS]
                      (-c CODE | -f FILE)
  colab-cli agent tools [--format openai|anthropic|raw]
  colab-cli proxy
"""

import argparse
import json
import math
import os
import sys
import time
from typing import Optional

from .config import ColabConfig
from .errors import AccountRestrictedError, is_account_restriction_error
from .jupyter_proxy import JupyterProxy
from .mcp_client import ColabMCPClient
from .mcp_proxy import run_proxy
from .state import CircuitBreakerStore


def get_client(timeout: int = ColabConfig.DEFAULT_HTTP_TIMEOUT) -> ColabMCPClient:
    if not ColabConfig.get_token():
        sys.stderr.write(
            "Error: COLAB_API_TOKEN is not set and gcloud ADC is unavailable.\n"
            "Configure via one of the following:\n"
            f"  1. {ColabConfig.gcloud_login_command()}\n"
            "  2. export COLAB_API_TOKEN=$(gcloud auth application-default print-access-token)\n"
            "  3. Save COLAB_API_TOKEN=... in ~/.env.colab\n"
        )
        sys.exit(1)
    return ColabMCPClient(timeout=timeout)


def _print_json(data, show_secrets: bool = False) -> None:
    """既定で機密値（token 等）をマスクした上で JSON を整形出力する。"""
    out = data if show_secrets else ColabConfig.redact_secrets(data)
    print(json.dumps(out, indent=2, ensure_ascii=False))


def cmd_check(args):
    """Checks configuration status."""
    ok, msg = ColabConfig.verify()
    print("=" * 50)
    print(" Colab CLI Configuration Check")
    print("=" * 50)
    print(f"Status:  {'[OK]' if ok else '[ACTION REQUIRED]'}")
    print(f"Details: {msg}")
    if not ok and "missing" in msg:
        print("\nRecommended setup:")
        print(f"  {ColabConfig.gcloud_login_command()}")
        print("  export COLAB_API_TOKEN=$(gcloud auth application-default print-access-token)")


def _resolve_timeout(args) -> int:
    val = getattr(args, "timeout", ColabConfig.DEFAULT_HTTP_TIMEOUT)
    return val if isinstance(val, int) and not isinstance(val, bool) else ColabConfig.DEFAULT_HTTP_TIMEOUT


def _non_negative_float(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as e:
        raise argparse.ArgumentTypeError("must be a finite number >= 0") from e
    if not math.isfinite(parsed) or parsed < 0:
        raise argparse.ArgumentTypeError("must be a finite number >= 0")
    return parsed


def _non_negative_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as e:
        raise argparse.ArgumentTypeError("must be an integer >= 0") from e
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be an integer >= 0")
    return parsed


def _resolve_fallback_delay(args) -> float:
    val = getattr(args, "fallback_delay", 2.0)
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        parsed = float(val)
        if not math.isfinite(parsed) or parsed < 0:
            raise ValueError("fallback_delay must be a finite number >= 0")
        return parsed
    return 2.0


def _resolve_max_consecutive_503(args) -> int:
    val = getattr(args, "max_consecutive_503", 2)
    if isinstance(val, int) and not isinstance(val, bool):
        if val < 0:
            raise ValueError("max_consecutive_503 must be >= 0")
        return val
    return 2


def _resolve_circuit_state_path(args, *, default_enabled: Optional[bool] = None) -> Optional[str]:
    if getattr(args, "no_circuit_state", False) is True:
        return None
    val = getattr(args, "circuit_state_path", None)
    if isinstance(val, str):
        stripped = val.strip()
        if not stripped or stripped.lower() in ("none", "off", "0", "false"):
            return None
        return os.path.expanduser(stripped)
    use_default = (
        default_enabled
        if default_enabled is not None
        else (getattr(args, "_from_cli_main", False) is True)
    )
    return ColabConfig.get_circuit_state_path(default_enabled=use_default)


def _resolve_circuit_cooldown(args) -> Optional[float]:
    val = getattr(args, "circuit_cooldown", None)
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        parsed = float(val)
        if not math.isfinite(parsed) or parsed < 0:
            raise ValueError("circuit_cooldown must be a finite number >= 0")
        return parsed
    return None


def cmd_subscription(args):
    """Retrieves subscription tier."""
    client = get_client()
    res = client.get_subscription()
    _print_json(res, show_secrets=getattr(args, "show_secrets", False))


def cmd_specs(args):
    """Lists available runtime specs."""
    client = get_client()
    res = client.list_runtime_specs()
    _print_json(res, show_secrets=getattr(args, "show_secrets", False))


def cmd_runtimes_list(args):
    """Lists active runtimes."""
    client = get_client()
    res = client.list_runtimes()
    _print_json(res, show_secrets=getattr(args, "show_secrets", False))


def cmd_runtimes_get(args):
    """Gets details of a runtime."""
    client = get_client()
    name = args.name if args.name.startswith("runtimes/") else f"runtimes/{args.name}"
    res = client.get_runtime(name)
    _print_json(res, show_secrets=getattr(args, "show_secrets", False))


def cmd_runtimes_create(args):
    """Creates a new runtime (supports comma-separated fallback accelerators)."""
    from .agent.runner import ColabAgentHarness
    from .mcp_client import extract_tool_payload

    fallback_delay = _resolve_fallback_delay(args)
    max_consecutive_503 = _resolve_max_consecutive_503(args)
    circuit_state_path = _resolve_circuit_state_path(args)
    circuit_cooldown = _resolve_circuit_cooldown(args)
    circuit_store = (
        CircuitBreakerStore(circuit_state_path, cooldown_seconds=circuit_cooldown)
        if circuit_state_path is not None
        else None
    )
    if circuit_store is not None:
        is_open, open_reason = circuit_store.is_open()
        if is_open:
            raise AccountRestrictedError(
                f"Runtime provisioning blocked by persistent circuit breaker: {open_reason}",
                reason="circuit_open",
                circuit_open=True,
            )

    client = get_client()
    shape = f"SHAPE_{args.shape.upper()}" if args.shape else "SHAPE_STANDARD"

    if args.gpu:
        accs = ColabAgentHarness._parse_accelerators(args.gpu, None, "T4")
        targets = [("VARIANT_GPU", acc) for acc in accs]
    elif args.tpu:
        accs = ColabAgentHarness._parse_accelerators(args.tpu, None, "V5E1")
        targets = [("VARIANT_TPU", acc) for acc in accs]
    else:
        targets = [("VARIANT_CPU", "NONE")]

    consecutive_503 = 0
    for idx, (variant, accelerator) in enumerate(targets):
        spec = {
            "variant": variant,
            "accelerator": accelerator,
            "shape": shape,
        }
        print(
            f"Provisioning Colab runtime ({variant}, {accelerator}, {shape})...",
            file=sys.stderr,
        )
        try:
            res = client.create_runtime(spec=spec, runtime_id=args.id)
            if isinstance(res, dict) and (
                res.get("error")
                or (
                    isinstance(res.get("result"), dict)
                    and res["result"].get("isError")
                )
            ):
                extract_tool_payload(res)
            if circuit_store is not None:
                circuit_store.record_success()
            _print_json(res, show_secrets=getattr(args, "show_secrets", False))
            return
        except RuntimeError as e:
            if is_account_restriction_error(e):
                if circuit_store is not None:
                    circuit_store.trip(str(e), manual_reset_required=True)
                print(
                    "[colab-cli] WARNING: Account restriction detected; stopping immediately without fallback.",
                    file=sys.stderr,
                )
                raise
            if ColabAgentHarness._is_http_503_error(e):
                if circuit_store is not None:
                    preview_count = circuit_store.load().consecutive_503 + 1
                    reason = (
                        f"Circuit breaker tripped after {preview_count} consecutive HTTP 503 errors "
                        "during runtime provisioning. Stop and check https://colab.research.google.com "
                        f"for account restrictions before retrying. Last error: {e}"
                    )
                    state = circuit_store.record_503(
                        reason,
                        max_consecutive_503=max_consecutive_503,
                    )
                    consecutive_503 = state.consecutive_503
                    if state.circuit_open:
                        final_reason = state.reason or reason
                        print(f"[colab-cli] WARNING: {final_reason}", file=sys.stderr)
                        raise AccountRestrictedError(
                            final_reason,
                            http_status=503,
                            body=getattr(e, "body", ""),
                            reason="consecutive_503",
                            circuit_open=True,
                        ) from e
                else:
                    consecutive_503 += 1
                    if max_consecutive_503 > 0 and consecutive_503 >= max_consecutive_503:
                        reason = (
                            f"Circuit breaker tripped after {consecutive_503} consecutive HTTP 503 errors "
                            "during runtime provisioning. Stop and check https://colab.research.google.com "
                            f"for account restrictions before retrying. Last error: {e}"
                        )
                        print(f"[colab-cli] WARNING: {reason}", file=sys.stderr)
                        raise AccountRestrictedError(
                            reason,
                            http_status=503,
                            body=getattr(e, "body", ""),
                            reason="consecutive_503",
                            circuit_open=True,
                        ) from e
            if (
                idx + 1 < len(targets)
                and ColabAgentHarness._is_capacity_or_fallback_error(e)
            ):
                next_acc = targets[idx + 1][1]
                print(
                    f"[colab-cli] {accelerator} unavailable, falling back to {next_acc}...",
                    file=sys.stderr,
                )
                if fallback_delay > 0:
                    time.sleep(fallback_delay)
                continue
            raise


def cmd_runtimes_delete(args):
    """Deletes a runtime."""
    client = get_client()
    name = args.name if args.name.startswith("runtimes/") else f"runtimes/{args.name}"
    res = client.delete_runtime(name, allow_missing=True)
    _print_json(res, show_secrets=getattr(args, "show_secrets", False))


def cmd_sessions_create(args):
    """Creates a Jupyter session on a runtime."""
    client = get_client()
    runtime = args.runtime if args.runtime.startswith("runtimes/") else f"runtimes/{args.runtime}"
    res = client.create_session(runtime, session_id=args.id)
    _print_json(res, show_secrets=getattr(args, "show_secrets", False))


def cmd_sessions_list(args):
    """Lists sessions on a runtime."""
    client = get_client()
    runtime = args.runtime if args.runtime.startswith("runtimes/") else f"runtimes/{args.runtime}"
    res = client.list_sessions(runtime)
    _print_json(res, show_secrets=getattr(args, "show_secrets", False))


def cmd_sessions_delete(args):
    """Deletes a session."""
    client = get_client()
    name = args.name if args.name.startswith("runtimes/") else f"runtimes/{args.name}"
    res = client.delete_session(name)
    _print_json(res, show_secrets=getattr(args, "show_secrets", False))


def cmd_exec(args):
    """Executes Python code on Colab."""
    timeout = _resolve_timeout(args)
    client = (
        get_client()
        if timeout == ColabConfig.DEFAULT_HTTP_TIMEOUT
        else get_client(timeout=timeout)
    )
    code = ""
    if args.code:
        code = args.code
    elif args.file:
        with open(args.file, "r", encoding="utf-8") as f:
            code = f.read()
    else:
        sys.stderr.write("Error: Please provide code via -c CODE or -f FILE\n")
        sys.exit(1)

    session = args.session
    runtime = args.runtime
    if session and not session.startswith("runtimes/"):
        session = f"runtimes/{session}"
    if runtime and not runtime.startswith("runtimes/"):
        runtime = f"runtimes/{runtime}"

    res = client.execute_code(code=code, session=session, runtime=runtime)
    _print_json(res, show_secrets=getattr(args, "show_secrets", False))


def _resolve_runtime_connection(client: ColabMCPClient, runtime_name: str):
    from .mcp_client import extract_tool_payload

    name = runtime_name if runtime_name.startswith("runtimes/") else f"runtimes/{runtime_name}"
    info = client.get_runtime(name)
    runtime_data = extract_tool_payload(info)
    if "runtime" in runtime_data and isinstance(runtime_data["runtime"], dict):
        runtime_data = runtime_data["runtime"]
    conn = runtime_data.get("connectionInfo", {})
    url = conn.get("url")
    token = conn.get("token")
    if not url or not token:
        sys.stderr.write(f"Error: Unable to retrieve connection URL/token for {name}.\n")
        sys.exit(1)
    return url, token


def cmd_files_upload(args):
    """ローカルファイルをストリーミング読み込みして Colab ランタイムへアップロードする。"""
    client = get_client()
    url, token = _resolve_runtime_connection(client, args.runtime)

    if getattr(args, "verify", False) is True:
        from dataclasses import asdict

        receipt = JupyterProxy.upload_file_path_verified(
            url,
            token,
            args.local_path,
            args.remote_path,
            verify_landing=True,
        )
        print(
            f"Uploaded & verified {args.local_path} -> {args.remote_path} "
            f"({receipt.bytes} bytes, md5={receipt.md5})",
            file=sys.stderr,
        )
        _print_json(asdict(receipt), show_secrets=False)
        return

    res = JupyterProxy.upload_file_path(url, token, args.local_path, args.remote_path)
    print(f"Uploaded {args.local_path} -> {args.remote_path}", file=sys.stderr)
    _print_json(res, show_secrets=getattr(args, "show_secrets", False))


def cmd_files_download(args):
    """Colab ランタイムからローカルディスクへストリーミングダウンロードする。"""
    client = get_client()
    url, token = _resolve_runtime_connection(client, args.runtime)

    size = JupyterProxy.download_file_to_path(url, token, args.remote_path, args.local_path)
    print(
        f"Downloaded {args.remote_path} -> {args.local_path} ({size} bytes)",
        file=sys.stderr,
    )
    _print_json(
        {
            "remote_path": args.remote_path,
            "local_path": args.local_path,
            "bytes": size,
        },
        show_secrets=False,
    )


def cmd_agent_run(args):
    """Runs autonomous agent task via ColabAgentHarness."""
    from .agent.runner import ColabAgentHarness
    code = ""
    if args.code:
        code = args.code
    elif args.file:
        with open(args.file, "r", encoding="utf-8") as f:
            code = f.read()
    else:
        sys.stderr.write("Error: Please provide code via -c CODE or -f FILE\n")
        sys.exit(1)

    if getattr(args, "cpu", False):
        accelerator = "NONE"
    elif args.tpu:
        accelerator = args.tpu
    elif args.gpu:
        accelerator = args.gpu
    else:
        accelerator = "T4"
    shape = f"SHAPE_{args.shape.upper()}" if getattr(args, "shape", None) else "SHAPE_STANDARD"
    timeout = _resolve_timeout(args)
    default_acc = accelerator.split(",")[0].strip() or "T4"
    min_vram_raw = getattr(args, "min_vram_gb", None)
    min_vram_gb = (
        float(min_vram_raw)
        if isinstance(min_vram_raw, (int, float)) and not isinstance(min_vram_raw, bool)
        else None
    )

    with ColabAgentHarness(
        auto_teardown=args.teardown,
        default_accelerator=default_acc,
        validate_spec=getattr(args, "validate_spec", False),
        timeout=timeout,
        fallback_delay_seconds=_resolve_fallback_delay(args),
        max_consecutive_503=_resolve_max_consecutive_503(args),
        circuit_state_path=_resolve_circuit_state_path(args),
        circuit_cooldown_seconds=_resolve_circuit_cooldown(args),
    ) as harness:
        ensure_kwargs = {"accelerator": accelerator, "shape": shape}
        if min_vram_gb is not None:
            ensure_kwargs["min_vram_gb"] = min_vram_gb
        harness.ensure_runtime(**ensure_kwargs)
        res = harness.execute(code)
        _print_json(res, show_secrets=False)


def cmd_circuit_status(args):
    """Displays persistent cross-process circuit breaker state."""
    path = _resolve_circuit_state_path(args, default_enabled=True)
    if path is None:
        _print_json({"path": None, "disabled": True}, show_secrets=False)
        return
    store = CircuitBreakerStore(
        path, cooldown_seconds=_resolve_circuit_cooldown(args)
    )
    state = store.load()
    _print_json({"path": store.path, **state.to_dict()}, show_secrets=False)


def cmd_circuit_reset(args):
    """Explicitly resets the persistent cross-process circuit breaker state."""
    path = _resolve_circuit_state_path(args, default_enabled=True)
    if path is None:
        _print_json({"path": None, "disabled": True, "reset": False}, show_secrets=False)
        return
    store = CircuitBreakerStore(
        path, cooldown_seconds=_resolve_circuit_cooldown(args)
    )
    state = store.reset()
    _print_json(
        {"path": store.path, "reset": True, **state.to_dict()}, show_secrets=False
    )


def cmd_agent_tools(args):
    """Outputs LLM tool calling schema."""
    from .agent.tools import (
        get_agent_tool_definitions,
        to_anthropic_tools,
        to_openai_tools,
    )
    fmt = (args.format or "openai").lower()
    if fmt == "openai":
        tools = to_openai_tools()
    elif fmt == "anthropic":
        tools = to_anthropic_tools()
    else:
        tools = get_agent_tool_definitions()
    _print_json(tools, show_secrets=False)


def cmd_proxy(args):
    """Runs stdio MCP server proxy."""
    run_proxy()


def main():
    parser = argparse.ArgumentParser(
        prog="colab-cli",
        description="Google Colab CLI: Manage runtimes, sessions, code execution, and files via Colab API & MCP."
    )
    subparsers = parser.add_subparsers(dest="subcommand", required=True)

    # check
    p_check = subparsers.add_parser("check", help="Check token and environment configuration")
    p_check.set_defaults(func=cmd_check)

    # subscription
    p_sub = subparsers.add_parser("subscription", help="Get Colab subscription tier")
    p_sub.set_defaults(func=cmd_subscription)

    # specs
    p_specs = subparsers.add_parser("specs", help="List available CPU, GPU, TPU runtime specs")
    p_specs.set_defaults(func=cmd_specs)

    # runtimes
    p_rt = subparsers.add_parser("runtimes", help="Manage Colab runtimes")
    rt_sub = p_rt.add_subparsers(dest="action", required=True)

    rt_list = rt_sub.add_parser("list", help="List active runtimes")
    rt_list.add_argument("--show-secrets", action="store_true", help="接続トークン等の機密値をマスクせず表示する")
    rt_list.set_defaults(func=cmd_runtimes_list)

    rt_get = rt_sub.add_parser("get", help="Get runtime details")
    rt_get.add_argument("name", help="Runtime name (e.g. runtimes/123 or 123)")
    rt_get.add_argument("--show-secrets", action="store_true", help="接続トークン等の機密値をマスクせず表示する")
    rt_get.set_defaults(func=cmd_runtimes_get)

    rt_create = rt_sub.add_parser("create", help="Create a runtime")
    rt_hw = rt_create.add_mutually_exclusive_group()
    rt_hw.add_argument(
        "--gpu",
        help="GPU accelerator or comma-separated fallback list (e.g. G4,A100,L4,T4)",
    )
    rt_hw.add_argument(
        "--tpu",
        help="TPU accelerator or comma-separated fallback list (e.g. V6E1,V5E1)",
    )
    rt_create.add_argument("--shape", choices=["standard", "highmem"], default="standard", help="Memory shape")
    rt_create.add_argument("--id", help="Optional custom runtime ID")
    rt_create.add_argument(
        "--fallback-delay",
        type=_non_negative_float,
        default=2.0,
        help="Delay in seconds between accelerator fallback attempts (default: 2.0)",
    )
    rt_create.add_argument(
        "--max-consecutive-503",
        type=_non_negative_int,
        default=2,
        help="Trip circuit breaker after this many consecutive HTTP 503 responses (0 disables; default: 2)",
    )
    rt_create.add_argument(
        "--circuit-state-path",
        default=None,
        help="Path to persistent cross-process circuit-breaker JSON (overrides COLAB_CIRCUIT_STATE_PATH)",
    )
    rt_create.add_argument(
        "--no-circuit-state",
        action="store_true",
        help="Disable persistent cross-process circuit-breaker state for this invocation",
    )
    rt_create.add_argument(
        "--circuit-cooldown",
        type=_non_negative_float,
        default=None,
        help="Optional auto-expiry cooldown in seconds for consecutive-503 circuit trips (manual reset stays required for DENYLISTED)",
    )
    rt_create.add_argument("--show-secrets", action="store_true", help="接続トークン等の機密値をマスクせず表示する")
    rt_create.set_defaults(func=cmd_runtimes_create)

    rt_delete = rt_sub.add_parser("delete", help="Delete a runtime")
    rt_delete.add_argument("name", help="Runtime name")
    rt_delete.set_defaults(func=cmd_runtimes_delete)

    # sessions
    p_sess = subparsers.add_parser("sessions", help="Manage Jupyter kernel sessions")
    sess_sub = p_sess.add_subparsers(dest="action", required=True)

    sess_create = sess_sub.add_parser("create", help="Create a session on a runtime")
    sess_create.add_argument("runtime", help="Runtime name")
    sess_create.add_argument("--id", help="Optional session ID")
    sess_create.set_defaults(func=cmd_sessions_create)

    sess_list = sess_sub.add_parser("list", help="List sessions on a runtime")
    sess_list.add_argument("runtime", help="Runtime name")
    sess_list.set_defaults(func=cmd_sessions_list)

    sess_delete = sess_sub.add_parser("delete", help="Delete a session")
    sess_delete.add_argument("name", help="Session resource name")
    sess_delete.set_defaults(func=cmd_sessions_delete)

    # exec
    p_exec = subparsers.add_parser("exec", help="Execute Python code on Colab")
    exec_target = p_exec.add_mutually_exclusive_group(required=True)
    exec_target.add_argument("--session", help="Session resource name")
    exec_target.add_argument("--runtime", help="Runtime resource name")
    exec_source = p_exec.add_mutually_exclusive_group(required=True)
    exec_source.add_argument("-c", "--code", help="Python code string to execute")
    exec_source.add_argument("-f", "--file", help="Python script file to execute")
    p_exec.add_argument(
        "--timeout",
        type=int,
        default=ColabConfig.DEFAULT_HTTP_TIMEOUT,
        help="HTTP timeout in seconds (default: 120)",
    )
    p_exec.set_defaults(func=cmd_exec)

    # files
    p_files = subparsers.add_parser("files", help="Transfer files with Colab runtime")
    files_sub = p_files.add_subparsers(dest="action", required=True)

    f_up = files_sub.add_parser("upload", help="Upload a local file to runtime")
    f_up.add_argument("runtime", help="Runtime resource name")
    f_up.add_argument("local_path", help="Local file path")
    f_up.add_argument("remote_path", help="Remote file path (e.g. content/data.csv)")
    f_up.add_argument(
        "--verify",
        action="store_true",
        help="Verify remote file existence, byte count, and MD5 after upload",
    )
    f_up.set_defaults(func=cmd_files_upload)

    f_down = files_sub.add_parser("download", help="Download a file from runtime")
    f_down.add_argument("runtime", help="Runtime resource name")
    f_down.add_argument("remote_path", help="Remote file path")
    f_down.add_argument("local_path", help="Local destination path")
    f_down.set_defaults(func=cmd_files_download)

    # circuit
    p_circuit = subparsers.add_parser(
        "circuit", help="Inspect or reset persistent cross-process circuit breaker state"
    )
    circuit_sub = p_circuit.add_subparsers(dest="action", required=True)

    c_status = circuit_sub.add_parser("status", help="Show persistent circuit breaker state")
    c_status.add_argument(
        "--circuit-state-path",
        default=None,
        help="Path to persistent circuit-breaker JSON (overrides COLAB_CIRCUIT_STATE_PATH)",
    )
    c_status.add_argument(
        "--circuit-cooldown",
        type=_non_negative_float,
        default=None,
        help="Optional cooldown in seconds used when evaluating expiration",
    )
    c_status.set_defaults(func=cmd_circuit_status)

    c_reset = circuit_sub.add_parser("reset", help="Reset persistent circuit breaker state")
    c_reset.add_argument(
        "--circuit-state-path",
        default=None,
        help="Path to persistent circuit-breaker JSON (overrides COLAB_CIRCUIT_STATE_PATH)",
    )
    c_reset.add_argument(
        "--circuit-cooldown",
        type=_non_negative_float,
        default=None,
        help="Optional cooldown in seconds",
    )
    c_reset.set_defaults(func=cmd_circuit_reset)

    # proxy
    p_proxy = subparsers.add_parser("proxy", help="Run stdio MCP Server Proxy for Claude/Cursor")
    p_proxy.set_defaults(func=cmd_proxy)

    # agent
    p_agent = subparsers.add_parser("agent", help="AI Agent autonomous execution & schemas")
    agent_sub = p_agent.add_subparsers(dest="action", required=True)

    ag_run = agent_sub.add_parser("run", help="Run autonomous agent job on Colab")
    ag_run.add_argument("-c", "--code", help="Python code to run")
    ag_run.add_argument("-f", "--file", help="Python script file")
    ag_hw = ag_run.add_mutually_exclusive_group()
    ag_hw.add_argument("--cpu", action="store_true", help="CPU 専用ランタイムを使用する")
    ag_hw.add_argument(
        "--gpu",
        default=None,
        help="Target GPU or comma-separated fallback list (e.g. G4,A100,L4,T4; default: T4)",
    )
    ag_hw.add_argument(
        "--tpu",
        help="Target TPU or comma-separated fallback list (e.g. V6E1,V5E1)",
    )
    ag_run.add_argument("--shape", choices=["standard", "highmem"], default="standard", help="Memory shape")
    ag_run.add_argument(
        "--min-vram-gb",
        type=float,
        default=None,
        help=(
            "Minimum required GPU VRAM in nvidia-smi actual GiB "
            "(e.g. ~20 for L4, ~48 for A100-80GB; auto-teardowns owned runtime if unmet)"
        ),
    )
    ag_run.add_argument("--validate-spec", action="store_true", help="Pre-check eligibility via list_runtime_specs")
    ag_run.add_argument("--teardown", action="store_true", help="Auto-teardown runtime after execution")
    ag_run.add_argument(
        "--timeout",
        type=int,
        default=ColabConfig.DEFAULT_HTTP_TIMEOUT,
        help="HTTP timeout in seconds (default: 120)",
    )
    ag_run.add_argument(
        "--fallback-delay",
        type=_non_negative_float,
        default=2.0,
        help="Delay in seconds between accelerator fallback attempts (default: 2.0)",
    )
    ag_run.add_argument(
        "--max-consecutive-503",
        type=_non_negative_int,
        default=2,
        help="Trip circuit breaker after this many consecutive HTTP 503 responses (0 disables; default: 2)",
    )
    ag_run.add_argument(
        "--circuit-state-path",
        default=None,
        help="Path to persistent cross-process circuit-breaker JSON (overrides COLAB_CIRCUIT_STATE_PATH)",
    )
    ag_run.add_argument(
        "--no-circuit-state",
        action="store_true",
        help="Disable persistent cross-process circuit-breaker state for this invocation",
    )
    ag_run.add_argument(
        "--circuit-cooldown",
        type=_non_negative_float,
        default=None,
        help="Optional auto-expiry cooldown in seconds for consecutive-503 circuit trips (manual reset stays required for DENYLISTED)",
    )
    ag_run.set_defaults(func=cmd_agent_run)

    ag_tools = agent_sub.add_parser("tools", help="Export LLM tool schemas")
    ag_tools.add_argument("--format", choices=["openai", "anthropic", "raw"], default="openai", help="Schema format")
    ag_tools.set_defaults(func=cmd_agent_tools)

    parsed = parser.parse_args()
    parsed._from_cli_main = True
    try:
        parsed.func(parsed)
    except RuntimeError as e:
        # API エラーは traceback ではなく、対処ヒント付きの1メッセージで出す
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
