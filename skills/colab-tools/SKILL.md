---
name: colab-tools
description: "Operate Google Colab via this repository's zero-dependency colab-cli, ColabMCPClient, ColabAgentHarness, and stdio MCP proxy. Use when provisioning CPU/GPU/TPU runtimes, running chunked Python jobs, transferring files, or exposing Colab tools to AI agents."
---

# Skill: colab-tools (`colab-cli` & `ColabAgentHarness`)

Use the repository's zero-dependency `colab-cli` / `colab-mcp` CLI and Python APIs (`ColabMCPClient`, `ColabAgentHarness`, `JupyterProxy`) to manage Google Colab runtimes, run code, transfer files, and serve MCP tools.

## Setup & Auth Verification

1. Authenticate with Application Default Credentials (including Colab scope):
   ```bash
   gcloud auth application-default login --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory
   ```
2. Set a quota project where `colaboratory.googleapis.com` is enabled:
   ```bash
   export COLAB_QUOTA_PROJECT=<your-gcp-project-id>
   ```
3. Verify configuration:
   ```bash
   colab-cli check
   ```
   Optional override for testing/proxying: `COLAB_MCP_ENDPOINT` overrides `https://colaboratory.googleapis.com/mcp`.

> Avoid placing static expired tokens in `.env.colab` when ADC is available. `colab-cli` automatically refreshes tokens on HTTP 401 and falls back to ADC.

## CLI Workflow (`colab-cli`)

All JSON-returning commands write **pure JSON to `stdout`** and progress messages to `stderr`, so outputs can be piped directly into `jq`.

```bash
# Check subscription tier and eligible hardware specs
colab-cli subscription
colab-cli specs

# Create runtime (mutually exclusive: --gpu or --tpu; supports comma-separated fallback; omit for CPU)
RT=$(colab-cli runtimes create --gpu G4,A100,L4,T4 --shape highmem --fallback-delay 2.0 --max-consecutive-503 2 | jq -r '.result.structuredContent.name')

# List / inspect runtimes (secrets redacted by default; pass --show-secrets only when needed)
colab-cli runtimes list
colab-cli runtimes get "$RT"

# Execute Python code (supports --timeout in seconds; default 120)
colab-cli exec --runtime "$RT" -c "import torch; print(torch.cuda.is_available())" --timeout 120
colab-cli exec --runtime "$RT" -f script.py

# Stream file upload / download (parent directories created automatically, atomic download write; add --verify for MD5 landing check)
colab-cli files upload "$RT" ./data.csv content/data.csv --verify
colab-cli files download "$RT" content/model.pt ./outputs/model.pt

# Autonomous agent runner (fallback list + nvidia-smi VRAM guard + circuit breaker + auto-teardown)
colab-cli agent run --gpu G4,A100,L4,T4 --shape highmem --min-vram-gb 48 --fallback-delay 2.0 --max-consecutive-503 2 -f train.py --validate-spec --teardown --timeout 120
colab-cli agent run --cpu -c "print(1 + 1)"

# Export LLM tool schemas (openai / anthropic / raw)
colab-cli agent tools --format openai

# Always delete billable runtimes when finished
colab-cli runtimes delete "$RT"
```

## Python Harness (`ColabAgentHarness`)

```python
from colab_mcp import AccountRestrictedError
from colab_mcp.agent.runner import ColabAgentHarness

try:
    with ColabAgentHarness(
        auto_teardown=True,
        default_accelerator="L4",
        validate_spec=True,
        timeout=120,
        allowed_local_dir="./workspace",  # restrict upload/download paths to this directory
        fallback_delay_seconds=2.0,
        max_consecutive_503=2,
    ) as harness:
        harness.ensure_runtime(
            accelerators=["G4", "A100", "L4", "T4"],
            shape="SHAPE_HIGHMEM",
            min_vram_gb=48.0,  # verifies actual nvidia-smi GiB; tears down owned runtime if unmet
        )
        print("Hardware:", harness.last_hardware_probe)
        res = harness.sync_and_run(
            code="print('training complete')",
            upload_files={"./workspace/data.csv": "content/data.csv"},
            download_files={"content/out.json": "./workspace/out.json"},
        )
except AccountRestrictedError as e:
    # Stop immediately; do NOT retry. Check https://colab.research.google.com in a browser.
    raise SystemExit(f"Account restricted or circuit open: {e}")
```

## LLM Tool Calling Integration

Use `to_openai_tools()` / `to_anthropic_tools()` to register Colab tools (`colab_run_code`, `colab_sync_and_run`, `colab_list_hardware_specs`, `colab_list_runtimes`, `colab_teardown`) and `execute_agent_tool()` to dispatch calls:

```python
from colab_mcp.agent import (
    ColabAgentHarness,
    execute_agent_tool,
    to_anthropic_tools,
    to_openai_tools,
)

openai_tools = to_openai_tools()
claude_tools = to_anthropic_tools()

with ColabAgentHarness(
    auto_teardown=True,
    validate_spec=True,
    allowed_local_dir="./workspace",
) as harness:
    res = execute_agent_tool(
        harness,
        "colab_run_code",
        {
            "code": "import torch; print(torch.cuda.get_device_name(0))",
            "accelerator": "G4",
            "shape": "SHAPE_HIGHMEM",
            "fallback_accelerators": ["A100", "L4", "T4"],
            "min_vram_gb": 20.0,
        },
    )
```

## MCP Host Configuration (`mcpServers`)

Register the zero-dependency stdio bridge in Claude Desktop, Claude Code, Cursor, or any MCP host (see `examples/mcp_config.json`):

```json
{
  "mcpServers": {
    "colab": {
      "command": "python3",
      "args": ["-m", "colab_mcp.mcp_proxy"],
      "env": {
        "COLAB_QUOTA_PROJECT": "<YOUR_GCP_PROJECT_ID>"
      }
    }
  }
}
```

- Set `COLAB_MCP_ENDPOINT` only when overriding `https://colaboratory.googleapis.com/mcp` (e.g. testing/local proxy).
- Upstream HTTP errors are returned as JSON-RPC 2.0 server error code `-32000` with `error.data.http_status`.

## Return Schemas

- **`harness.execute(code)`**:
  ```json
  {
    "status": "SUCCESS | ERROR | UNKNOWN",
    "execution_id": "<uuid>",
    "output": "<combined truncated stdout/stderr/result>",
    "output_truncated": false,
    "stdout": "<optional truncated stdout>",
    "stderr": "<optional truncated stderr>",
    "result": "<optional expression result>",
    "attempts": 1,
    "failure_phase": "not_sent | maybe_sent | response_partial | server_error | null",
    "retryable": false,
    "probe_result": null,
    "error": {
      "name": "<ExceptionName>",
      "value": "<message>",
      "traceback": ["..."],
      "account_restricted": false,
      "circuit_open": false
    }
  }
  ```
- **`harness.probe_hardware()`** (also stored in `harness.last_hardware_probe`):
  ```json
  {
    "gpu_name": "NVIDIA L4",
    "gpu_count": 1,
    "vram_mib": 23034,
    "vram_gb": 22.49,
    "ram_gb": 52.96,
    "gpus": [{"name": "NVIDIA L4", "vram_mib": 23034}]
  }
  ```

## Best Practices & Safety Rules

1. **Prevent billing leaks**:
   - Always use `with ColabAgentHarness(auto_teardown=True):` or run `colab-cli runtimes delete <name>` when done.
   - `ensure_runtime()` preserves ownership (`_owns_runtime`) across repeated calls on the same spec and skips unhealthy states (`DELETING`, `FAILED`, `ERROR`, `TERMINATED`, `STOPPING`, `STOPPED`, `STATE_UNSPECIFIED`).
2. **120-second chunked execution & idempotency guard**:
   - Split long training/ETL workloads into checkpointed chunks under 120s.
   - With the default `idempotent=False`, `ColabAgentHarness.execute()` does **not** resend ambiguous failures (`maybe_sent`, `response_partial`, or opaque `server_error`); it returns `status="UNKNOWN"` or `"ERROR"` with `failure_phase`, `retryable`, `attempts`, and `probe_result`. Automatic retries occur only when `phase == "not_sent"`, `idempotent=True`, or a caller-supplied `probe` returns `False`.
3. **Anti-abuse & HTTP 503 circuit breaker**:
   - `HTTP 503` on Colab can indicate an account restriction (`outcome: 5` / `DENYLISTED`) rather than GPU capacity shortage.
   - On restriction indicators, `colab_tools` raises `AccountRestrictedError` (a `TransportError` subclass) with `retryable=False` (and `account_restricted=True` / `circuit_open=True` in `execute()` and MCP proxy `error.data`). Do **not** retry, do **not** loop across accelerators, and instruct the user to check `https://colab.research.google.com` in a browser.
   - `ColabAgentHarness` and `colab-cli runtimes create` enforce a delay between fallback attempts (`fallback_delay_seconds=2.0` / `--fallback-delay`) and trip a circuit breaker after consecutive opaque HTTP 503s (`max_consecutive_503=2` / `--max-consecutive-503`). Never wrap provisioning in tight retry loops.
   - Cross-process persistence (`CircuitBreakerStore` in `colab_mcp/state.py`): `colab-cli` persists state atomically to `~/.cache/colab_tools/circuit_breaker.json` (override via `COLAB_CIRCUIT_STATE_PATH` or `--circuit-state-path`; opt out with `--no-circuit-state` or `none`). Corrupted JSON files are quarantined to `<path>.corrupt.<YYYYMMDDTHHMMSSZ>` before falling back to closed. Inspect/reset via `colab-cli circuit status` and `colab-cli circuit reset`. Explicit `DENYLISTED` / `outcome: 5` trips always require manual reset even when `--circuit-cooldown` is set.
   - Python drivers calling `ColabAgentHarness` directly should pass `persist_circuit_state=True` (in-memory by default) to share state with `colab-cli`.
4. **Upload landing verification & safe base64 fallback**:
   - Use `colab-cli files upload ... --verify`, `JupyterProxy.upload_file_path_verified(...)`, or `ColabAgentHarness.upload_file(..., verify_landing=True, allow_base64_fallback=True)` (also `sync_and_run(..., verify_uploads=True, allow_upload_fallback=True)`) to verify remote existence, byte count, and MD5 before setting `md5_verified=True`.
   - Fallback to staged base64 append chunks never runs on `response_partial`, `maybe_sent`, HTTP 401/403, or `AccountRestrictedError`, and staging files are promoted via `os.replace` only after MD5 verification succeeds.
5. **Detached jobs with persistent status JSON (`DetachedJobRunner`)**:
   - For long-running tasks across disconnects or restarts, use `DetachedJobRunner` and `JobState` (`PENDING`, `RUNNING`, `SUCCEEDED`, `FAILED`, `UNKNOWN`, `CANCELLED`) from `colab_mcp.agent`.
   - Status JSON is written atomically via temp file + `fsync` + `os.replace` (`JobStatusStore`) with transition validation (`InvalidJobTransitionError`).
   - Integrate `PollDiffLogger` via `runner.wait(poll_logger=...)` and fetch incremental logs via `runner.fetch_logs()`.
6. **GPU fallback & VRAM guard (`nvidia-smi` actual GiB)**:
   - Use comma-separated fallback lists (`--gpu G4,A100,L4,T4`) or `accelerators=[...]`. Fallback triggers only on non-restriction capacity/availability errors (never on `AccountRestrictedError` or `TimeoutError`, avoiding restriction loops and double allocation).
   - `min_vram_gb` compares against `nvidia-smi` **actual GiB**, which is slightly lower than marketing GB:
     - **T4** (16 GB nominal): `~15.0 GiB` (use threshold `14`–`15`)
     - **L4** (24 GB nominal): `~22.5 GiB` (use threshold `20`–`22`, NOT `24`)
     - **A100-40GB**: `~39.6–40.0 GiB`
     - **A100-80GB**: `~79.4–80.0 GiB` (use threshold `48`–`70` to reject 40GB A100)
   - `probe_hardware()` runs inside a self-deleting function so it does not pollute the kernel's global namespace, and caches results per runtime.
7. **Sandbox file transfers for LLM agents**:
   - Always configure `allowed_local_dir` when exposing `colab_sync_and_run` to an LLM agent so prompt injection cannot read credentials or overwrite arbitrary host files.
8. **No secret leakage**:
   - Leave `--show-secrets` off in logs/CI. `ColabConfig.redact_secrets()` masks both JSON secret fields and `Bearer <token>` strings.
