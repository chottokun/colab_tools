English | [日本語](README.ja.md)

# colab-tools

[![CI](https://github.com/chottokun/colab_tools/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/chottokun/colab_tools/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-blue)
[![Security: Bandit](https://img.shields.io/badge/security-bandit-yellow.svg)](https://github.com/PyCQA/bandit)
[![Security: pip-audit](https://img.shields.io/badge/security-pip--audit-green.svg)](https://github.com/pypa/pip-audit)

Standard-library Python client, runtime proxy, stdio MCP bridge, and CLI for interacting with the Google Colab Hosted MCP endpoint (`https://colaboratory.googleapis.com/mcp`), REST API (`v1beta` / `v1/operations`), and Jupyter runtime proxy. Requires no third-party runtime dependencies.

---

## Overview

`colab-tools` allows scripts, CLI workflows, and LLM tool-calling agents to allocate Colab runtimes, run Python code in Jupyter sessions, and transfer files directly over the runtime proxy—including in headless environments without a local browser.

```
  Client / Agent / MCP Host
             │
             ├──► colab_mcp.mcp_client / colab_mcp.api / colab_mcp.mcp_proxy
             │         │  HTTPS (Bearer OAuth + x-goog-user-project)
             │         ▼
             │    https://colaboratory.googleapis.com/mcp
             │    https://colaboratory.googleapis.com/v1beta & /v1/operations
             │
             └──► colab_mcp.jupyter_proxy
                       │  HTTPS (X-Colab-Runtime-Proxy-Token)
                       ▼
                  Colab Runtime (/api/contents, /files)
```

---

## Components

- **`ColabMCPClient` (`colab_mcp/mcp_client.py`)**: JSON-RPC 2.0 client over Streamable HTTP (JSON and SSE). Uses `COLAB_MCP_ENDPOINT` if set, sends `x-goog-user-project` when configured, and retries once on HTTP 401 by refreshing ADC credentials (including on `list_tools()` error handling).
- **`ColabRESTClient` (`colab_mcp/api.py`)**: REST client for `/v1beta` (`subscription`, `runtimespecs`, `runtimes`) and `/v1/operations` polling (`list_operations`, `get_operation`, `wait_operation`, `create_runtime(..., wait=True)`, `delete_runtime(..., wait=True)`).
- **Shared HTTP Helper (`colab_mcp/_http.py`)**: Centralizes URL validation, `x-goog-user-project` injection, 1x HTTP 401 token refresh retry, `HTTPStatusError`, `AccountRestrictedError` detection (`outcome: 5` / `DENYLISTED`), and HTTP 503 / restriction `api_error_hint()` warnings across `api.py`, `mcp_client.py`, and `mcp_proxy.py`.
- **`JupyterProxy` (`colab_mcp/jupyter_proxy.py`)**: Direct file transfer via `upload_file_path` / `upload_file_path_verified` / `download_file_to_path` (streaming I/O) and `upload_file` / `download_file`. Supports percent-encoded remote paths, automatic remote and local parent directory creation, atomic downloads (`tempfile` + `os.replace`), 30 MB chunked uploads, HTTP `Range` downloads, server-side upload landing verification (`verify_upload_landing` / `stat_remote_file_via_http`), and safe non-retry guards on `response_partial` (with optional staged base64 append fallback via `ColabAgentHarness.upload_file(..., allow_base64_fallback=True)`).
- **`ColabAgentHarness` & `ContextOptimizer` (`colab_mcp/agent/`)**: Runtime lifecycle helper supporting CPU (`NONE`), GPU (`T4`, `L4`, `G4`, `A100`, `H100`), and TPU (`V5E1`, `V6E1`). Supports ordered fallback accelerators (`accelerator="G4,A100,L4,T4"` / `accelerators=[...]`), `validate_spec=True` eligibility skipping, unhealthy state filtering (`DELETING`, `FAILED`, etc.), `shape`-matched reuse, runtime ownership tracking (`_owns_runtime`), namespace-isolated and per-runtime-cached `nvidia-smi` hardware probing (`probe_hardware()`) with `min_vram_gb` guard, `allowed_local_dir` file transfer sandboxing, fallback pacing (`fallback_delay_seconds=2.0`) and `outcome: 5` / `DENYLISTED` or consecutive HTTP 503 circuit breaker (`max_consecutive_503=2`, `AccountRestrictedError`), configurable `timeout` with idempotency-guarded retries, proxy token refresh, and long-output truncation.
- **Persistent State (`colab_mcp/state.py`)**: `atomic_write_json` (temp file + `chmod 0600` + `fsync` + `os.replace`), POSIX `file_lock`, and `CircuitBreakerStore` for cross-process circuit-breaker state (cooldown auto-expiry only for consecutive-503 trips; corrupted JSON quarantined to `<path>.corrupt.<UTC timestamp>`).
- **Detached Jobs (`colab_mcp/agent/jobs.py`)**: `JobState` state machine with validated transitions, atomic `JobStatusStore`, and `DetachedJobRunner` (`launch` / `poll` / `wait` / `fetch_logs` / `cancel`) for long-running jobs that survive disconnects and process restarts.
- **Tool Schemas & Dispatcher (`colab_mcp/agent/tools.py`)**: `to_openai_tools()`, `to_anthropic_tools()`, and `execute_agent_tool()`, exposing `fallback_accelerators`, `min_vram_gb`, and `shape` on `colab_run_code` / `colab_sync_and_run`.
- **Stdio MCP Proxy (`colab_mcp/mcp_proxy.py`)**: Forwards JSON-RPC 2.0 over stdin/stdout to `COLAB_MCP_ENDPOINT` (default `https://colaboratory.googleapis.com/mcp`), skips token lookup for unauthenticated methods (`initialize`, `notifications/initialized`, `tools/list`, `ping`), forwards `Mcp-Session-Id`, retries once on HTTP 401, emits JSON-RPC `-32700` on invalid JSON input, and returns JSON-RPC `-32000` with `error.data.http_status` (plus `account_restricted: true` and `retryable: false` on restriction errors) on upstream HTTP errors.
- **CLI (`colab_mcp/cli.py`)**: `colab-cli` / `python3 -m colab_mcp.cli`. Separates progress logs (`stderr`) from pure JSON output (`stdout`, pipeable to `jq`), redacts sensitive fields and `Bearer <token>` values by default (`--show-secrets` overrides), enforces mutually exclusive hardware flags, supports comma-separated fallback lists on `runtimes create` / `agent run`, and provides `--timeout`, `--min-vram-gb`, `--fallback-delay`, `--max-consecutive-503`, persistent circuit-breaker controls (`circuit status|reset`, `--circuit-state-path`, `--no-circuit-state`, `--circuit-cooldown`), and `files upload --verify`.

---

## Installation & Authentication

### Installation

```bash
git clone https://github.com/chottokun/colab_tools.git
cd colab_tools
pip install -e .
```

### Enabling the Colab API and Quota Project

Calling `colaboratory.googleapis.com` with user OAuth or ADC credentials requires an enabled Google Cloud project sent via the `x-goog-user-project` header:

```bash
gcloud services enable colaboratory.googleapis.com --project <YOUR_GCP_PROJECT_ID>
export COLAB_QUOTA_PROJECT="<YOUR_GCP_PROJECT_ID>"
```

### Credential Resolution Order

`ColabConfig` (`colab_mcp/config.py`) resolves credentials in the following order:

1. Explicit `access_token` argument passed to a client or harness.
2. Environment variables (`COLAB_API_TOKEN`, `GOOGLE_OAUTH_TOKEN`, `GCLOUD_AUTH_TOKEN`) or `.env` / `.env.colab` / `~/.env.colab`.
3. `gcloud` CLI (`gcloud auth application-default print-access-token`).
4. ADC JSON file (`GOOGLE_APPLICATION_CREDENTIALS` or `~/.config/gcloud/application_default_credentials.json`) with `type == "authorized_user"`, using its `refresh_token` directly over HTTPS (`adc:json`).

ADC tokens are cached in memory until 120 seconds before expiry. If an HTTP 401 response occurs, `ColabConfig` invalidates any expired environment token for the process and switches to refreshed ADC credentials.

### Interactive `gcloud` Setup

```bash
gcloud auth application-default login \
  --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory

gcloud auth application-default set-quota-project <YOUR_GCP_PROJECT_ID>

colab-cli check
```

### Headless Operation (No Browser / No `gcloud` CLI)

- **Prerequisite: the Colab API (colaboratory.googleapis.com) must be enabled in the quota project.** With user credentials (ADC), the API returns 403 when no quota project is set, even with a valid token. Enable it from the console (https://console.developers.google.com/apis/api/colaboratory.googleapis.com/overview?project=<YOUR_GCP_PROJECT_ID>) and allow a few minutes for propagation. `colab-cli check` reports a missing quota project as `[ACTION REQUIRED]`.
- Avoid storing short-lived `COLAB_API_TOKEN` values (~1 hour TTL) in `.env`.
- Place an `application_default_credentials.json` file (containing `refresh_token` and `quota_project_id`, obtained from another machine) at `~/.config/gcloud/application_default_credentials.json` with `chmod 600`, and set only `COLAB_QUOTA_PROJECT` in `.env` or environment variables.
- `ColabConfig` refreshes access tokens directly against `token_uri` without requiring `gcloud` on the host.

### Environment Variables

| Variable | Purpose | Notes |
| :--- | :--- | :--- |
| `COLAB_QUOTA_PROJECT` | GCP quota project ID | Falls back to `GOOGLE_CLOUD_QUOTA_PROJECT`, `GOOGLE_CLOUD_PROJECT`, `GCLOUD_PROJECT`, or `quota_project_id` in ADC JSON |
| `COLAB_API_TOKEN` | Explicit OAuth access token | Auto-invalidated in-process on 401 fallback (`GOOGLE_OAUTH_TOKEN`, `GCLOUD_AUTH_TOKEN` also checked) |
| `GOOGLE_APPLICATION_CREDENTIALS` | Custom ADC JSON path | Defaults to `~/.config/gcloud/application_default_credentials.json` |
| `COLAB_MCP_ENDPOINT` | Override Hosted MCP endpoint URL | Defaults to `https://colaboratory.googleapis.com/mcp` |
| `COLAB_IGNORE_CWD_DOTENV` | Skip `.env` in working directory | Set to `1` or `true` to load only `~/.env.colab` |
| `COLAB_CIRCUIT_STATE_PATH` | Persistent circuit-breaker JSON path | Defaults to `~/.cache/colab_tools/circuit_breaker.json` on CLI; set to `none`/`off`/`0` to disable |
| `COLAB_SKIP_LIVE_TESTS` | Skip live endpoint tests | Set to `1` or `true` to skip `test_live_mcp.py` in `run_tests.py` |

---

## Usage

### Python SDK

```python
from colab_mcp.agent import ColabAgentHarness

with ColabAgentHarness(
    auto_teardown=True,
    default_accelerator="T4",
    validate_spec=True,
    timeout=120,
    allowed_local_dir="./workspace",
    persist_circuit_state=True,  # share circuit-breaker state with colab-cli
) as agent:
    agent.ensure_runtime(
        accelerators=["G4", "A100", "L4", "T4"],
        shape="SHAPE_HIGHMEM",
        min_vram_gb=48.0,  # checks actual nvidia-smi GiB; tears down owned runtime if unmet
    )
    print("Hardware:", agent.last_hardware_probe)
    result = agent.execute("import torch; print(torch.cuda.is_available())")
    print(result["status"], result["output"])
```

> **Note on `min_vram_gb` thresholds**: `probe_hardware()` reports `nvidia-smi` **actual GiB**, which is slightly below marketing GB (T4 `~15.0 GiB`, L4 `~22.5 GiB`, A100-40GB `~39.6–40.0 GiB`, A100-80GB `~79.4–80.0 GiB`). Use e.g. `20`–`22` for L4 and `48`–`70` to reject 40GB A100.

#### Account Restriction & HTTP 503 Circuit Breaker

On Colab, `HTTP 503` does not always mean temporary GPU shortage—it can indicate an account restriction (`outcome: 5` / `DENYLISTED`). `ColabAgentHarness` paces accelerator fallbacks (`fallback_delay_seconds=2.0`) and opens a circuit breaker after consecutive opaque HTTP 503s (`max_consecutive_503=2`) or immediately on restriction indicators:

```python
from colab_mcp import AccountRestrictedError
from colab_mcp.agent import ColabAgentHarness

try:
    with ColabAgentHarness(
        auto_teardown=True,
        fallback_delay_seconds=2.0,
        max_consecutive_503=2,
    ) as agent:
        agent.ensure_runtime(accelerators=["G4", "A100", "L4", "T4"])
        result = agent.execute("print('ok')")
        if result.get("error", {}).get("account_restricted"):
            raise RuntimeError(f"Stop and check Colab in browser: {result['error']}")
except AccountRestrictedError as e:
    # Stop immediately—do NOT retry in a loop.
    # Check https://colab.research.google.com in a browser before resetting:
    # agent.reset_circuit_breaker()
    raise SystemExit(f"Account restricted or circuit open ({agent.circuit_open}): {e}")
```

#### Cross-Process Circuit-Breaker Persistence (`CircuitBreakerStore`)

`CircuitBreakerStore` (`colab_mcp/state.py`) persists `circuit_open`, `consecutive_503`, `opened_at`, and optional `cooldown_until` atomically (temp file + `fsync` + `os.replace` + POSIX `flock` when available) so separate CLI/cron invocations share circuit state:

- `colab-cli` enables persistence by default at `~/.cache/colab_tools/circuit_breaker.json` (override via `COLAB_CIRCUIT_STATE_PATH` or `--circuit-state-path`, opt out via `--no-circuit-state`).
- Optional `--circuit-cooldown` / `circuit_cooldown_seconds` enables auto-expiry only for consecutive-503 trips; explicit `DENYLISTED` / `outcome: 5` trips always require manual reset (`colab-cli circuit reset`).
- Corrupted or non-dict state JSON files are quarantined to `<path>.corrupt.<YYYYMMDDTHHMMSSZ>` for forensics before treating state as closed.
- In Python, pass `circuit_state_path=...` or `persist_circuit_state=True` to `ColabAgentHarness`.

#### Detached Job Execution (`DetachedJobRunner` / `JobStatusStore`)

For long-running jobs that must survive disconnects or process restarts, `colab_mcp.agent` provides an explicit state machine (`JobState`: `PENDING`, `RUNNING`, `SUCCEEDED`, `FAILED`, `UNKNOWN`, `CANCELLED`) backed by atomic JSON persistence (`JobStatusStore`):

```python
from colab_mcp.agent import ColabAgentHarness, DetachedJobRunner, PollDiffLogger

with ColabAgentHarness(auto_teardown=False, persist_circuit_state=True) as harness:
    runner = DetachedJobRunner(harness, "./state/job_status.json")
    runner.launch("print('training started')", accelerator="T4")
    with open("./state/poll.log", "a", encoding="utf-8") as f, PollDiffLogger(f) as poll_log:
        final_record = runner.wait(poll_interval=5.0, poll_logger=poll_log)
    logs = runner.fetch_logs()
    print(final_record.state, final_record.exit_code, logs["content"])
```

#### File Sync & Execution

```python
with ColabAgentHarness(
    auto_teardown=True,
    default_accelerator="NONE",
    allowed_local_dir="./workspace",
) as agent:
    result = agent.sync_and_run(
        code="""
import pandas as pd
df = pd.read_csv('content/dataset.csv')
df.describe().to_json('content/summary.json')
""",
        upload_files={"./workspace/local_data.csv": "content/dataset.csv"},
        download_files={"content/summary.json": "./workspace/summary.json"},
        accelerator="NONE",
        shape="SHAPE_STANDARD",
    )
```

#### REST API with LRO Polling

```python
from colab_mcp import ColabRESTClient

rest = ColabRESTClient()
rt = rest.create_runtime(
    {"variant": "VARIANT_CPU", "accelerator": "NONE", "shape": "SHAPE_STANDARD"},
    wait=True,
)
try:
    print(rt["name"])
finally:
    rest.delete_runtime(rt["name"], allow_missing=True, wait=True)
```

#### LLM Tool Definitions & Dispatch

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

### CLI (`colab-cli` / `python3 -m colab_mcp.cli`)

Progress messages are written to `stderr` and results are emitted as pure JSON to `stdout`, so commands pipe cleanly into `jq`.

```bash
# Check configuration
colab-cli check

# Account & hardware specs
colab-cli subscription
colab-cli specs

# Runtimes (connectionInfo.token is masked as ***REDACTED*** by default)
colab-cli runtimes list
colab-cli runtimes create --gpu G4,A100,L4,T4 --shape highmem --fallback-delay 2.0 --max-consecutive-503 2 | jq .
colab-cli runtimes get <RUNTIME_NAME>          # pass --show-secrets to print raw tokens
colab-cli runtimes delete <RUNTIME_NAME>

# Inspect or reset persistent cross-process circuit breaker state
colab-cli circuit status
colab-cli circuit reset
colab-cli runtimes create --gpu T4 --circuit-state-path ./state/cb.json --circuit-cooldown 600
colab-cli runtimes create --gpu T4 --no-circuit-state

# Sessions & execution
colab-cli sessions create <RUNTIME_NAME>
colab-cli sessions list <RUNTIME_NAME>
colab-cli exec --session <SESSION_NAME> -c "print('hello')" --timeout 120
colab-cli sessions delete <SESSION_NAME>

# Streaming file transfer (creates missing local parent dirs; atomic download write)
colab-cli files upload <RUNTIME_NAME> ./local.bin content/remote.bin --verify  # size + MD5 landing check
colab-cli files download <RUNTIME_NAME> content/remote.bin ./outputs/downloaded.bin

# Agent one-liner & schemas (mutually exclusive: --cpu / --gpu / --tpu)
colab-cli agent run --cpu --validate-spec --teardown -c "print('CPU OK')"
colab-cli agent run --gpu G4,A100,L4,T4 --shape highmem --min-vram-gb 48 --fallback-delay 2.0 --max-consecutive-503 2 --teardown --timeout 120 -f train.py
colab-cli agent tools --format openai
colab-cli agent tools --format anthropic

# Stdio MCP proxy
colab-cli proxy
```

### MCP Client Configuration

Example configuration (`examples/mcp_config.json`) using ADC auto-refresh with only `COLAB_QUOTA_PROJECT`:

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

### Bundled Agent Skills

- **[`skills/colab-tools/SKILL.md`](skills/colab-tools/SKILL.md)**: Self-contained guide for AI agents integrating this repository's `colab-cli`, `ColabAgentHarness`, LLM tool schemas, and stdio MCP proxy (including fallback, `min_vram_gb` GiB notes, and return schemas).
- **[`skills/colab-operator/SKILL.md`](skills/colab-operator/SKILL.md)**: Abridged reference derived from [`googlecolab/google-colab-cli`](https://github.com/googlecolab/google-colab-cli) for terminal agents using the official `colab` CLI.

---

## Security

- **URL validation (`ColabConfig.validate_url`)**: Allows only `https://` URLs and `http://` on loopback hosts (`localhost`, `127.0.0.1`, `::1`).
- **Secret redaction (`ColabConfig.redact_secrets`)**: CLI runtime outputs and `execute_agent_tool("colab_list_runtimes")` mask `token`, `access_token`, `refresh_token`, `client_secret`, and `authorization` values—plus plain-text `Bearer <token>` strings—as `***REDACTED***` by default.
- **File transfer sandboxing (`allowed_local_dir`)**: Restricts agent `upload_files` / `download_files` paths to a single directory tree via `os.path.realpath()` and `os.path.commonpath()`, blocking `../` traversal and escaping symlinks.
- **Thread-safe config caching**: `ColabConfig` guards token caches and `.env` loading with a re-entrant lock (`threading.RLock`).
- **Working-directory `.env` opt-out**: Set `COLAB_IGNORE_CWD_DOTENV=1` to skip loading `.env` / `.env.colab` from the current working directory.
- **HTTP 503 / account-restriction circuit breaker**: Restriction indicators (`outcome: 5`, `DENYLISTED`, etc.) raise `AccountRestrictedError` (`retryable=False`), immediately halting fallbacks and retries and tripping a circuit breaker (defaults: `--max-consecutive-503 2`, `--fallback-delay 2.0`). When using the official `colab` CLI, follow [`skills/colab-operator/SKILL.md`](skills/colab-operator/SKILL.md): require `google-colab-cli >= 0.8.1`, set `COLAB_CLI_ASSIGN_RETRIES=0`, and pass `--logtostderr`.
- **Static analysis**: Checked via `ruff`, `mypy`, `bandit -r colab_mcp`, and `pip-audit` in [`.github/workflows/ci.yml`](.github/workflows/ci.yml).

---

## Testing

```bash
# Install dev tools (pytest, ruff, mypy, bandit)
pip install -e ".[dev]"

# Run all tests (unit, integration, and live MCP schema contract tests)
python3 run_tests.py
pytest -v

# Run offline unit tests only
python3 run_tests.py --offline

# Lint, type check, syntax check, and SAST
ruff check colab_mcp tests
mypy colab_mcp
python3 -m compileall -q colab_mcp tests examples
bandit -r colab_mcp
```

---

## License & Attribution

- Original code and documentation in this repository are licensed under the **MIT License** (see [`LICENSE`](LICENSE)).
- [`skills/colab-operator/SKILL.md`](skills/colab-operator/SKILL.md) is an abridged and restructured derivative of `colab_cli/SKILL.md` from [`googlecolab/google-colab-cli`](https://github.com/googlecolab/google-colab-cli) (`Copyright 2026 Google LLC`), distributed under the **Apache License, Version 2.0** (see [`skills/colab-operator/LICENSE`](skills/colab-operator/LICENSE) and [`NOTICE`](NOTICE)).
- **Disclaimer**: This repository is an unofficial, independent project and is not affiliated with, endorsed by, or sponsored by Google LLC. "Google Colab" and "Colaboratory" are trademarks of Google LLC.
