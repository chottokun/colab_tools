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

# Create runtime (mutually exclusive: --gpu or --tpu; omit for CPU)
RT=$(colab-cli runtimes create --gpu T4 --shape standard | jq -r '.result.structuredContent.name')

# List / inspect runtimes (secrets redacted by default; pass --show-secrets only when needed)
colab-cli runtimes list
colab-cli runtimes get "$RT"

# Execute Python code (supports --timeout in seconds; default 120)
colab-cli exec --runtime "$RT" -c "import torch; print(torch.cuda.is_available())" --timeout 120
colab-cli exec --runtime "$RT" -f script.py

# Stream file upload / download (parent directories created automatically, atomic download write)
colab-cli files upload "$RT" ./data.csv content/data.csv
colab-cli files download "$RT" content/model.pt ./outputs/model.pt

# Autonomous agent runner (auto-reuses matching healthy runtime, optional --teardown)
colab-cli agent run --gpu L4 -f train.py --validate-spec --teardown --timeout 120
colab-cli agent run --cpu -c "print(1 + 1)"

# Export LLM tool schemas (openai / anthropic / raw)
colab-cli agent tools --format openai

# Always delete billable runtimes when finished
colab-cli runtimes delete "$RT"
```

## Python Harness (`ColabAgentHarness`)

```python
from colab_mcp.agent.runner import ColabAgentHarness

with ColabAgentHarness(
    auto_teardown=True,
    default_accelerator="L4",
    validate_spec=True,
    timeout=120,
    allowed_local_dir="./workspace",  # restrict upload/download paths to this directory
) as harness:
    res = harness.sync_and_run(
        code="print('training complete')",
        upload_files={"./workspace/data.csv": "content/data.csv"},
        download_files={"content/out.json": "./workspace/out.json"},
        accelerator="L4",
        shape="SHAPE_STANDARD",
    )
```

## Best Practices & Safety Rules

1. **Prevent billing leaks**:
   - Always use `with ColabAgentHarness(auto_teardown=True):` or run `colab-cli runtimes delete <name>` when done.
   - `ensure_runtime()` preserves ownership (`_owns_runtime`) across repeated calls on the same spec and skips unhealthy states (`DELETING`, `FAILED`, `ERROR`, `TERMINATED`, `STOPPING`, `STOPPED`, `STATE_UNSPECIFIED`).
2. **120-second chunked execution**:
   - Split long training/ETL workloads into checkpointed chunks under 120s.
   - `ColabAgentHarness.execute()` automatically retries transient errors, `TimeoutError`, and `URLError` using the same `execution_id` to resume safely.
3. **GPU fallback (`L4 -> T4`)**:
   - Check `colab-cli specs` or pass `validate_spec=True`. If `L4` (or higher) is unavailable or ineligible, fall back to `T4` (or `--cpu` for preprocessing).
4. **Sandbox file transfers for LLM agents**:
   - Always configure `allowed_local_dir` when exposing `colab_sync_and_run` to an LLM agent so prompt injection cannot read credentials or overwrite arbitrary host files.
5. **No secret leakage**:
   - Leave `--show-secrets` off in logs/CI. `ColabConfig.redact_secrets()` masks both JSON secret fields and `Bearer <token>` strings.
