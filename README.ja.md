[English](README.md) | 日本語

# colab-tools

[![CI](https://github.com/chottokun/colab_tools/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/chottokun/colab_tools/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-blue)
[![Security: Bandit](https://img.shields.io/badge/security-bandit-yellow.svg)](https://github.com/PyCQA/bandit)
[![Security: pip-audit](https://img.shields.io/badge/security-pip--audit-green.svg)](https://github.com/pypa/pip-audit)

Google Colab Hosted MCP エンドポイント（`https://colaboratory.googleapis.com/mcp`）、REST API（`v1beta` / `v1/operations`）、およびランタイム Jupyter プロキシを扱うための Python 標準ライブラリ製クライアント・stdio MCP ブリッジ・CLI です。外部ランタイム依存はありません。

---

## 概要

`colab-tools` は、スクリプト・CLI・ツール呼び出しを行うエージェントから Colab ランタイムの割り当て、Jupyter セッション上での Python 実行、およびランタイムプロキシ経由のファイル送受信を行います。ローカルブラウザがないヘッドレス環境にも対応しています。

```
  クライアント / エージェント / MCP ホスト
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
                  Colab ランタイム (/api/contents, /files)
```

---

## コンポーネント

- **`ColabMCPClient` (`colab_mcp/mcp_client.py`)**: Streamable HTTP（JSON / SSE）対応の JSON-RPC 2.0 クライアント。`COLAB_MCP_ENDPOINT` による上書き、クオータプロジェクトの `x-goog-user-project` 付与、HTTP 401 時の ADC 自動リフレッシュリトライ（および `list_tools()` のエラーハンドリング）を行います。
- **`ColabRESTClient` (`colab_mcp/api.py`)**: `/v1beta`（`subscription`, `runtimespecs`, `runtimes`）および `/v1/operations` ポーリング（`list_operations`, `get_operation`, `wait_operation`, `create_runtime(..., wait=True)`, `delete_runtime(..., wait=True)`）に対応した REST クライアント。
- **共通 HTTP ヘルパー (`colab_mcp/_http.py`)**: URL 検証、`x-goog-user-project` 付与、HTTP 401 時 1 回リフレッシュリトライ、`HTTPStatusError`・`AccountRestrictedError`（`outcome: 5` / `DENYLISTED`）送出、および HTTP 503 / 制限検知時の `api_error_hint()` 警告を `api.py` / `mcp_client.py` / `mcp_proxy.py` で共通化しています。
- **`JupyterProxy` (`colab_mcp/jupyter_proxy.py`)**: `upload_file_path` / `upload_file_path_verified` / `download_file_to_path`（ストリーミング I/O）および `upload_file` / `download_file` による直接ファイル転送。パスの URL パーセントエンコード、リモート／ローカル親ディレクトリの自動作成、一時ファイル＋`os.replace` によるアトミックダウンロード、30 MB チャンク分割アップロード、HTTP `Range` ダウンロード、アップロード着弾検証（`verify_upload_landing` / `stat_remote_file_via_http`）、および `response_partial` 非再送ガード（任意のステージング base64 追記フォールバックは `ColabAgentHarness.upload_file(..., allow_base64_fallback=True)`）に対応しています。
- **`ColabAgentHarness` & `ContextOptimizer` (`colab_mcp/agent/`)**: CPU (`NONE`) / GPU (`T4`, `L4`, `G4`, `A100`, `H100`) / TPU (`V5E1`, `V6E1`) のライフサイクル管理。カンマ区切り／リストによるフォールバック指定（`accelerator="G4,A100,L4,T4"` / `accelerators=[...]`）、`validate_spec=True` による非対象スペックのスキップ、異常状態（`DELETING`, `FAILED` 等）の除外、`shape` 一致再利用、所有権フラグ（`_owns_runtime`）による共有ランタイムの誤削除防止、名前空間非汚染・キャッシュ付き `nvidia-smi` 実測プローブ（`probe_hardware()`）と `min_vram_gb` ガード、`allowed_local_dir` サンドボックス、フォールバック間隔（`fallback_delay_seconds=2.0`）および `outcome: 5` / `DENYLISTED`・連続 HTTP 503 サーキットブレーカー（`max_consecutive_503=2`, `AccountRestrictedError`）、`timeout` 設定と冪等性ガード付きリトライ、プロキシトークン自動再取得、長出力トランケーションを行います。
- **永続状態 (`colab_mcp/state.py`)**: `atomic_write_json`（一時ファイル + `chmod 0600` + `fsync` + `os.replace`）、POSIX `file_lock`、およびプロセス跨ぎサーキットブレーカー状態を保存する `CircuitBreakerStore`（クールダウン自動解除は連続 503 遮断時のみ、破損 JSON は `<path>.corrupt.<UTCタイムスタンプ>` へ退避）。
- **デタッチジョブ (`colab_mcp/agent/jobs.py`)**: 遷移検証付き `JobState` 状態機械、原子的 `JobStatusStore`、切断・プロセス再起動を跨ぐ長時間ジョブ向け `DetachedJobRunner`（`launch` / `poll` / `wait` / `fetch_logs` / `cancel`）。
- **ツールスキーマ & ディスパッチャ (`colab_mcp/agent/tools.py`)**: `to_openai_tools()`、`to_anthropic_tools()`、`execute_agent_tool()` を提供し、`colab_run_code` / `colab_sync_and_run` に `fallback_accelerators`・`min_vram_gb`・`shape` を露出しています。
- **Stdio MCP プロキシ (`colab_mcp/mcp_proxy.py`)**: 標準入出力上の JSON-RPC 2.0 を `COLAB_MCP_ENDPOINT`（既定 `https://colaboratory.googleapis.com/mcp`）へ転送します。認証不要メソッド（`initialize`, `notifications/initialized`, `tools/list`, `ping`）ではトークン解決をスキップし、`Mcp-Session-Id` 転送、401 時リフレッシュリトライ、不正 JSON 受信時の `-32700` Parse Error 返却、上流 HTTP エラー時の JSON-RPC `-32000`（`error.data.http_status` 付き、制限検知時は `account_restricted: true`・`retryable: false`）返却を行います。
- **CLI (`colab_mcp/cli.py`)**: `colab-cli` / `python3 -m colab_mcp.cli`。進捗ログ（`stderr`）と純粋な JSON 出力（`stdout`、`jq` 連携可）を分離し、既定で機密フィールドおよび `Bearer <token>` をマスク表示します（`--show-secrets` で解除）。ハードウェア指定フラグの排他制御、`runtimes create` / `agent run` のカンマ区切りフォールバック、`--timeout`、`--min-vram-gb`、`--fallback-delay`、`--max-consecutive-503`、永続サーキットブレーカー操作（`circuit status|reset`、`--circuit-state-path`、`--no-circuit-state`、`--circuit-cooldown`）、`files upload --verify` に対応しています。

---

## インストールと認証

### インストール

```bash
git clone https://github.com/chottokun/colab_tools.git
cd colab_tools
pip install -e .
```

### Colab API の有効化とクオータプロジェクト設定

ユーザー OAuth または ADC で `colaboratory.googleapis.com` を呼び出すには、API を有効化した Google Cloud プロジェクトを `x-goog-user-project` ヘッダに指定する必要があります。

```bash
gcloud services enable colaboratory.googleapis.com --project <YOUR_GCP_PROJECT_ID>
export COLAB_QUOTA_PROJECT="<YOUR_GCP_PROJECT_ID>"
```

### 認証トークンの解決順序

`ColabConfig`（`colab_mcp/config.py`）は以下の優先順位でトークンを解決します。

1. クライアントまたはハーネスへの明示的な `access_token` 引数。
2. 環境変数（`COLAB_API_TOKEN`, `GOOGLE_OAUTH_TOKEN`, `GCLOUD_AUTH_TOKEN`）または `.env` / `.env.colab` / `~/.env.colab`。
3. `gcloud` CLI（`gcloud auth application-default print-access-token`）。
4. ADC JSON ファイル（`GOOGLE_APPLICATION_CREDENTIALS` または `~/.config/gcloud/application_default_credentials.json`、`type == "authorized_user"`）の `refresh_token` を用いた HTTPS 直接更新（`adc:json`）。

ADC トークンは有効期限の 120 秒前までメモリにキャッシュされます。HTTP 401 受信時は、プロセス内で失効した環境変数トークンを無効化し、更新した ADC トークンへ切り替えます。

### 対話環境での `gcloud` セットアップ

```bash
gcloud auth application-default login \
  --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory

gcloud auth application-default set-quota-project <YOUR_GCP_PROJECT_ID>

colab-cli check
```

### ヘッドレス運用（ブラウザなし・`gcloud` CLI なし）

- **前提：クオータプロジェクトで Colab API（colaboratory.googleapis.com）が有効化されていること。** ADC 等のユーザー認証では、トークンが有効でもクオータプロジェクト未設定だと API が 403 を返します。有効化はコンソール（https://console.developers.google.com/apis/api/colaboratory.googleapis.com/overview?project=<YOUR_GCP_PROJECT_ID>）から行い、反映まで数分待ちます。`colab-cli check` はクオータプロジェクト未設定を `[ACTION REQUIRED]` として報告します。
- 有効期限の短い `COLAB_API_TOKEN`（約 1 時間）を `.env` に固定する運用は推奨しません。
- 別端末等で取得した `application_default_credentials.json`（`refresh_token` と `quota_project_id` を含む）を `~/.config/gcloud/application_default_credentials.json` に `chmod 600` で配置し、`.env` または環境変数には `COLAB_QUOTA_PROJECT` のみを設定します。
- これにより、`gcloud` CLI が存在しない環境でも `ColabConfig` が `token_uri` に対してアクセストークンを直接再発行します。

### 環境変数一覧

| 変数名 | 用途 | 備考 |
| :--- | :--- | :--- |
| `COLAB_QUOTA_PROJECT` | GCP クオータプロジェクト ID | `GOOGLE_CLOUD_QUOTA_PROJECT`, `GOOGLE_CLOUD_PROJECT`, `GCLOUD_PROJECT`, ADC JSON の `quota_project_id` も参照 |
| `COLAB_API_TOKEN` | 明示的アクセストークン | 401 発生時はプロセス内で無効化し ADC へ切替（`GOOGLE_OAUTH_TOKEN`, `GCLOUD_AUTH_TOKEN` も参照） |
| `GOOGLE_APPLICATION_CREDENTIALS` | ADC JSON のカスタムパス | 未指定時は `~/.config/gcloud/application_default_credentials.json` |
| `COLAB_MCP_ENDPOINT` | Hosted MCP エンドポイントの上書き | 未指定時は `https://colaboratory.googleapis.com/mcp` |
| `COLAB_IGNORE_CWD_DOTENV` | 作業ディレクトリ `.env` の無視 | `1` または `true` で `~/.env.colab` のみ読込 |
| `COLAB_CIRCUIT_STATE_PATH` | プロセス跨ぎサーキットブレーカー状態ファイル | CLI 既定は `~/.cache/colab_tools/circuit_breaker.json`（`none`/`off`/`0` で無効化） |
| `COLAB_SKIP_LIVE_TESTS` | ライブテストのスキップ | `1` または `true` で `run_tests.py` の `test_live_mcp.py` を除外 |

---

## 使い方

### Python SDK

```python
from colab_mcp.agent import ColabAgentHarness

with ColabAgentHarness(
    auto_teardown=True,
    default_accelerator="T4",
    validate_spec=True,
    timeout=120,
    allowed_local_dir="./workspace",
    persist_circuit_state=True,  # colab-cli とサーキットブレーカー状態を共有
) as agent:
    agent.ensure_runtime(
        accelerators=["G4", "A100", "L4", "T4"],
        shape="SHAPE_HIGHMEM",
        min_vram_gb=48.0,  # nvidia-smi 実測 GiB を検証し、未達なら所有ランタイムを即切断
    )
    print("Hardware:", agent.last_hardware_probe)
    result = agent.execute("import torch; print(torch.cuda.is_available())")
    print(result["status"], result["output"])
```

> **`min_vram_gb` の目安**: `probe_hardware()` は `nvidia-smi` の**実測 GiB** を返すため、公称 GB よりわずかに小さくなります（T4 `~15.0 GiB`、L4 `~22.5 GiB`、A100-40GB `~39.6–40.0 GiB`、A100-80GB `~79.4–80.0 GiB`）。L4 狙いなら `20`〜`22`、40GB A100 を弾いて 80GB を狙うなら `48`〜`70` を指定してください。

#### アカウント制限・HTTP 503 サーキットブレーカー

Colab の `HTTP 503` は一時的な在庫不足だけでなく、アカウント制限（`outcome: 5` / `DENYLISTED`）の場合があります。`ColabAgentHarness` はフォールバック間に待機（`fallback_delay_seconds=2.0`）を入れ、制限シグナル検知時または連続 503 が上限（`max_consecutive_503=2`）に達するとサーキットブレーカーを開いて以後の割り当てを遮断します。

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
            raise RuntimeError(f"ブラウザで Colab を確認してください: {result['error']}")
except AccountRestrictedError as e:
    # ループで再試行せず即停止し、https://colab.research.google.com を確認する
    # 確認・解除後のみ agent.reset_circuit_breaker() で手動リセット可能
    raise SystemExit(f"制限検知またはサーキットブレーカー作動 ({agent.circuit_open}): {e}")
```

#### プロセス跨ぎサーキットブレーカー永続化（`CircuitBreakerStore`）

`CircuitBreakerStore`（`colab_mcp/state.py`）は `circuit_open`・`consecutive_503`・`opened_at`・任意の `cooldown_until` を原子的書き込み（一時ファイル + `fsync` + `os.replace` + POSIX `flock`）で JSON に保存し、別プロセス／cron 間で遮断状態を共有します。

- `colab-cli` では既定で `~/.cache/colab_tools/circuit_breaker.json` に保存されます（`COLAB_CIRCUIT_STATE_PATH` または `--circuit-state-path` で変更、`--no-circuit-state` で無効化）。
- `--circuit-cooldown` / `circuit_cooldown_seconds` の自動解除は連続 503 遮断時のみ有効で、明示的な `DENYLISTED` / `outcome: 5` 遮断は常に手動リセット（`colab-cli circuit reset`）が必要です。
- 破損 JSON や辞書以外の不正データは `<path>.corrupt.<YYYYMMDDTHHMMSSZ>` へ退避してからクローズ扱いへフォールバックします。
- Python API では `ColabAgentHarness(circuit_state_path=...)` または `persist_circuit_state=True` を指定します。

#### デタッチジョブ実行（`DetachedJobRunner` / `JobStatusStore`）

切断やプロセス再起動を跨ぐ長時間ジョブ向けに、明示的な状態機械（`JobState`: `PENDING`, `RUNNING`, `SUCCEEDED`, `FAILED`, `UNKNOWN`, `CANCELLED`）と原子的 JSON 永続化（`JobStatusStore`）を提供します。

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

#### ファイル同期と実行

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

#### LRO ポーリング付き REST API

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

#### LLM ツール定義と実行ディスパッチ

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

進捗メッセージは `stderr`、結果は純粋な JSON として `stdout` に出力されるため、`jq` 等のパイプ処理とそのまま組み合わせられます。

```bash
# 設定確認
colab-cli check

# アカウント・ハードウェアスペック確認
colab-cli subscription
colab-cli specs

# ランタイム操作（connectionInfo.token は既定で ***REDACTED*** にマスク表示）
colab-cli runtimes list
colab-cli runtimes create --gpu G4,A100,L4,T4 --shape highmem --fallback-delay 2.0 --max-consecutive-503 2 | jq .
colab-cli runtimes get <RUNTIME_NAME>          # 生トークンが必要な場合のみ --show-secrets を指定
colab-cli runtimes delete <RUNTIME_NAME>

# プロセス跨ぎサーキットブレーカー状態の確認・リセット
colab-cli circuit status
colab-cli circuit reset
colab-cli runtimes create --gpu T4 --circuit-state-path ./state/cb.json --circuit-cooldown 600
colab-cli runtimes create --gpu T4 --no-circuit-state

# セッション操作と実行
colab-cli sessions create <RUNTIME_NAME>
colab-cli sessions list <RUNTIME_NAME>
colab-cli exec --session <SESSION_NAME> -c "print('hello')" --timeout 120
colab-cli sessions delete <SESSION_NAME>

# ストリーミングファイル転送（ローカル親ディレクトリ自動作成＋アトミック書き込み）
colab-cli files upload <RUNTIME_NAME> ./local.bin content/remote.bin --verify  # サイズ + MD5 着弾検証
colab-cli files download <RUNTIME_NAME> content/remote.bin ./outputs/downloaded.bin

# 自律実行ワンライナーとツール定義出力（--cpu / --gpu / --tpu は排他）
colab-cli agent run --cpu --validate-spec --teardown -c "print('CPU OK')"
colab-cli agent run --gpu G4,A100,L4,T4 --shape highmem --min-vram-gb 48 --fallback-delay 2.0 --max-consecutive-503 2 --teardown --timeout 120 -f train.py
colab-cli agent tools --format openai
colab-cli agent tools --format anthropic

# Stdio MCP プロキシ
colab-cli proxy
```

### MCP クライアント設定

ADC 自動更新を利用する場合、`COLAB_QUOTA_PROJECT` のみを指定する設定例（[`examples/mcp_config.json`](examples/mcp_config.json)）：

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

### 同梱エージェントスキル

- **[`skills/colab-tools/SKILL.md`](skills/colab-tools/SKILL.md)**: 本リポジトリの `colab-cli` / `ColabAgentHarness` / LLM ツール定義 / stdio MCP プロキシを AI エージェントがそのまま組み込むためのリファレンス（フォールバック、`min_vram_gb` の GiB 目安、返り値スキーマ含む）。
- **[`skills/colab-operator/SKILL.md`](skills/colab-operator/SKILL.md)**: 公式 `colab` CLI を使用するターミナルエージェント向けリファレンス（[`googlecolab/google-colab-cli`](https://github.com/googlecolab/google-colab-cli) 由来の抜粋）。

---

## セキュリティ

- **URL 検証 (`ColabConfig.validate_url`)**: `https://` およびループバックホスト（`localhost`, `127.0.0.1`, `::1`）上の `http://` のみを許可します。
- **機密値のマスク (`ColabConfig.redact_secrets`)**: CLI のランタイム出力や `execute_agent_tool("colab_list_runtimes")` において、`token`、`access_token`、`refresh_token`、`client_secret`、`authorization` および平文中の `Bearer <token>` を既定で `***REDACTED***` に置換します。
- **ファイル転送サンドボックス (`allowed_local_dir`)**: `os.path.realpath()` と `os.path.commonpath()` により、エージェントの `upload_files` / `download_files` を指定ディレクトリ配下に制限し、`../` トラバーサルや外部シンボリックリンクを拒否します。
- **スレッドセーフな設定キャッシュ**: `ColabConfig` のトークンキャッシュおよび `.env` 読み込みを `threading.RLock` で保護しています。
- **作業ディレクトリ `.env` の無効化**: `COLAB_IGNORE_CWD_DOTENV=1` を指定すると、カレントディレクトリの `.env` / `.env.colab` を読み込みません。
- **HTTP 503 / アカウント制限サーキットブレーカー**: `outcome: 5` や `DENYLISTED` 等の制限シグナル検知時は `AccountRestrictedError`（`retryable=False`）を送出し、フォールバックやリトライを即停止してサーキットブレーカーを開きます（連続 503 上限 `--max-consecutive-503` 既定 `2`、フォールバック間隔 `--fallback-delay` 既定 `2.0` 秒）。公式 `colab` CLI 併用時は [`skills/colab-operator/SKILL.md`](skills/colab-operator/SKILL.md) に従い `google-colab-cli >= 0.8.1` で `COLAB_CLI_ASSIGN_RETRIES=0` と `--logtostderr` を指定してください。
- **静的解析**: [`.github/workflows/ci.yml`](.github/workflows/ci.yml) で `ruff`、`mypy`、`bandit -r colab_mcp` および `pip-audit` を実行しています。

---

## テスト

```bash
# 開発用ツール（pytest, ruff, mypy, bandit）のインストール
pip install -e ".[dev]"

# 全テスト実行（単体・統合・ライブ MCP スキーマ契約テスト）
python3 run_tests.py
pytest -v

# オフライン単体テストのみ実行
python3 run_tests.py --offline

# 静的解析・型チェック・構文確認・SAST
ruff check colab_mcp tests
mypy colab_mcp
python3 -m compileall -q colab_mcp tests examples
bandit -r colab_mcp
```

---

## ライセンスと出典

- 本リポジトリ独自のコードおよびドキュメントは **MIT License**（[`LICENSE`](LICENSE)）の下で提供されます。
- [`skills/colab-operator/SKILL.md`](skills/colab-operator/SKILL.md) は [`googlecolab/google-colab-cli`](https://github.com/googlecolab/google-colab-cli)（`Copyright 2026 Google LLC`）同梱の `colab_cli/SKILL.md` を抜粋・再構成した派生ファイルであり、**Apache License, Version 2.0**（[`skills/colab-operator/LICENSE`](skills/colab-operator/LICENSE) および [`NOTICE`](NOTICE)）に従って配布しています。
- **免責事項**: 本プロジェクトは非公式の独立ツールであり、Google LLC による公式提供・承認・後援を受けたものではありません。「Google Colab」および「Colaboratory」は Google LLC の商標です。
