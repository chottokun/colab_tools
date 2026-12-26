"""Autonomous Agent Harness for Google Colab.

Provides high-level lifecycle management, session isolation, hardware spec
eligibility checks, auto-provisioning (CPU/GPU/TPU), automatic proxy token
refresh, context-optimized code execution, and safe teardown for AI agents.
"""

import datetime
import json
import os
import sys
import time
import urllib.error
import uuid
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from ..config import ColabConfig
from ..jupyter_proxy import JupyterProxy
from ..mcp_client import ColabMCPClient, extract_tool_payload
from .context import ContextOptimizer


class ColabAgentHarness:
    """High-level management harness designed specifically for autonomous AI agents."""

    TOKEN_REFRESH_MARGIN_SECONDS = 300  # Refresh proxy token 5 minutes before expiry
    UNHEALTHY_STATES = frozenset(
        {
            "DELETING",
            "FAILED",
            "ERROR",
            "TERMINATED",
            "STOPPING",
            "STOPPED",
            "STATE_UNSPECIFIED",
        }
    )
    _HW_PROBE_PREFIX = "__COLAB_HW_PROBE__:"
    # 関数スコープに閉じ実行後に削除することで、カーネルのグローバル名前空間を汚さない
    _HARDWARE_PROBE_CODE = """
def __colab_hw_probe():
    import json, shutil, subprocess
    gpus = []
    if shutil.which("nvidia-smi"):
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=False,
        )
        if proc.returncode == 0:
            for line in proc.stdout.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 2:
                    try:
                        gpus.append({"name": parts[0], "vram_mib": int(float(parts[1]))})
                    except ValueError:
                        pass
    ram_gb = 0.0
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    ram_gb = round(int(line.split()[1]) / (1024 * 1024), 2)
                    break
    except OSError:
        pass
    max_vram_mib = max((g["vram_mib"] for g in gpus), default=0)
    print("__COLAB_HW_PROBE__:" + json.dumps({
        "gpu_name": gpus[0]["name"] if gpus else "NONE",
        "gpu_count": len(gpus),
        "vram_mib": max_vram_mib,
        "vram_gb": round(max_vram_mib / 1024.0, 2),
        "ram_gb": ram_gb,
        "gpus": gpus,
    }))
__colab_hw_probe()
del __colab_hw_probe
""".strip()

    def __init__(
        self,
        access_token: Optional[str] = None,
        auto_teardown: bool = False,
        default_accelerator: str = "T4",
        validate_spec: bool = False,
        quota_project: Optional[str] = None,
        timeout: int = ColabConfig.DEFAULT_HTTP_TIMEOUT,
        allowed_local_dir: Optional[str] = None,
    ):
        self.client = ColabMCPClient(
            access_token=access_token,
            timeout=timeout,
            quota_project=quota_project,
        )
        self.auto_teardown = auto_teardown
        self.default_accelerator = default_accelerator.upper()
        self.validate_spec = validate_spec
        self.timeout = timeout
        self.allowed_local_dir: Optional[str] = (
            os.path.realpath(allowed_local_dir) if allowed_local_dir else None
        )

        self.active_runtime: Optional[str] = None
        self.active_session: Optional[str] = None
        self.runtime_connection: Optional[Dict[str, Any]] = None
        self.active_runtime_spec: Optional[Dict[str, str]] = None
        self.last_hardware_probe: Optional[Dict[str, Any]] = None
        self._probed_runtime: Optional[str] = None
        self._owns_runtime: bool = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.auto_teardown:
            self.teardown()

    @staticmethod
    def _resolve_variant(accelerator: str) -> str:
        acc = accelerator.upper()
        if acc in ("NONE", "CPU", ""):
            return "VARIANT_CPU"
        if acc.startswith("V") or "TPU" in acc:
            return "VARIANT_TPU"
        return "VARIANT_GPU"

    @classmethod
    def _parse_accelerators(
        cls,
        accelerator: Optional[str],
        accelerators: Optional[Sequence[str]],
        default_accelerator: str,
    ) -> List[str]:
        """単一指定・カンマ区切り・シーケンスを優先順位付きの一意なリストへ正規化する。"""
        raw_items: List[str] = []
        if accelerator is not None and accelerators is not None:
            raw_items.extend(str(accelerator).split(","))
            for item in accelerators:
                raw_items.extend(str(item).split(","))
        elif accelerators is not None:
            for item in accelerators:
                raw_items.extend(str(item).split(","))
        elif accelerator is not None:
            raw_items.extend(str(accelerator).split(","))
        else:
            raw_items.extend(str(default_accelerator).split(","))

        result: List[str] = []
        seen: Set[str] = set()
        for item in raw_items:
            cleaned = item.strip().upper()
            if not cleaned:
                continue
            normalized = "NONE" if cleaned == "CPU" else cleaned
            if normalized not in seen:
                seen.add(normalized)
                result.append(normalized)
        return result or ["NONE"]

    @staticmethod
    def _is_capacity_or_fallback_error(err: Exception) -> bool:
        """容量不足・割当不可など次候補アクセラレータへフォールバックすべきエラーか判定する。

        TimeoutError はサーバー側で確保完了済みの可能性があるため対象外（二重確保防止）。
        """
        msg = str(err).lower()
        markers = (
            "http 503",
            "unavailable",
            "resource_exhausted",
            "failed_precondition",
            "precondition check failed",
            "capacity",
            "not available",
        )
        return any(m in msg for m in markers)

    def _fetch_eligible_specs(self) -> Optional[List[Dict[str, Any]]]:
        """利用可能な runtimeSpecs 一覧を取得する（空なら None）。"""
        specs_raw = self.client.list_runtime_specs()
        payload = extract_tool_payload(specs_raw)
        specs = payload.get("runtimeSpecs", [])
        if not specs:
            return None
        return [entry.get("key", {}) for entry in specs if entry.get("eligible")]

    @staticmethod
    def _matches_spec_key(
        key: Dict[str, Any], variant: str, accelerator: str, shape: str
    ) -> bool:
        return (
            key.get("variant") == variant
            and key.get("accelerator", "").upper() == accelerator.upper()
            and key.get("shape") == shape
        )

    def _validate_runtime_spec(
        self, variant: str, accelerator: str, shape: str
    ) -> None:
        """Checks eligibility against `list_runtime_specs` before provisioning."""
        eligible_specs = self._fetch_eligible_specs()
        if eligible_specs is None:
            return
        if any(
            self._matches_spec_key(k, variant, accelerator, shape)
            for k in eligible_specs
        ):
            return

        available_desc = ", ".join(
            f"{k.get('variant')}/{k.get('accelerator')}/{k.get('shape')}"
            for k in eligible_specs
        )
        raise ValueError(
            f"Requested runtime spec ({variant}/{accelerator}/{shape}) is not eligible "
            f"for your subscription. Eligible specs: [{available_desc}]"
        )

    def _validate_local_path(self, local_path: str) -> str:
        """allowed_local_dir 指定時にローカルパスがその配下に収まることを検証する。"""
        if self.allowed_local_dir is None:
            return local_path
        resolved = os.path.realpath(local_path)
        try:
            common = os.path.commonpath([self.allowed_local_dir, resolved])
        except ValueError as e:
            raise ValueError(
                f"Local path '{local_path}' is outside allowed_local_dir '{self.allowed_local_dir}'"
            ) from e
        if common != self.allowed_local_dir:
            raise ValueError(
                f"Local path '{local_path}' is outside allowed_local_dir '{self.allowed_local_dir}'"
            )
        return resolved

    def probe_hardware(self, force: bool = False) -> Dict[str, Any]:
        """接続中ランタイムの実 GPU 名・VRAM（GiB）・システム RAM を実測する（ランタイム単位でキャッシュ）。"""
        if (
            not force
            and self.last_hardware_probe is not None
            and self._probed_runtime == self.active_runtime
        ):
            return self.last_hardware_probe

        res = self.execute(self._HARDWARE_PROBE_CODE)
        if res.get("status") != "SUCCESS":
            raise RuntimeError(f"Hardware probe execution failed: {res.get('error') or res}")

        stdout = res.get("stdout") or res.get("output") or ""
        for line in reversed(stdout.splitlines()):
            if line.startswith(self._HW_PROBE_PREFIX):
                data = json.loads(line[len(self._HW_PROBE_PREFIX) :])
                self.last_hardware_probe = data
                self._probed_runtime = self.active_runtime
                return data
        raise RuntimeError(f"Hardware probe output could not be parsed: {stdout[:200]}")

    def _verify_min_vram(
        self, min_vram_gb: float, teardown_on_mismatch: bool = True
    ) -> Dict[str, Any]:
        """実測 VRAM が min_vram_gb（GiB）を満たすか検証し、未達なら即切断して例外を送出する。"""
        probe = self.probe_hardware()
        actual_gb = float(probe.get("vram_gb", 0.0))
        if actual_gb < min_vram_gb:
            gpu_name = probe.get("gpu_name", "UNKNOWN")
            if teardown_on_mismatch:
                self.teardown()
            raise RuntimeError(
                f"Allocated GPU ({gpu_name}, {actual_gb} GB VRAM) is below "
                f"required min_vram_gb={min_vram_gb} GB."
            )
        return probe

    def _reset_probe_cache(self) -> None:
        self.last_hardware_probe = None
        self._probed_runtime = None

    def ensure_runtime(
        self,
        accelerator: Optional[str] = None,
        shape: str = "SHAPE_STANDARD",
        reuse_existing: bool = True,
        accelerators: Optional[Sequence[str]] = None,
        min_vram_gb: Optional[float] = None,
        teardown_on_mismatch: bool = True,
    ) -> str:
        """優先順位リストに従って既存ランタイムを再利用、またはフォールバック付きで新規確保する。"""
        candidates = self._parse_accelerators(
            accelerator, accelerators, self.default_accelerator
        )
        candidate_specs: List[Tuple[str, str]] = []
        for acc in candidates:
            variant = self._resolve_variant(acc)
            normalized_acc = "NONE" if variant == "VARIANT_CPU" else acc
            candidate_specs.append((variant, normalized_acc))

        rejected_runtimes: Set[str] = set()

        # 0. reuse_existing=True かつ保持中の自ランタイムが候補と一致する場合は list_runtimes をスキップ
        if reuse_existing and self.active_runtime and self.active_runtime_spec:
            cur = self.active_runtime_spec
            if cur.get("shape") == shape and any(
                cur.get("variant") == v and cur.get("accelerator") == a
                for v, a in candidate_specs
            ):
                if min_vram_gb is None:
                    return self.active_runtime
                probe = self.probe_hardware()
                actual_gb = float(probe.get("vram_gb", 0.0))
                if actual_gb >= min_vram_gb:
                    return self.active_runtime
                if not self._owns_runtime:
                    skipped_name = self.active_runtime
                    sys.stderr.write(
                        f"[ColabAgentHarness] Existing unowned runtime {skipped_name} "
                        f"({probe.get('gpu_name', 'UNKNOWN')}, {actual_gb} GB VRAM) is below "
                        f"min_vram_gb={min_vram_gb}; skipping without deleting.\n"
                    )
                    sys.stderr.flush()
                    rejected_runtimes.add(skipped_name)
                    self.teardown()
                else:
                    self._verify_min_vram(min_vram_gb, teardown_on_mismatch)

        # 1. 既存ランタイムの再利用（候補の優先順位に従って探索）
        if reuse_existing:
            runtimes_resp = self.client.list_runtimes()
            payload = extract_tool_payload(runtimes_resp)
            runtimes = payload.get("runtimes", [])
            for variant, normalized_acc in candidate_specs:
                for rt in runtimes:
                    rt_name = rt["name"]
                    if rt_name in rejected_runtimes:
                        continue
                    state = str(rt.get("state") or "").upper()
                    if state in self.UNHEALTHY_STATES:
                        continue
                    spec = rt.get("runtimeSpec", {})
                    rt_acc = spec.get("accelerator", "").upper()
                    rt_var = spec.get("variant", "")
                    rt_shape = spec.get("shape", "SHAPE_STANDARD")
                    # shape が一致する場合のみ既存ランタイムを再利用し、メモリ不足を防ぐ
                    if rt_shape == shape and (
                        (variant == "VARIANT_CPU" and rt_var == "VARIANT_CPU")
                        or (rt_var == variant and rt_acc == normalized_acc)
                    ):
                        is_same = rt_name == self.active_runtime
                        # 既に保持中の自己作成ランタイムと一致する場合は所有権フラグを上書きしない
                        if not is_same:
                            self._owns_runtime = False
                            self._reset_probe_cache()
                        self.active_runtime = rt_name
                        self.runtime_connection = rt.get("connectionInfo")
                        self.active_runtime_spec = {
                            "variant": rt_var,
                            "accelerator": rt_acc or normalized_acc,
                            "shape": rt_shape,
                        }
                        if min_vram_gb is not None:
                            probe = self.probe_hardware()
                            actual_gb = float(probe.get("vram_gb", 0.0))
                            if actual_gb < min_vram_gb:
                                if not self._owns_runtime:
                                    sys.stderr.write(
                                        f"[ColabAgentHarness] Existing unowned runtime {rt_name} "
                                        f"({probe.get('gpu_name', 'UNKNOWN')}, {actual_gb} GB VRAM) is below "
                                        f"min_vram_gb={min_vram_gb}; skipping without deleting.\n"
                                    )
                                    sys.stderr.flush()
                                    rejected_runtimes.add(rt_name)
                                    self.teardown()
                                    continue
                                self._verify_min_vram(min_vram_gb, teardown_on_mismatch)
                        return self.active_runtime

        # 2. 新規プロビジョニング前の適格性チェック
        eligible_specs = self._fetch_eligible_specs() if self.validate_spec else None
        provision_targets: List[Tuple[str, str]] = []
        for variant, normalized_acc in candidate_specs:
            if eligible_specs is not None and not any(
                self._matches_spec_key(k, variant, normalized_acc, shape)
                for k in eligible_specs
            ):
                continue
            provision_targets.append((variant, normalized_acc))

        if eligible_specs is not None and not provision_targets:
            available_desc = ", ".join(
                f"{k.get('variant')}/{k.get('accelerator')}/{k.get('shape')}"
                for k in eligible_specs
            )
            requested_desc = ", ".join(f"{v}/{a}/{shape}" for v, a in candidate_specs)
            raise ValueError(
                f"Requested runtime spec ({requested_desc}) is not eligible "
                f"for your subscription. Eligible specs: [{available_desc}]"
            )

        # 3. 候補順にフォールバックしながら create_runtime を試行
        errors: List[str] = []
        for idx, (variant, normalized_acc) in enumerate(provision_targets):
            spec = {
                "variant": variant,
                "accelerator": normalized_acc,
                "shape": shape,
            }
            try:
                res = self.client.create_runtime(spec=spec)
            except RuntimeError as e:
                errors.append(f"{normalized_acc}: {e}")
                has_next = idx + 1 < len(provision_targets)
                if has_next and self._is_capacity_or_fallback_error(e):
                    next_acc = provision_targets[idx + 1][1]
                    sys.stderr.write(
                        f"[ColabAgentHarness] {normalized_acc} unavailable, "
                        f"falling back to {next_acc}...\n"
                    )
                    sys.stderr.flush()
                    continue
                raise

            rt_data = extract_tool_payload(res)
            if "runtime" in rt_data and isinstance(rt_data["runtime"], dict):
                rt_data = rt_data["runtime"]

            self.active_runtime = rt_data.get("name")
            self.runtime_connection = rt_data.get("connectionInfo")
            if not self.active_runtime:
                raise RuntimeError(f"Failed to obtain runtime name from response: {res}")
            self.active_runtime_spec = spec
            self._owns_runtime = True
            self._reset_probe_cache()

            if min_vram_gb is not None:
                # 新規確保直後の VRAM 未達は容量エラーではないためフォールバックせず即検証・切断する
                self._verify_min_vram(min_vram_gb, teardown_on_mismatch)
            return self.active_runtime

        raise RuntimeError(
            "All candidate accelerators failed to provision: " + "; ".join(errors)
        )

    @staticmethod
    def _is_transient_error(err: Exception) -> bool:
        """一時的なサーバー障害・レート制限・タイムアウト等のリトライ対象エラーか判定する。"""
        if isinstance(err, TimeoutError):
            return True
        if isinstance(err, urllib.error.URLError) and not isinstance(
            err, urllib.error.HTTPError
        ):
            return True
        msg = str(err).lower()
        transient_markers = (
            "deadline_exceeded",
            "deadline exceeded",
            "timed out",
            "unavailable",
            "resource_exhausted",
            "http 429",
            "http 502",
            "http 503",
            "http 504",
        )
        return any(marker in msg for marker in transient_markers)

    def ensure_session(self, runtime_name: Optional[str] = None) -> str:
        """エージェント用の独立した Jupyter カーネルセッションを確保する（一時障害時は同一 sessionId で再試行）。"""
        rt = runtime_name or self.active_runtime
        if not rt:
            rt = self.ensure_runtime()

        if self.active_session and self.active_session.startswith(rt):
            return self.active_session

        session_id = f"agent-{uuid.uuid4().hex[:8]}"
        max_retries = 2
        for attempt in range(max_retries + 1):
            try:
                res = self.client.create_session(runtime_name=rt, session_id=session_id)
                payload = extract_tool_payload(res)
                sess_name = payload.get("name") or f"{rt}/sessions/{session_id}"
                self.active_session = sess_name
                return self.active_session
            except (RuntimeError, TimeoutError, urllib.error.URLError) as e:
                if self._is_transient_error(e) and attempt < max_retries:
                    time.sleep(2 ** (attempt + 1))
                    continue
                raise

        raise RuntimeError("セッション作成のリトライ回数を超過しました。")

    def execute(self, code: str, timeout_retries: int = 2) -> Dict[str, Any]:
        """Executes code in the agent's session with context optimization & resumable retry."""
        exec_id = str(uuid.uuid4())
        try:
            session = self.ensure_session()
        except (RuntimeError, ValueError, TimeoutError, urllib.error.URLError) as e:
            return {
                "status": "ERROR",
                "execution_id": exec_id,
                "error": {"name": type(e).__name__, "value": str(e), "traceback": []},
                "output": "",
                "output_truncated": False,
            }

        for attempt in range(timeout_retries + 1):
            try:
                raw_res = self.client.execute_code(
                    code=code, session=session, execution_id=exec_id
                )
                return ContextOptimizer.format_execution_result(raw_res)
            except (RuntimeError, TimeoutError, urllib.error.URLError) as e:
                if self._is_transient_error(e) and attempt < timeout_retries:
                    time.sleep(min(2 ** (attempt + 1), 8))
                    continue  # 同一 execution_id で再接続・再試行する
                return {
                    "status": "ERROR",
                    "execution_id": exec_id,
                    "error": {"name": type(e).__name__, "value": str(e), "traceback": []},
                    "output": "",
                    "output_truncated": False,
                }
        return {
            "status": "ERROR",
            "execution_id": exec_id,
            "error": {"name": "TimeoutError", "value": "Execution retries exhausted.", "traceback": []},
            "output": "",
            "output_truncated": False,
        }

    def _transfer_with_token_retry(self, transfer_fn) -> Any:
        """プロキシトークンの期限切れ（HTTP 401/403）時に 1 回だけトークン更新して再試行する。"""
        for attempt in range(2):
            conn = self._get_connection_info(force_refresh=(attempt > 0))
            if not conn.get("url") or not conn.get("token"):
                raise RuntimeError("ファイル転送に必要なランタイム connectionInfo が取得できません。")
            try:
                return transfer_fn(conn["url"], conn["token"])
            except RuntimeError as e:
                msg = str(e)
                if attempt == 0 and ("HTTP 401" in msg or "HTTP 403" in msg):
                    continue
                raise

    def sync_and_run(
        self,
        code: str,
        upload_files: Optional[Dict[str, str]] = None,
        download_files: Optional[Dict[str, str]] = None,
        accelerator: Optional[str] = None,
        shape: Optional[str] = None,
        accelerators: Optional[Sequence[str]] = None,
        min_vram_gb: Optional[float] = None,
    ) -> Dict[str, Any]:
        """End-to-end agent task: upload dependencies, run code, and retrieve outputs.

        Args:
            code: Python code to run
            upload_files: {local_path: remote_path_in_content}
            download_files: {remote_path_in_content: local_path}
            accelerator: Optional accelerator override (single or comma-separated fallback list)
            shape: Optional RAM shape override (SHAPE_STANDARD / SHAPE_HIGHMEM)
            accelerators: Optional prioritized list of fallback accelerators
            min_vram_gb: Optional minimum GPU VRAM (nvidia-smi actual GiB)
        """
        validated_uploads: Dict[str, str] = {}
        if upload_files:
            for local_p, remote_p in upload_files.items():
                validated_uploads[self._validate_local_path(local_p)] = remote_p

        validated_downloads: Dict[str, str] = {}
        if download_files:
            for remote_p, local_p in download_files.items():
                validated_downloads[remote_p] = self._validate_local_path(local_p)

        if (
            accelerator is not None
            or accelerators is not None
            or shape is not None
            or min_vram_gb is not None
        ):
            self.ensure_runtime(
                accelerator=accelerator,
                shape=shape or "SHAPE_STANDARD",
                accelerators=accelerators,
                min_vram_gb=min_vram_gb,
            )
        elif not self.active_runtime:
            self.ensure_runtime()

        # 1. ストリーミング形式でローカルファイルをアップロード
        if validated_uploads:
            for local_p, remote_p in validated_uploads.items():
                self._transfer_with_token_retry(
                    lambda url, tok, lp=local_p, rp=remote_p: JupyterProxy.upload_file_path(
                        url, tok, lp, rp, timeout=self.timeout
                    )
                )

        # 2. Execute code
        exec_result = self.execute(code)

        # 3. ストリーミング形式でリモートファイルをダウンロード
        if validated_downloads:
            for remote_p, local_p in validated_downloads.items():
                self._transfer_with_token_retry(
                    lambda url, tok, rp=remote_p, lp=local_p: JupyterProxy.download_file_to_path(
                        url, tok, rp, lp, timeout=self.timeout
                    )
                )

        return exec_result

    def teardown(
        self,
        force: bool = False,
        retries: int = 2,
        raise_on_error: bool = False,
    ) -> Dict[str, Any]:
        """セッションと（自己所有または force=True の）ランタイムを安全に解放する。"""
        errors: List[str] = []
        session_deleted = False
        runtime_deleted = False
        skipped_unowned_runtime = False

        sess_name = self.active_session
        if sess_name is not None:
            last_err: Optional[Exception] = None
            for attempt in range(retries + 1):
                try:
                    self.client.delete_session(sess_name)
                    self.active_session = None
                    session_deleted = True
                    last_err = None
                    break
                except Exception as e:
                    last_err = e
                    if attempt < retries:
                        time.sleep(0.2)
            if last_err is not None:
                msg = f"セッション削除に失敗しました ({sess_name}): {last_err}"
                sys.stderr.write(f"[ColabAgentHarness] 警告: {msg}\n")
                sys.stderr.flush()
                errors.append(msg)

        rt_name = self.active_runtime
        if rt_name is not None:
            if not (self._owns_runtime or force):
                # 他タスクと共有している既存ランタイムは誤削除せず参照のみ解除する
                skipped_unowned_runtime = True
                self.active_runtime = None
                self.runtime_connection = None
                self.active_runtime_spec = None
                self._reset_probe_cache()
                self._owns_runtime = False
            else:
                last_err = None
                for attempt in range(retries + 1):
                    try:
                        self.client.delete_runtime(rt_name, allow_missing=True)
                        self.active_runtime = None
                        self.runtime_connection = None
                        self.active_runtime_spec = None
                        self._reset_probe_cache()
                        self._owns_runtime = False
                        runtime_deleted = True
                        last_err = None
                        break
                    except Exception as e:
                        last_err = e
                        if attempt < retries:
                            time.sleep(0.2)
                if last_err is not None:
                    msg = (
                        f"ランタイムの削除に失敗しました（課金継続の恐れあり） "
                        f"({rt_name}): {last_err}"
                    )
                    sys.stderr.write(f"[ColabAgentHarness] 警告: {msg}\n")
                    sys.stderr.flush()
                    errors.append(msg)

        if errors and raise_on_error:
            raise RuntimeError("; ".join(errors))

        return {
            "session_deleted": session_deleted,
            "runtime_deleted": runtime_deleted,
            "skipped_unowned_runtime": skipped_unowned_runtime,
            "errors": errors,
        }

    @classmethod
    def _is_connection_expired(cls, conn: Optional[Dict[str, Any]]) -> bool:
        if not conn or not conn.get("url") or not conn.get("token"):
            return True
        expire_str = conn.get("expireTime")
        if not expire_str:
            return False
        try:
            normalized = expire_str.replace("Z", "+00:00")
            expire_dt = datetime.datetime.fromisoformat(normalized)
            if expire_dt.tzinfo is None:
                expire_dt = expire_dt.replace(tzinfo=datetime.timezone.utc)
            now = datetime.datetime.now(datetime.timezone.utc)
            return (expire_dt - now).total_seconds() <= cls.TOKEN_REFRESH_MARGIN_SECONDS
        except ValueError:
            return False

    def _get_connection_info(self, force_refresh: bool = False) -> Dict[str, Any]:
        """Returns valid runtime connectionInfo, refreshing via get_runtime if near expiry."""
        needs_refresh = force_refresh or self._is_connection_expired(self.runtime_connection)
        if needs_refresh and self.active_runtime:
            info = self.client.get_runtime(self.active_runtime)
            rt = extract_tool_payload(info)
            if "runtime" in rt and isinstance(rt["runtime"], dict):
                rt = rt["runtime"]
            self.runtime_connection = rt.get("connectionInfo", {})
        return self.runtime_connection or {}
