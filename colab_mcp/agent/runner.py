"""Autonomous Agent Harness for Google Colab.

Provides high-level lifecycle management, session isolation, hardware spec
eligibility checks, auto-provisioning (CPU/GPU/TPU), automatic proxy token
refresh, context-optimized code execution, and safe teardown for AI agents.
"""

import base64
import datetime
import hashlib
import http.client
import inspect
import json
import math
import os
import sys
import time
import urllib.error
import uuid
from dataclasses import asdict
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from .._http import HTTPStatusError, classify_url_error_phase
from ..config import ColabConfig
from ..errors import (
    AccountRestrictedError,
    ChecksumMismatchError,
    FailurePhase,
    TransportError,
    is_account_restriction_error,
)
from ..jupyter_proxy import JupyterProxy, TransferReceipt
from ..mcp_client import ColabMCPClient, extract_tool_payload
from ..state import CircuitBreakerStore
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
    _UPLOAD_VERIFY_PREFIX = "__COLAB_UPLOAD_VERIFY__:"
    _B64_CHUNK_PREFIX = "__COLAB_B64_CHUNK__:"
    _B64_PROMOTE_PREFIX = "__COLAB_B64_PROMOTE__:"
    DEFAULT_BASE64_CHUNK_BYTES = 512 * 1024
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
        fallback_delay_seconds: float = 2.0,
        max_consecutive_503: int = 2,
        circuit_state_path: Optional[str] = None,
        persist_circuit_state: bool = False,
        circuit_cooldown_seconds: Optional[float] = None,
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
        delay = float(fallback_delay_seconds)
        if isinstance(fallback_delay_seconds, bool) or not math.isfinite(delay) or delay < 0:
            raise ValueError("fallback_delay_seconds must be a finite number >= 0")
        if isinstance(max_consecutive_503, bool) or int(max_consecutive_503) < 0:
            raise ValueError("max_consecutive_503 must be >= 0")
        self.fallback_delay_seconds: float = delay
        self.max_consecutive_503: int = int(max_consecutive_503)

        resolved_state_path: Optional[str]
        if circuit_state_path is not None:
            stripped = circuit_state_path.strip()
            resolved_state_path = (
                None
                if not stripped or stripped.lower() in ("none", "off", "0", "false")
                else os.path.expanduser(stripped)
            )
        elif persist_circuit_state:
            resolved_state_path = ColabConfig.get_circuit_state_path(
                default_enabled=True
            )
        else:
            resolved_state_path = ColabConfig.get_circuit_state_path(
                default_enabled=False
            )

        self._circuit_store: Optional[CircuitBreakerStore] = (
            CircuitBreakerStore(
                resolved_state_path,
                cooldown_seconds=circuit_cooldown_seconds,
            )
            if resolved_state_path is not None
            else None
        )

        self.active_runtime: Optional[str] = None
        self.active_session: Optional[str] = None
        self.runtime_connection: Optional[Dict[str, Any]] = None
        self.active_runtime_spec: Optional[Dict[str, str]] = None
        self.last_hardware_probe: Optional[Dict[str, Any]] = None
        self._probed_runtime: Optional[str] = None
        self._owns_runtime: bool = False
        self._consecutive_503: int = 0
        self._circuit_open: bool = False
        self._circuit_reason: Optional[str] = None

    @property
    def circuit_open(self) -> bool:
        """サーキットブレーカーが開いている（制限疑いで割当遮断中）かを返す。"""
        if self._circuit_store is not None:
            state = self._circuit_store.load()
            self._circuit_open = state.circuit_open
            self._circuit_reason = state.reason
            self._consecutive_503 = state.consecutive_503
            return state.circuit_open
        return self._circuit_open

    @property
    def circuit_reason(self) -> Optional[str]:
        """サーキットブレーカーが開いた理由を返す（閉じていれば None）。"""
        if self._circuit_store is not None:
            state = self._circuit_store.load()
            self._circuit_open = state.circuit_open
            self._circuit_reason = state.reason
            self._consecutive_503 = state.consecutive_503
            return state.reason
        return self._circuit_reason

    def _trip_circuit_breaker(
        self,
        reason: str,
        *,
        manual_reset_required: bool = True,
    ) -> None:
        """制限疑いまたは連続 503 検知時にサーキットブレーカーを開き警告を出力する。"""
        self._circuit_open = True
        self._circuit_reason = reason
        if self._circuit_store is not None:
            state = self._circuit_store.trip(
                reason,
                manual_reset_required=manual_reset_required,
                consecutive_503=self._consecutive_503,
            )
            self._circuit_open = state.circuit_open
            self._circuit_reason = state.reason
            self._consecutive_503 = state.consecutive_503
        sys.stderr.write(
            f"[ColabAgentHarness] WARNING: Circuit breaker tripped: {reason}\n"
        )
        sys.stderr.flush()

    def reset_circuit_breaker(self) -> None:
        """サーキットブレーカー状態と連続 503 カウンタを明示的にリセットする。"""
        self._circuit_open = False
        self._circuit_reason = None
        self._consecutive_503 = 0
        if self._circuit_store is not None:
            self._circuit_store.reset()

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
    def _is_http_503_error(err: Exception) -> bool:
        """例外が HTTP 503 応答を表しているか判定する。"""
        if isinstance(err, HTTPStatusError) and err.code == 503:
            return True
        if isinstance(err, TransportError) and err.http_status == 503:
            return True
        if isinstance(err, urllib.error.HTTPError) and err.code == 503:
            return True
        return "http 503" in str(err).lower()

    @staticmethod
    def _is_capacity_or_fallback_error(err: Exception) -> bool:
        """容量不足・割当不可など次候補アクセラレータへフォールバックすべきエラーか判定する。

        アカウント制限（outcome: 5 / DENYLISTED 等）や TimeoutError は対象外。
        """
        if is_account_restriction_error(err):
            return False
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

        res = self.execute(self._HARDWARE_PROBE_CODE, idempotent=True)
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
        if self.circuit_open:
            raise AccountRestrictedError(
                f"Runtime provisioning blocked by circuit breaker: {self.circuit_reason}",
                circuit_open=True,
            )

        errors: List[str] = []
        for idx, (variant, normalized_acc) in enumerate(provision_targets):
            spec = {
                "variant": variant,
                "accelerator": normalized_acc,
                "shape": shape,
            }
            try:
                res = self.client.create_runtime(spec=spec)
                rt_data = extract_tool_payload(res)
            except RuntimeError as e:
                errors.append(f"{normalized_acc}: {e}")
                if is_account_restriction_error(e):
                    self._trip_circuit_breaker(str(e), manual_reset_required=True)
                    if isinstance(e, AccountRestrictedError):
                        e.circuit_open = True
                        raise
                    raise AccountRestrictedError(
                        str(e),
                        http_status=getattr(e, "http_status", None),
                        body=getattr(e, "body", ""),
                        reason="account_restricted",
                        circuit_open=True,
                    ) from e
                if self._is_http_503_error(e):
                    if self._circuit_store is not None:
                        preview_count = self._circuit_store.load().consecutive_503 + 1
                        reason = (
                            f"Circuit breaker tripped after {preview_count} consecutive "
                            "HTTP 503 errors during runtime provisioning. Stop and check "
                            "https://colab.research.google.com for account restrictions before "
                            f"retrying. Last error: {e}"
                        )
                        cb_state = self._circuit_store.record_503(
                            reason,
                            max_consecutive_503=self.max_consecutive_503,
                        )
                        self._consecutive_503 = cb_state.consecutive_503
                        if cb_state.circuit_open:
                            final_reason = cb_state.reason or reason
                            self._circuit_open = True
                            self._circuit_reason = final_reason
                            sys.stderr.write(
                                f"[ColabAgentHarness] WARNING: Circuit breaker tripped: {final_reason}\n"
                            )
                            sys.stderr.flush()
                            raise AccountRestrictedError(
                                final_reason,
                                http_status=503,
                                body=getattr(e, "body", ""),
                                reason="consecutive_503",
                                circuit_open=True,
                            ) from e
                    else:
                        self._consecutive_503 += 1
                        if (
                            self.max_consecutive_503 > 0
                            and self._consecutive_503 >= self.max_consecutive_503
                        ):
                            reason = (
                                f"Circuit breaker tripped after {self._consecutive_503} consecutive "
                                "HTTP 503 errors during runtime provisioning. Stop and check "
                                "https://colab.research.google.com for account restrictions before "
                                f"retrying. Last error: {e}"
                            )
                            self._trip_circuit_breaker(reason, manual_reset_required=True)
                            raise AccountRestrictedError(
                                reason,
                                http_status=503,
                                body=getattr(e, "body", ""),
                                reason="consecutive_503",
                                circuit_open=True,
                            ) from e
                has_next = idx + 1 < len(provision_targets)
                if has_next and self._is_capacity_or_fallback_error(e):
                    next_acc = provision_targets[idx + 1][1]
                    sys.stderr.write(
                        f"[ColabAgentHarness] {normalized_acc} unavailable, "
                        f"falling back to {next_acc}...\n"
                    )
                    sys.stderr.flush()
                    if self.fallback_delay_seconds > 0:
                        time.sleep(self.fallback_delay_seconds)
                    continue
                raise

            if "runtime" in rt_data and isinstance(rt_data["runtime"], dict):
                rt_data = rt_data["runtime"]

            self.active_runtime = rt_data.get("name")
            self.runtime_connection = rt_data.get("connectionInfo")
            if not self.active_runtime:
                raise RuntimeError(f"Failed to obtain runtime name from response: {res}")
            self._consecutive_503 = 0
            if self._circuit_store is not None:
                self._circuit_store.record_success()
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

    _UNEXECUTED_MARKERS = (
        "not executed",
        "not_executed",
        "before execution",
        "did not execute",
        "未実行",
    )

    @classmethod
    def _is_explicitly_unexecuted(cls, text: str) -> bool:
        """応答本文やエラー文に『未実行』の明示が含まれているか判定する。"""
        lower = text.lower()
        return any(marker in lower for marker in cls._UNEXECUTED_MARKERS)

    @classmethod
    def _classify_execute_error(
        cls, err: Exception
    ) -> Tuple[FailurePhase, bool, Optional[int], bool]:
        """例外を (phase, explicitly_unexecuted, http_status, is_transient) へ分類する。"""
        if is_account_restriction_error(err):
            raw_status = getattr(err, "http_status", None)
            if not isinstance(raw_status, int) or isinstance(raw_status, bool):
                raw_code = getattr(err, "code", None)
                raw_status = (
                    raw_code
                    if isinstance(raw_code, int) and not isinstance(raw_code, bool)
                    else None
                )
            return ("server_error", False, raw_status, False)
        if isinstance(err, HTTPStatusError):
            code = err.code
            if code == 401:
                return ("not_sent", True, 401, True)
            explicit_unexec = cls._is_explicitly_unexecuted(f"{err.body} {err}")
            is_transient = code == 429 or code >= 500
            return ("server_error", explicit_unexec, code, is_transient)
        if isinstance(err, TransportError):
            is_transient = True
            if err.phase == "server_error" and err.http_status is not None:
                is_transient = err.http_status == 429 or err.http_status >= 500
            explicit_unexec = (
                True
                if err.phase == "not_sent"
                else (
                    err.phase == "server_error"
                    and cls._is_explicitly_unexecuted(str(err))
                )
            )
            return (err.phase, explicit_unexec, err.http_status, is_transient)
        if isinstance(err, urllib.error.HTTPError):
            code = err.code
            if code == 401:
                return ("not_sent", True, 401, True)
            body_text = ""
            if getattr(err, "fp", None) is not None:
                try:
                    raw = err.read()
                    if isinstance(raw, bytes):
                        body_text = raw.decode("utf-8", errors="replace")
                    elif isinstance(raw, str):
                        body_text = raw
                except Exception:
                    body_text = ""
            explicit_unexec = cls._is_explicitly_unexecuted(f"{body_text} {err}")
            is_transient = code == 429 or code >= 500
            return ("server_error", explicit_unexec, code, is_transient)
        if isinstance(
            err,
            (
                http.client.IncompleteRead,
                http.client.RemoteDisconnected,
                ConnectionResetError,
            ),
        ):
            return ("response_partial", False, None, True)
        if isinstance(err, (TimeoutError, BrokenPipeError)):
            return ("maybe_sent", False, None, True)
        if isinstance(err, urllib.error.URLError):
            phase = classify_url_error_phase(err)
            return (phase, phase == "not_sent", None, True)

        msg = str(err).lower()
        if "http 401" in msg:
            return ("not_sent", True, 401, True)
        if any(
            m in msg
            for m in (
                "incompleteread",
                "incomplete read",
                "remote disconnected",
                "connection reset",
            )
        ):
            return ("response_partial", False, None, True)
        if any(
            m in msg
            for m in (
                "timed out",
                "deadline_exceeded",
                "deadline exceeded",
                "broken pipe",
            )
        ):
            return ("maybe_sent", False, None, True)
        if any(
            m in msg
            for m in (
                "unavailable",
                "resource_exhausted",
                "http 429",
                "http 500",
                "http 502",
                "http 503",
                "http 504",
            )
        ):
            return ("server_error", cls._is_explicitly_unexecuted(str(err)), None, True)
        return ("server_error", False, None, False)

    @staticmethod
    def _invoke_probe(
        probe: Callable[..., Optional[bool]], exec_id: str
    ) -> Optional[bool]:
        """0 引数 `probe()` と 1 引数 `probe(exec_id)` の両シグネチャに対応する。"""
        sig = inspect.signature(probe)
        params = list(sig.parameters.values())
        accepts_arg = any(
            p.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.VAR_POSITIONAL,
            )
            for p in params
        )
        if accepts_arg:
            return probe(exec_id)
        return probe()

    @classmethod
    def _is_transient_error(cls, err: Exception) -> bool:
        """一時的なサーバー障害・レート制限・タイムアウト等のリトライ対象エラーか判定する。"""
        if is_account_restriction_error(err):
            return False
        if isinstance(err, TransportError):
            if err.phase in ("not_sent", "maybe_sent", "response_partial"):
                return True
            if err.http_status is not None:
                return err.http_status in (401, 429) or err.http_status >= 500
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

    def execute(
        self,
        code: str,
        timeout_retries: int = 2,
        idempotent: bool = False,
        probe: Optional[Callable[..., Optional[bool]]] = None,
    ) -> Dict[str, Any]:
        """Executes code in the agent's session with typed failure handling and idempotency guard."""
        exec_id = str(uuid.uuid4())
        try:
            session = self.ensure_session()
        except (RuntimeError, ValueError, TimeoutError, urllib.error.URLError) as e:
            err_dict: Dict[str, Any] = {
                "name": type(e).__name__,
                "value": str(e),
                "traceback": [],
            }
            if is_account_restriction_error(e):
                if not self._circuit_open:
                    self._trip_circuit_breaker(str(e))
                err_dict["account_restricted"] = True
                err_dict["circuit_open"] = self._circuit_open
                retryable = False
            else:
                retryable = self._is_transient_error(e)
            return {
                "status": "ERROR",
                "execution_id": exec_id,
                "error": err_dict,
                "output": "",
                "output_truncated": False,
                "attempts": 0,
                "failure_phase": "not_sent",
                "retryable": retryable,
                "probe_result": None,
            }

        attempts = 0
        retry_count = 0
        probe_used = False
        probe_result: Optional[bool] = None

        def _error_result(
            status: str,
            err: Exception,
            phase: FailurePhase,
            retryable: bool,
            account_restricted: bool = False,
        ) -> Dict[str, Any]:
            err_dict: Dict[str, Any] = {
                "name": type(err).__name__,
                "value": str(err),
                "traceback": [],
            }
            if phase == "response_partial":
                if isinstance(err, TransportError):
                    partial_bytes = err.partial_bytes
                else:
                    partial_bytes = len(getattr(err, "partial", None) or b"")
                err_dict["partial_bytes"] = partial_bytes
            if account_restricted:
                err_dict["account_restricted"] = True
                err_dict["circuit_open"] = self._circuit_open
            return {
                "status": status,
                "execution_id": exec_id,
                "error": err_dict,
                "output": "",
                "output_truncated": False,
                "attempts": attempts,
                "failure_phase": phase,
                "retryable": retryable,
                "probe_result": probe_result,
            }

        while True:
            attempts += 1
            try:
                raw_res = self.client.execute_code(
                    code=code, session=session, execution_id=exec_id
                )
            except (
                RuntimeError,
                TimeoutError,
                urllib.error.URLError,
                http.client.IncompleteRead,
                http.client.RemoteDisconnected,
                ConnectionResetError,
                BrokenPipeError,
            ) as e:
                if is_account_restriction_error(e):
                    if not self._circuit_open:
                        self._trip_circuit_breaker(str(e))
                    return _error_result(
                        "ERROR",
                        e,
                        "server_error",
                        False,
                        account_restricted=True,
                    )
                phase, explicitly_unexecuted, http_status, is_transient = (
                    self._classify_execute_error(e)
                )
                if phase == "not_sent":
                    if http_status == 401 and not self.client._explicit_token:
                        self.client._resolve_token(force_refresh=True)
                    if retry_count < timeout_retries:
                        retry_count += 1
                        time.sleep(min(2 ** retry_count, 8))
                        continue
                    return _error_result("ERROR", e, "not_sent", True)

                if phase == "server_error" and not is_transient:
                    return _error_result("ERROR", e, "server_error", False)

                if idempotent:
                    if retry_count < timeout_retries:
                        retry_count += 1
                        time.sleep(min(2 ** retry_count, 8))
                        continue
                    final_status = "ERROR" if explicitly_unexecuted else "UNKNOWN"
                    return _error_result(final_status, e, phase, True)

                if probe is not None and not probe_used:
                    try:
                        verdict = self._invoke_probe(probe, exec_id)
                    except Exception:
                        probe_result = None
                        return _error_result("UNKNOWN", e, phase, False)
                    if verdict is False:
                        probe_result = False
                        probe_used = True
                        # 中断済み試行との衝突を避けるため新規 execution_id を発行して 1 回だけ再送する
                        exec_id = str(uuid.uuid4())
                        continue
                    probe_result = verdict if isinstance(verdict, bool) else None
                    return _error_result("UNKNOWN", e, phase, False)

                if phase == "server_error" and explicitly_unexecuted:
                    return _error_result("ERROR", e, "server_error", True)

                return _error_result("UNKNOWN", e, phase, False)

            try:
                formatted = ContextOptimizer.format_execution_result(raw_res)
            except AccountRestrictedError as e:
                if not self._circuit_open:
                    self._trip_circuit_breaker(str(e))
                return _error_result(
                    "ERROR",
                    e,
                    "server_error",
                    False,
                    account_restricted=True,
                )
            except RuntimeError as e:
                return _error_result("ERROR", e, "server_error", False)
            formatted["execution_id"] = formatted.get("execution_id") or exec_id
            formatted["attempts"] = attempts
            formatted["failure_phase"] = None
            formatted["retryable"] = False
            formatted["probe_result"] = probe_result
            return formatted

    def _transfer_with_token_retry(self, transfer_fn) -> Any:
        """プロキシトークンの期限切れ（HTTP 401/403）時に 1 回だけトークン更新して再試行する。

        ``response_partial`` やアカウント制限エラー時は再試行せず即時送出する。
        """
        for attempt in range(2):
            conn = self._get_connection_info(force_refresh=(attempt > 0))
            if not conn.get("url") or not conn.get("token"):
                raise RuntimeError("ファイル転送に必要なランタイム connectionInfo が取得できません。")
            try:
                return transfer_fn(conn["url"], conn["token"])
            except RuntimeError as e:
                if is_account_restriction_error(e):
                    raise
                if isinstance(e, TransportError) and e.phase == "response_partial":
                    raise
                msg = str(e)
                if attempt == 0 and ("HTTP 401" in msg or "HTTP 403" in msg):
                    continue
                raise

    @staticmethod
    def _to_vm_abs_path(remote_path: str) -> str:
        """Convert a Contents API relative path (e.g. ``content/a.bin``) to VM absolute path."""
        return "/" + remote_path.lstrip("/")

    @staticmethod
    def _parse_prefixed_json(output: str, prefix: str) -> Optional[Dict[str, Any]]:
        for line in reversed(output.splitlines()):
            if line.startswith(prefix):
                try:
                    data = json.loads(line[len(prefix) :])
                except ValueError:
                    return None
                if isinstance(data, dict):
                    return data
                return None
        return None

    def verify_remote_file(self, remote_path: str) -> Dict[str, Any]:
        """Measure remote file existence, byte size, and MD5 checksum on the Colab VM."""
        abs_path = self._to_vm_abs_path(remote_path)
        probe_code = (
            "def __colab_upload_verify():\n"
            "    import hashlib, json, os\n"
            f"    target = {abs_path!r}\n"
            "    if not os.path.isfile(target):\n"
            f"        print({self._UPLOAD_VERIFY_PREFIX!r} + json.dumps({{'exists': False, 'bytes': 0, 'md5': None}}))\n"
            "        return\n"
            "    hasher = hashlib.md5(usedforsecurity=False)\n"
            "    total = 0\n"
            "    with open(target, 'rb') as f:\n"
            "        while True:\n"
            "            buf = f.read(1024 * 1024)\n"
            "            if not buf:\n"
            "                break\n"
            "            hasher.update(buf)\n"
            "            total += len(buf)\n"
            f"    print({self._UPLOAD_VERIFY_PREFIX!r} + json.dumps({{'exists': True, 'bytes': total, 'md5': hasher.hexdigest()}}))\n"
            "__colab_upload_verify()\n"
            "del __colab_upload_verify\n"
        )
        res = self.execute(probe_code, idempotent=True)
        if res.get("status") != "SUCCESS":
            raise RuntimeError(
                f"Remote file verification probe failed for '{remote_path}': "
                f"{res.get('error') or res}"
            )
        stdout = res.get("stdout") or res.get("output") or ""
        payload = self._parse_prefixed_json(stdout, self._UPLOAD_VERIFY_PREFIX)
        if payload is None:
            raise RuntimeError(
                f"Remote file verification output could not be parsed for '{remote_path}': "
                f"{stdout[:200]}"
            )
        return {
            "exists": bool(payload.get("exists", False)),
            "bytes": int(payload.get("bytes", 0)),
            "md5": payload.get("md5"),
        }

    def upload_file_via_base64_chunks(
        self,
        local_path: str,
        remote_path: str,
        *,
        chunk_size: int = DEFAULT_BASE64_CHUNK_BYTES,
    ) -> TransferReceipt:
        """Upload a local file via staged base64 append chunks, verify MD5, and promote atomically."""
        if isinstance(chunk_size, bool) or int(chunk_size) <= 0:
            raise ValueError("chunk_size must be a positive integer")
        effective_chunk_size = int(chunk_size)
        validated_local = self._validate_local_path(local_path)
        total_len = os.path.getsize(validated_local)
        abs_remote = self._to_vm_abs_path(remote_path)
        staging_abs = f"{abs_remote}.colab_upload_{uuid.uuid4().hex[:8]}.tmp"

        hasher = hashlib.md5(usedforsecurity=False)
        offset = 0

        def _send_chunk(piece: bytes, expected_offset: int) -> None:
            b64 = base64.b64encode(piece).decode("ascii")
            chunk_code = (
                "def __colab_b64_append():\n"
                "    import base64, json, os\n"
                f"    staging = {staging_abs!r}\n"
                f"    expected_offset = {expected_offset!r}\n"
                "    parent = os.path.dirname(staging)\n"
                "    if parent:\n"
                "        os.makedirs(parent, exist_ok=True)\n"
                "    if expected_offset == 0:\n"
                "        mode = 'wb'\n"
                "    else:\n"
                "        cur_size = os.path.getsize(staging) if os.path.isfile(staging) else -1\n"
                "        if cur_size != expected_offset:\n"
                "            raise RuntimeError(f'Staging size mismatch: expected {expected_offset}, got {cur_size}')\n"
                "        mode = 'ab'\n"
                f"    data = base64.b64decode({b64!r})\n"
                "    with open(staging, mode) as f:\n"
                "        f.write(data)\n"
                "        f.flush()\n"
                "        os.fsync(f.fileno())\n"
                "    total_bytes = os.path.getsize(staging)\n"
                f"    print({self._B64_CHUNK_PREFIX!r} + json.dumps({{'total_bytes': total_bytes}}))\n"
                "__colab_b64_append()\n"
                "del __colab_b64_append\n"
            )
            exec_res = self.execute(chunk_code, idempotent=False)
            status = exec_res.get("status")
            err_info = exec_res.get("error") or {}
            if isinstance(err_info, dict) and err_info.get("account_restricted"):
                raise AccountRestrictedError(
                    str(err_info.get("value") or err_info),
                    circuit_open=bool(err_info.get("circuit_open", self._circuit_open)),
                    reason="account_restricted",
                )
            if status == "UNKNOWN" or exec_res.get("failure_phase") == "response_partial":
                raise TransportError(
                    f"Ambiguous chunk upload at offset {expected_offset} for '{remote_path}'; "
                    "aborting without retry or promotion.",
                    phase="response_partial",
                    received_bytes=expected_offset,
                    expected_bytes=total_len,
                )
            if status != "SUCCESS":
                raise TransportError(
                    f"Base64 chunk upload failed at offset {expected_offset} for '{remote_path}': "
                    f"{err_info or exec_res}",
                    phase=exec_res.get("failure_phase") or "server_error",
                    received_bytes=expected_offset,
                    expected_bytes=total_len,
                )
            stdout = exec_res.get("stdout") or exec_res.get("output") or ""
            payload = self._parse_prefixed_json(stdout, self._B64_CHUNK_PREFIX)
            if payload is None or int(payload.get("total_bytes", -1)) != expected_offset + len(piece):
                raise TransportError(
                    f"Base64 chunk verification failed at offset {expected_offset} for '{remote_path}'",
                    phase="response_partial",
                    received_bytes=expected_offset,
                    expected_bytes=total_len,
                )

        with open(validated_local, "rb") as f:
            if total_len == 0:
                _send_chunk(b"", 0)
            else:
                while True:
                    piece = f.read(effective_chunk_size)
                    if not piece:
                        break
                    hasher.update(piece)
                    _send_chunk(piece, offset)
                    offset += len(piece)

        local_md5 = hasher.hexdigest()
        stat = self.verify_remote_file(staging_abs)
        if not stat.get("exists"):
            raise TransportError(
                f"Staged upload file missing before promotion: '{staging_abs}'",
                phase="response_partial",
                received_bytes=0,
                expected_bytes=total_len,
            )
        remote_bytes = int(stat.get("bytes", 0))
        if remote_bytes != total_len:
            raise TransportError(
                f"Staged upload byte count mismatch for '{remote_path}': "
                f"remote has {remote_bytes} bytes, expected {total_len} bytes",
                phase="response_partial",
                partial_bytes=remote_bytes,
                received_bytes=remote_bytes,
                expected_bytes=total_len,
            )
        remote_md5 = str(stat.get("md5") or "").lower()
        if not remote_md5 or remote_md5 != local_md5:
            raise ChecksumMismatchError(
                f"Staged upload MD5 mismatch for '{remote_path}': "
                f"expected {local_md5}, got {remote_md5 or '<missing>'}",
                expected_md5=local_md5,
                actual_md5=remote_md5,
                bytes_received=remote_bytes,
            )

        promote_code = (
            "def __colab_b64_promote():\n"
            "    import json, os\n"
            f"    os.replace({staging_abs!r}, {abs_remote!r})\n"
            f"    print({self._B64_PROMOTE_PREFIX!r} + json.dumps({{'promoted': True}}))\n"
            "__colab_b64_promote()\n"
            "del __colab_b64_promote\n"
        )
        promote_res = self.execute(promote_code, idempotent=False)
        if promote_res.get("status") != "SUCCESS":
            raise TransportError(
                f"Failed to promote verified staging file '{staging_abs}' -> '{abs_remote}': "
                f"{promote_res.get('error') or promote_res}",
                phase="response_partial",
                received_bytes=total_len,
                expected_bytes=total_len,
            )

        return TransferReceipt(
            remote_path=remote_path,
            local_path=validated_local,
            bytes=total_len,
            md5=local_md5,
            expected_md5=local_md5,
            md5_verified=True,
            byte_range=None,
            content_length=total_len,
        )

    def upload_file(
        self,
        local_path: str,
        remote_path: str,
        *,
        verify_landing: bool = True,
        allow_base64_fallback: bool = False,
        chunk_size: int = JupyterProxy.DEFAULT_CHUNK_SIZE_BYTES,
        base64_chunk_size: int = DEFAULT_BASE64_CHUNK_BYTES,
    ) -> TransferReceipt:
        """Upload a file to the active runtime with optional landing verification and base64 fallback."""
        validated_local = self._validate_local_path(local_path)
        fallback_fn = (
            (
                lambda lp, rp: self.upload_file_via_base64_chunks(
                    lp, rp, chunk_size=base64_chunk_size
                )
            )
            if allow_base64_fallback
            else None
        )
        return self._transfer_with_token_retry(
            lambda url, tok: JupyterProxy.upload_file_path_verified(
                url,
                tok,
                validated_local,
                remote_path,
                chunk_size=chunk_size,
                timeout=self.timeout,
                verify_landing=verify_landing,
                remote_stat_fn=self.verify_remote_file if verify_landing else None,
                fallback_uploader=fallback_fn,
            )
        )

    def sync_and_run(
        self,
        code: str,
        upload_files: Optional[Dict[str, str]] = None,
        download_files: Optional[Dict[str, str]] = None,
        accelerator: Optional[str] = None,
        shape: Optional[str] = None,
        accelerators: Optional[Sequence[str]] = None,
        min_vram_gb: Optional[float] = None,
        verify_uploads: bool = False,
        allow_upload_fallback: bool = False,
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
            verify_uploads: When True, verify server-side existence/size/MD5 after upload
            allow_upload_fallback: When True, allow chunked base64 append fallback on eligible PUT failures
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
        upload_receipts: List[Dict[str, Any]] = []
        if validated_uploads:
            for local_p, remote_p in validated_uploads.items():
                receipt = self.upload_file(
                    local_p,
                    remote_p,
                    verify_landing=verify_uploads,
                    allow_base64_fallback=allow_upload_fallback,
                )
                upload_receipts.append(asdict(receipt))

        # 2. Execute code
        exec_result = self.execute(code)

        # 3. ストリーミング形式でリモートファイルをダウンロード
        download_receipts: List[Dict[str, Any]] = []
        if validated_downloads:
            for remote_p, local_p in validated_downloads.items():
                receipt = self._transfer_with_token_retry(
                    lambda url, tok, rp=remote_p, lp=local_p: JupyterProxy.download_file_to_path_detailed(
                        url, tok, rp, lp, timeout=self.timeout
                    )
                )
                download_receipts.append(asdict(receipt))

        if upload_receipts:
            exec_result["uploads"] = upload_receipts
        exec_result["downloads"] = download_receipts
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
                    if is_account_restriction_error(e):
                        break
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
                        if is_account_restriction_error(e):
                            break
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
