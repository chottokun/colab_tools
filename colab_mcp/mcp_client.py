"""Client for interacting with the Google Colab hosted MCP Endpoint.

Protocol: Model Context Protocol (JSON-RPC 2.0 over Streamable HTTP / JSON)
Endpoint: https://colaboratory.googleapis.com/mcp
"""

import json
import uuid
from typing import Any, Dict, List, Optional

from ._http import request_with_auth_retry
from .config import ColabConfig
from .errors import AccountRestrictedError, is_account_restriction_text


def parse_mcp_http_response(raw_body: str, content_type: str = "") -> Dict[str, Any]:
    """Parses a JSON or Server-Sent Events (SSE) MCP HTTP response.

    Streamable HTTP MCP servers may return either application/json or
    text/event-stream containing one or more `data: {...}` events.
    When SSE is returned, the terminal JSON-RPC object is extracted.
    """
    text = raw_body.strip()
    if not text:
        return {}

    is_sse = "text/event-stream" in content_type.lower() or text.startswith("data:") or "\ndata:" in text
    if not is_sse:
        return json.loads(text)

    last_json: Optional[Dict[str, Any]] = None
    data_lines: List[str] = []

    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("data:"):
            data_lines.append(stripped[5:].strip())
        elif stripped == "" and data_lines:
            chunk = "\n".join(data_lines)
            data_lines = []
            if chunk and chunk != "[DONE]":
                try:
                    parsed = json.loads(chunk)
                    if isinstance(parsed, dict):
                        last_json = parsed
                except json.JSONDecodeError:
                    continue

    if data_lines:
        chunk = "\n".join(data_lines)
        if chunk and chunk != "[DONE]":
            try:
                parsed = json.loads(chunk)
                if isinstance(parsed, dict):
                    last_json = parsed
            except json.JSONDecodeError:
                pass

    if last_json is not None:
        return last_json

    raise ValueError(f"Unable to parse MCP SSE response: {text[:200]}")


def extract_tool_payload(
    raw_response: Dict[str, Any],
    *,
    check_is_error_restriction: bool = True,
) -> Dict[str, Any]:
    """Extracts structured payload from a JSON-RPC MCP tools/call response.

    Handles:
      1. JSON-RPC top-level `error` (always checked for account restriction signals)
      2. MCP `result.isError == True` (restriction check opt-out via
         `check_is_error_restriction=False` for `execute_code` user-code output)
      3. MCP `result.structuredContent` (official Colab MCP format)
      4. MCP `result.content[0].text` (JSON-encoded text block)
      5. Direct `result` dict (legacy/mock fallback)
    """
    if not isinstance(raw_response, dict):
        return {}

    if "error" in raw_response and raw_response["error"]:
        err = raw_response["error"]
        msg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
        code = err.get("code", "UNKNOWN") if isinstance(err, dict) else "UNKNOWN"
        error_text = f"MCP JSON-RPC error [{code}]: {msg}"
        if is_account_restriction_text(msg):
            raise AccountRestrictedError(
                error_text,
                body=msg,
                reason="account_restricted",
            )
        raise RuntimeError(error_text)

    result = raw_response.get("result")
    if not isinstance(result, dict):
        return raw_response

    if result.get("isError"):
        content = result.get("content", [])
        err_text = ""
        if isinstance(content, list) and content:
            first = content[0]
            if isinstance(first, dict):
                err_text = first.get("text", str(first))
        detail = err_text or str(result)
        error_text = f"MCP tool execution error: {err_text or result}"
        if check_is_error_restriction and is_account_restriction_text(detail):
            raise AccountRestrictedError(
                error_text,
                body=detail,
                reason="account_restricted",
            )
        raise RuntimeError(error_text)

    structured = result.get("structuredContent")
    if isinstance(structured, dict):
        return structured

    content = result.get("content")
    if isinstance(content, list) and content:
        first = content[0]
        if isinstance(first, dict) and isinstance(first.get("text"), str):
            try:
                parsed = json.loads(first["text"])
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                return {"text": first["text"]}

    return result


class ColabMCPClient:
    """Client for Google Colab hosted MCP tools (schema-aligned)."""

    def __init__(
        self,
        access_token: Optional[str] = None,
        endpoint: Optional[str] = None,
        timeout: int = ColabConfig.DEFAULT_HTTP_TIMEOUT,
        quota_project: Optional[str] = None,
    ):
        self._explicit_token: bool = access_token is not None
        self.access_token = (
            access_token if self._explicit_token else ColabConfig.get_token()
        )
        self.endpoint = endpoint or ColabConfig.get_mcp_endpoint()
        self.timeout = timeout
        # Google Cloud クオータプロジェクト（x-goog-user-project ヘッダ用）を解決
        self.quota_project = (
            quota_project if quota_project is not None else ColabConfig.get_quota_project()
        )

    def _resolve_token(self, force_refresh: bool = False) -> Optional[str]:
        """認証トークンを解決する。明示指定がなければ Config から取得・更新する。"""
        if self._explicit_token:
            return self.access_token
        self.access_token = ColabConfig.get_token(force_refresh=force_refresh)
        return self.access_token

    def _validate_endpoint(self) -> None:
        ColabConfig.validate_url(self.endpoint)

    def call_tool(
        self, tool_name: str, arguments: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """MCP ツールを指定引数で呼び出す（ADC 使用時は 401 で 1 回だけ自動更新リトライ）。"""
        self._validate_endpoint()
        token = self._resolve_token()
        if not token:
            raise ValueError(
                "Access token is required. Set COLAB_API_TOKEN environment variable "
                "or pass access_token to ColabMCPClient."
            )

        payload = {
            "jsonrpc": "2.0",
            "id": str(uuid.uuid4()),
            "method": "tools/call",
            "params": {
                "name": tool_name,
                "arguments": arguments or {},
            },
        }
        raw_bytes, resp_headers = request_with_auth_retry(
            self.endpoint,
            method="POST",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json, text/event-stream",
            },
            token=token,
            token_resolver=self._resolve_token,
            allow_401_retry=not self._explicit_token,
            quota_project=self.quota_project,
            timeout=self.timeout,
            error_prefix="Colab MCP call failed",
        )
        raw_body = raw_bytes.decode("utf-8")
        ctype = resp_headers.get("Content-Type", "") if resp_headers else ""
        return parse_mcp_http_response(raw_body, ctype)

    def list_tools(self) -> List[Dict[str, Any]]:
        """Lists available MCP tools and their schemas from the server."""
        self._validate_endpoint()
        payload = {
            "jsonrpc": "2.0",
            "id": str(uuid.uuid4()),
            "method": "tools/list",
        }
        # tools/list は認証不要のため、明示的にトークン指定がある場合のみ付与する
        auth_token = self.access_token if (self._explicit_token and self.access_token) else None
        raw_bytes, resp_headers = request_with_auth_retry(
            self.endpoint,
            method="POST",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json, text/event-stream",
            },
            token=auth_token,
            quota_project=self.quota_project,
            timeout=self.timeout,
            error_prefix="Colab MCP tools/list failed",
        )
        raw_body = raw_bytes.decode("utf-8")
        ctype = resp_headers.get("Content-Type", "") if resp_headers else ""
        data = parse_mcp_http_response(raw_body, ctype)
        return data.get("result", {}).get("tools", [])

    # High-level tool methods aligned with official colaboratory.googleapis.com/mcp schemas

    def get_subscription(self) -> Dict[str, Any]:
        """Gets user's Colab subscription tier (free, Pro, Pro+)."""
        return self.call_tool("get_subscription")

    def list_runtime_specs(self) -> Dict[str, Any]:
        """Lists CPU, GPU, TPU hardware specs and eligibility."""
        return self.call_tool("list_runtime_specs")

    def list_runtimes(self) -> Dict[str, Any]:
        """Lists all active runtimes assigned to the user."""
        return self.call_tool("list_runtimes")

    def get_runtime(self, runtime_name: str) -> Dict[str, Any]:
        """Gets runtime details, including connectionInfo and proxy token."""
        return self.call_tool("get_runtime", {"name": runtime_name})

    def create_runtime(
        self,
        spec: Dict[str, Any],
        runtime_id: Optional[str] = None,
        request_id: Optional[str] = None,
        version: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Provisions a new runtime assignment.

        Uses AIP-155 idempotent `requestId` by default to prevent duplicate allocations on retries.
        """
        runtime_obj: Dict[str, Any] = {"runtimeSpec": spec}
        if version:
            runtime_obj["version"] = version

        args: Dict[str, Any] = {
            "runtime": runtime_obj,
            "requestId": request_id or str(uuid.uuid4()),
        }
        if runtime_id:
            args["runtimeId"] = runtime_id
        return self.call_tool("create_runtime", args)

    def delete_runtime(
        self, runtime_name: str, allow_missing: bool = False
    ) -> Dict[str, Any]:
        """Terminates and deletes a Colab runtime."""
        args: Dict[str, Any] = {"name": runtime_name}
        if allow_missing:
            args["allowMissing"] = True
        return self.call_tool("delete_runtime", args)

    def create_session(
        self, runtime_name: str, session_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """Opens a new Jupyter kernel session on an existing runtime."""
        args: Dict[str, Any] = {"parent": runtime_name}
        if session_id:
            args["sessionId"] = session_id
        return self.call_tool("create_session", args)

    def list_sessions(self, runtime_name: str) -> Dict[str, Any]:
        """Lists all active sessions on a runtime."""
        return self.call_tool("list_sessions", {"parent": runtime_name})

    def execute_code(
        self,
        code: str,
        session: Optional[str] = None,
        runtime: Optional[str] = None,
        execution_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Executes Python code on the Colab runtime or session."""
        if session and runtime:
            raise ValueError("Specify only one of `session` or `runtime`, not both.")
        if not session and not runtime:
            raise ValueError("Either `session` or `runtime` must be specified.")

        args: Dict[str, Any] = {
            "code": code,
            "executionId": execution_id or str(uuid.uuid4()),
        }
        if session:
            args["session"] = session
        else:
            args["runtime"] = runtime

        return self.call_tool("execute_code", args)

    def delete_session(self, session_name: str) -> Dict[str, Any]:
        """Terminates a Jupyter kernel session."""
        return self.call_tool("delete_session", {"name": session_name})
