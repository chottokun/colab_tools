"""Shared zero-dependency HTTP helper with auth headers and 401 refresh retry."""

import errno
import http.client
import socket
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, Optional, Tuple

from .config import ColabConfig
from .errors import (
    AccountRestrictedError,
    FailurePhase,
    TransportError,
    is_account_restriction_text,
)


class HTTPStatusError(TransportError):
    """HTTP error preserving status code, raw body, and optional remediation hint."""

    def __init__(self, code: int, body: str, message: str):
        phase: FailurePhase = "not_sent" if code == 401 else "server_error"
        super().__init__(message, phase=phase, http_status=code)
        self.code = code
        self.body = body


def classify_url_error_phase(err: urllib.error.URLError) -> FailurePhase:
    """Classify a non-HTTPError URLError into an execution-safety failure phase."""
    reason = err.reason
    if isinstance(reason, (http.client.IncompleteRead, http.client.RemoteDisconnected)):
        return "response_partial"
    if isinstance(reason, (socket.gaierror, ConnectionRefusedError)):
        return "not_sent"
    if isinstance(reason, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)):
        return "maybe_sent"
    if isinstance(reason, TimeoutError):
        return "not_sent" if "connect" in str(reason).lower() else "maybe_sent"
    if isinstance(reason, OSError):
        if reason.errno in (errno.ECONNREFUSED, errno.EHOSTUNREACH, errno.ENETUNREACH):
            return "not_sent"
        if reason.errno in (errno.EPIPE, errno.ECONNRESET, errno.ETIMEDOUT):
            return "maybe_sent"

    text = str(reason).lower()
    if any(marker in text for marker in ("incomplete", "remote disconnected")):
        return "response_partial"
    if any(
        marker in text
        for marker in ("broken pipe", "connection reset", "read timed out", "read timeout")
    ):
        return "maybe_sent"
    return "maybe_sent"


def request_with_auth_retry(
    url: str,
    *,
    method: str = "POST",
    data: Optional[bytes] = None,
    headers: Optional[Dict[str, str]] = None,
    token: Optional[str] = None,
    token_resolver: Optional[Callable[..., Optional[str]]] = None,
    allow_401_retry: bool = False,
    quota_project: Optional[str] = None,
    timeout: int = ColabConfig.DEFAULT_HTTP_TIMEOUT,
    error_prefix: str = "Colab API request failed",
    include_hint: bool = True,
) -> Tuple[bytes, Any]:
    """Send an HTTP request with optional bearer auth, quota header, and 1x 401 retry.

    Calls `urllib.request.urlopen` through the module attribute so existing unit tests
    patching `urllib.request.urlopen` continue to work transparently.
    """
    ColabConfig.validate_url(url)
    auth_token = token
    base_headers = dict(headers) if headers else {}

    for attempt in range(2):
        req_headers = dict(base_headers)
        if auth_token:
            req_headers["Authorization"] = f"Bearer {auth_token}"
            if quota_project:
                req_headers["x-goog-user-project"] = quota_project

        req = urllib.request.Request(
            url, data=data, headers=req_headers, method=method
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:  # nosec B310
                return resp.read(), getattr(resp, "headers", None)
        except urllib.error.HTTPError as e:
            if (
                e.code == 401
                and attempt == 0
                and allow_401_retry
                and token_resolver is not None
            ):
                new_token = token_resolver(force_refresh=True)
                if new_token:
                    auth_token = new_token
                    continue
            body = e.read().decode("utf-8", errors="replace")
            hint = (
                ColabConfig.api_error_hint(body, quota_project, http_status=e.code)
                if include_hint
                else ""
            )
            message = f"{error_prefix} [HTTP {e.code}]: {body}" + (
                f"\n{hint}" if hint else ""
            )
            if is_account_restriction_text(body):
                raise AccountRestrictedError(
                    message,
                    http_status=e.code,
                    body=body,
                    reason="account_restricted",
                ) from e
            raise HTTPStatusError(e.code, body, message) from e
        except (
            http.client.IncompleteRead,
            http.client.RemoteDisconnected,
            ConnectionResetError,
        ) as e:
            partial = len(getattr(e, "partial", None) or b"")
            raise TransportError(
                f"{error_prefix}: incomplete response ({partial} partial bytes): {e}",
                phase="response_partial",
                partial_bytes=partial,
            ) from e
        except (TimeoutError, BrokenPipeError) as e:
            raise TransportError(
                f"{error_prefix}: {e}",
                phase="maybe_sent",
            ) from e
        except urllib.error.URLError as e:
            raise TransportError(
                f"{error_prefix}: {e}",
                phase=classify_url_error_phase(e),
            ) from e

    raise RuntimeError(f"{error_prefix} after token refresh retry.")
