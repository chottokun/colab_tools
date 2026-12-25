"""Shared zero-dependency HTTP helper with auth headers and 401 refresh retry."""

import urllib.error
import urllib.request
from typing import Any, Callable, Dict, Optional, Tuple

from .config import ColabConfig


class HTTPStatusError(RuntimeError):
    """HTTP error preserving status code, raw body, and optional remediation hint."""

    def __init__(self, code: int, body: str, message: str):
        super().__init__(message)
        self.code = code
        self.body = body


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
                ColabConfig.api_error_hint(body, quota_project)
                if include_hint
                else ""
            )
            message = f"{error_prefix} [HTTP {e.code}]: {body}" + (
                f"\n{hint}" if hint else ""
            )
            raise HTTPStatusError(e.code, body, message) from e

    raise RuntimeError(f"{error_prefix} after token refresh retry.")
