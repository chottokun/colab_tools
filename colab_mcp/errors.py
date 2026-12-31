"""Typed transport and transfer integrity exceptions for colab_tools."""

import re
from typing import Literal, Optional

FailurePhase = Literal["not_sent", "maybe_sent", "response_partial", "server_error"]

_OUTCOME_DENYLISTED_RE = re.compile(r'"?outcome"?\s*[:=]\s*5\b', re.IGNORECASE)
ACCOUNT_RESTRICTION_MARKERS = (
    "denylisted",
    "deny_listed",
    "deny-listed",
    "suspicious activity",
    "account restricted",
    "account has been restricted",
    "account suspended",
    "access blocked",
    "blocked due to",
    "policy violation",
    "terms of service violation",
)


class TransportError(RuntimeError):
    """Transport-layer failure annotated with execution-safety phase metadata.

    Subclasses ``RuntimeError`` to keep existing ``except RuntimeError`` callers
    compatible while allowing callers to branch on ``phase`` without matching
    error message strings.
    """

    def __init__(
        self,
        message: str,
        *,
        phase: FailurePhase,
        partial_bytes: int = 0,
        received_bytes: Optional[int] = None,
        expected_bytes: Optional[int] = None,
        http_status: Optional[int] = None,
    ) -> None:
        super().__init__(message)
        self.phase: FailurePhase = phase
        self.partial_bytes: int = partial_bytes
        self.received_bytes: Optional[int] = received_bytes
        self.expected_bytes: Optional[int] = expected_bytes
        self.http_status: Optional[int] = http_status


class AccountRestrictedError(TransportError):
    """Raised when Colab indicates an account restriction (e.g. outcome: 5 / DENYLISTED) or circuit breaker trip."""

    def __init__(
        self,
        message: str,
        *,
        http_status: Optional[int] = None,
        body: str = "",
        reason: str = "",
        circuit_open: bool = False,
    ) -> None:
        super().__init__(message, phase="server_error", http_status=http_status)
        self.code: Optional[int] = http_status
        self.body: str = body
        self.reason: str = reason
        self.circuit_open: bool = circuit_open


class ChecksumMismatchError(TransportError):
    """Raised when a downloaded payload's MD5 digest does not match expectation."""

    def __init__(
        self,
        message: str,
        *,
        expected_md5: str,
        actual_md5: str,
        bytes_received: int,
    ) -> None:
        super().__init__(
            message,
            phase="response_partial",
            received_bytes=bytes_received,
        )
        self.expected_md5: str = expected_md5
        self.actual_md5: str = actual_md5
        self.bytes_received: int = bytes_received


def is_account_restriction_text(text: str) -> bool:
    """Return True if text contains Colab account-restriction or DENYLISTED indicators."""
    if not text:
        return False
    if _OUTCOME_DENYLISTED_RE.search(text):
        return True
    lower = text.lower()
    return any(marker in lower for marker in ACCOUNT_RESTRICTION_MARKERS)


def is_account_restriction_error(err: BaseException) -> bool:
    """Return True if an exception represents an account restriction or DENYLISTED error."""
    if isinstance(err, AccountRestrictedError):
        return True
    if is_account_restriction_text(str(err)):
        return True
    body = getattr(err, "body", None)
    if isinstance(body, str) and is_account_restriction_text(body):
        return True
    return False
