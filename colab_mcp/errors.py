"""Typed transport and transfer integrity exceptions for colab_tools."""

from typing import Literal, Optional

FailurePhase = Literal["not_sent", "maybe_sent", "response_partial", "server_error"]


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
