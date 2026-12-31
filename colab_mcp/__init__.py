"""Google Colab with MCP & CLI suite.

Provides:
- ColabMCPClient: Official MCP JSON-RPC client
- ColabRESTClient: REST API client
- JupyterProxy: Direct file transfer via X-Colab-Runtime-Proxy-Token
- ColabConfig: Configuration loader
"""

from .agent.runner import ColabAgentHarness
from .api import ColabRESTClient
from .config import ColabConfig
from .errors import AccountRestrictedError, ChecksumMismatchError, TransportError
from .jupyter_proxy import JupyterProxy, TransferReceipt
from .mcp_client import ColabMCPClient
from .state import CircuitBreakerState, CircuitBreakerStore

__version__ = "0.1.0"
__all__ = [
    "ColabConfig",
    "ColabMCPClient",
    "ColabRESTClient",
    "JupyterProxy",
    "TransferReceipt",
    "TransportError",
    "AccountRestrictedError",
    "ChecksumMismatchError",
    "CircuitBreakerState",
    "CircuitBreakerStore",
    "ColabAgentHarness",
]
