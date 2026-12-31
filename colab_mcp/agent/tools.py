"""LLM Tool Calling schemas and adapters for AI Agents.

Provides schemas compatible with:
- OpenAI Function Calling
- Anthropic Claude Tool Use
- LangChain / LlamaIndex / CrewAI
"""

from typing import TYPE_CHECKING, Any, Dict, List, Optional

from ..config import ColabConfig
from ..mcp_client import extract_tool_payload

if TYPE_CHECKING:
    from .runner import ColabAgentHarness

SUPPORTED_ACCELERATORS = ["T4", "L4", "G4", "A100", "H100", "V5E1", "V6E1", "NONE"]


def get_agent_tool_definitions() -> List[Dict[str, Any]]:
    """Returns canonical definitions of Colab tools exposed to AI agents."""
    return [
        {
            "name": "colab_run_code",
            "description": (
                "Executes Python code on Google Colab (CPU/GPU/TPU) and returns stdout, "
                "stderr, expression result, or error. Kernel state is maintained across calls. "
                "If AccountRestrictedError, HTTP 503 with outcome: 5/DENYLISTED, or a circuit-breaker "
                "error occurs, stop immediately and do not retry or loop across accelerators."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "Python code to execute on Colab.",
                    },
                    "accelerator": {
                        "type": "string",
                        "enum": SUPPORTED_ACCELERATORS,
                        "default": "T4",
                        "description": (
                            "Hardware accelerator required (e.g. T4/L4/G4 for general ML, "
                            "A100/H100 for heavy LLM training, V5E1/V6E1 for TPU, NONE for CPU)."
                        ),
                    },
                    "shape": {
                        "type": "string",
                        "enum": ["SHAPE_STANDARD", "SHAPE_HIGHMEM"],
                        "default": "SHAPE_STANDARD",
                        "description": "System RAM shape.",
                    },
                    "fallback_accelerators": {
                        "type": "array",
                        "items": {"type": "string", "enum": SUPPORTED_ACCELERATORS},
                        "description": "Ordered fallback accelerators to try if the primary choice lacks capacity.",
                    },
                    "min_vram_gb": {
                        "type": "number",
                        "description": (
                            "Minimum required GPU VRAM verified via nvidia-smi in actual GiB "
                            "(e.g. ~15 for T4, ~22.5 for L4, ~39.6-40 for A100-40GB, ~79.4-80 for A100-80GB)."
                        ),
                    },
                },
                "required": ["code"],
            },
        },
        {
            "name": "colab_sync_and_run",
            "description": (
                "Uploads local files/datasets directly to Colab (bypassing LLM tokens), "
                "runs a Python script on GPU/TPU, and downloads output models/artifacts back to local disk. "
                "If AccountRestrictedError, HTTP 503 with outcome: 5/DENYLISTED, or a circuit-breaker "
                "error occurs, stop immediately and do not retry or loop across accelerators."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "Python code to execute.",
                    },
                    "upload_files": {
                        "type": "object",
                        "description": "Key-value mapping of {local_path: remote_path_in_colab (e.g. content/data.csv)}.",
                    },
                    "download_files": {
                        "type": "object",
                        "description": "Key-value mapping of {remote_path_in_colab: local_path}.",
                    },
                    "accelerator": {
                        "type": "string",
                        "enum": SUPPORTED_ACCELERATORS,
                        "default": "T4",
                        "description": "Hardware accelerator.",
                    },
                    "shape": {
                        "type": "string",
                        "enum": ["SHAPE_STANDARD", "SHAPE_HIGHMEM"],
                        "default": "SHAPE_STANDARD",
                        "description": "System RAM shape.",
                    },
                    "fallback_accelerators": {
                        "type": "array",
                        "items": {"type": "string", "enum": SUPPORTED_ACCELERATORS},
                        "description": "Ordered fallback accelerators to try if the primary choice lacks capacity.",
                    },
                    "min_vram_gb": {
                        "type": "number",
                        "description": (
                            "Minimum required GPU VRAM verified via nvidia-smi in actual GiB "
                            "(e.g. ~15 for T4, ~22.5 for L4, ~39.6-40 for A100-40GB, ~79.4-80 for A100-80GB)."
                        ),
                    },
                },
                "required": ["code"],
            },
        },
        {
            "name": "colab_list_hardware_specs",
            "description": "Lists available CPU/GPU/TPU machine types and eligibility for the current Colab subscription.",
            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
        {
            "name": "colab_list_runtimes",
            "description": "Lists currently active Colab runtimes so existing compute can be reused before allocating new ones.",
            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
        {
            "name": "colab_teardown",
            "description": "Terminates active Colab runtimes and sessions to stop cloud compute consumption.",
            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
    ]


def to_openai_tools() -> List[Dict[str, Any]]:
    """Exports tools formatted for OpenAI / ChatGPT Function Calling."""
    return [
        {
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool["description"],
                "parameters": tool["parameters"],
            },
        }
        for tool in get_agent_tool_definitions()
    ]


def to_anthropic_tools() -> List[Dict[str, Any]]:
    """Exports tools formatted for Anthropic Claude Tool Use."""
    return [
        {
            "name": tool["name"],
            "description": tool["description"],
            "input_schema": tool["parameters"],
        }
        for tool in get_agent_tool_definitions()
    ]


def execute_agent_tool(
    harness: "ColabAgentHarness",
    tool_name: str,
    arguments: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """LLM のツール呼び出し名と引数を ColabAgentHarness の実行にディスパッチする。"""
    args = arguments or {}

    if tool_name == "colab_run_code":
        code = args.get("code")
        if not isinstance(code, str):
            raise ValueError("colab_run_code には文字列の 'code' 引数が必要です。")
        ensure_kwargs: Dict[str, Any] = {
            "accelerator": args.get("accelerator"),
            "shape": args.get("shape", "SHAPE_STANDARD"),
        }
        if args.get("fallback_accelerators") is not None:
            ensure_kwargs["accelerators"] = args["fallback_accelerators"]
        if args.get("min_vram_gb") is not None:
            ensure_kwargs["min_vram_gb"] = args["min_vram_gb"]
        harness.ensure_runtime(**ensure_kwargs)
        return harness.execute(code)

    if tool_name == "colab_sync_and_run":
        code = args.get("code")
        if not isinstance(code, str):
            raise ValueError("colab_sync_and_run には文字列の 'code' 引数が必要です。")
        sync_kwargs: Dict[str, Any] = {
            "code": code,
            "upload_files": args.get("upload_files"),
            "download_files": args.get("download_files"),
            "accelerator": args.get("accelerator"),
            "shape": args.get("shape"),
        }
        if args.get("fallback_accelerators") is not None:
            sync_kwargs["accelerators"] = args["fallback_accelerators"]
        if args.get("min_vram_gb") is not None:
            sync_kwargs["min_vram_gb"] = args["min_vram_gb"]
        return harness.sync_and_run(**sync_kwargs)

    if tool_name == "colab_list_hardware_specs":
        return extract_tool_payload(harness.client.list_runtime_specs())

    if tool_name == "colab_list_runtimes":
        payload = extract_tool_payload(harness.client.list_runtimes())
        return ColabConfig.redact_secrets(payload)

    if tool_name == "colab_teardown":
        return harness.teardown(force=True)

    raise ValueError(f"未知のツール名です: {tool_name}")
