"""ollama-model-manager：管理 Ollama 本地模型的命令行 / 图形工具。"""

from .client import (
    DEFAULT_BASE_URL,
    ModelInfo,
    OllamaAPIError,
    OllamaClient,
    OllamaConnectionError,
    OllamaError,
    format_size,
)

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_BASE_URL",
    "ModelInfo",
    "OllamaAPIError",
    "OllamaClient",
    "OllamaConnectionError",
    "OllamaError",
    "format_size",
    "__version__",
]
