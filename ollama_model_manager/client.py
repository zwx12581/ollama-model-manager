"""Ollama 本地模型管理核心逻辑。

本模块只负责与 Ollama HTTP API 通信，不依赖任何界面库，
因此命令行界面（cli.py）和图形界面（gui.py）都可以复用它，
单元测试也可以通过 mock ``urllib.request.urlopen`` 来模拟 API。

使用的接口（默认地址 http://localhost:11434）：
    GET    /api/tags    列出本地已下载模型
    POST   /api/pull    下载（拉取）模型
    DELETE /api/delete  删除本地模型
    POST   /api/show    查看模型详情
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

DEFAULT_BASE_URL = "http://localhost:11434"

_USE_DEFAULT_TIMEOUT = object()  # 区分“用默认超时”与“不限时（None）”


class OllamaError(Exception):
    """所有 Ollama 相关错误的基类。"""


class OllamaConnectionError(OllamaError):
    """无法连接 Ollama 服务（服务未启动、地址错误等）。"""


class OllamaAPIError(OllamaError):
    """Ollama 服务返回了错误状态码。"""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(f"Ollama API 错误（HTTP {status}）：{message}")
        self.status = status
        self.message = message


def format_size(size_bytes: Optional[int]) -> str:
    """把字节数格式化为人类可读形式，如 ``4.7 GB``。"""
    if size_bytes is None:
        return "-"
    size = float(size_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(size) < 1024 or unit == "TB":
            if unit == "B":
                return f"{int(size)} B"
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"  # pragma: no cover - 上面循环已覆盖


@dataclass
class ModelInfo:
    """一个本地模型的基本信息（来自 /api/tags）。"""

    name: str
    size: Optional[int] = None
    digest: str = ""
    modified_at: str = ""
    details: Dict[str, Any] = field(default_factory=dict)

    @property
    def size_human(self) -> str:
        return format_size(self.size)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ModelInfo":
        return cls(
            name=data.get("name") or data.get("model") or "",
            size=data.get("size"),
            digest=data.get("digest", "") or "",
            modified_at=data.get("modified_at", "") or "",
            details=data.get("details") or {},
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "size": self.size,
            "size_human": self.size_human,
            "digest": self.digest,
            "modified_at": self.modified_at,
            "details": self.details,
        }


class OllamaClient:
    """Ollama HTTP API 客户端（仅使用标准库 urllib，无第三方依赖）。"""

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = 30.0,
    ) -> None:
        # 去掉末尾斜杠，避免拼出 //api/tags
        self.base_url = (base_url or DEFAULT_BASE_URL).rstrip("/")
        self.timeout = timeout

    # ------------------------------------------------------------------
    # 底层请求
    # ------------------------------------------------------------------
    def _request(
        self,
        method: str,
        path: str,
        payload: Optional[Dict[str, Any]] = None,
        timeout: Any = _USE_DEFAULT_TIMEOUT,
    ) -> Any:
        """发送请求并返回解析后的 JSON（无内容时返回 None）。"""
        url = f"{self.base_url}{path}"
        data = None
        headers = {"Accept": "application/json"}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(
            url, data=data, headers=headers, method=method
        )
        try:
            with urllib.request.urlopen(
                request,
                timeout=self.timeout if timeout is _USE_DEFAULT_TIMEOUT else timeout,
            ) as response:
                body = response.read()
        except urllib.error.HTTPError as exc:
            raise OllamaAPIError(exc.code, self._error_message(exc)) from exc
        except (urllib.error.URLError, OSError) as exc:
            raise OllamaConnectionError(
                f"无法连接 Ollama 服务（{self.base_url}）：{exc}。"
                "请确认 Ollama 已启动（ollama serve）且地址正确。"
            ) from exc
        if not body:
            return None
        try:
            return json.loads(body.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return body.decode("utf-8", errors="replace")

    @staticmethod
    def _error_message(exc: urllib.error.HTTPError) -> str:
        try:
            body = exc.read()
        except Exception:  # noqa: BLE001 - 读取错误体失败时退回状态描述
            body = b""
        if body:
            try:
                parsed = json.loads(body.decode("utf-8"))
                if isinstance(parsed, dict) and parsed.get("error"):
                    return str(parsed["error"])
            except (ValueError, UnicodeDecodeError):
                pass
            return body.decode("utf-8", errors="replace").strip()
        return exc.reason or "未知错误"

    # ------------------------------------------------------------------
    # 模型管理
    # ------------------------------------------------------------------
    def list_models(self) -> List[ModelInfo]:
        """列出本地已下载模型（GET /api/tags）。"""
        result = self._request("GET", "/api/tags")
        models = []
        if isinstance(result, dict):
            models = result.get("models") or []
        return [ModelInfo.from_dict(item) for item in models]

    def pull_model(
        self,
        name: str,
        on_progress: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        """下载模型（POST /api/pull）。

        传入 ``on_progress`` 时使用流式响应，每收到一行进度 JSON
        就回调一次；不传则等待下载完成一次性返回结果。
        下载可能耗时很久，因此这里不设短超时。
        """
        name = (name or "").strip()
        if not name:
            raise ValueError("模型名称不能为空")
        if on_progress is None:
            result = self._request(
                "POST",
                "/api/pull",
                {"name": name, "stream": False},
                timeout=None,
            )
            return result if isinstance(result, dict) else {"status": str(result)}

        url = f"{self.base_url}/api/pull"
        data = json.dumps({"name": name, "stream": True}).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=data,
            headers={
                "Accept": "application/json",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        last: Dict[str, Any] = {}
        try:
            with urllib.request.urlopen(request) as response:
                for raw_line in response:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    try:
                        event = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(event, dict):
                        if event.get("error"):
                            raise OllamaAPIError(500, str(event["error"]))
                        last = event
                        on_progress(event)
        except urllib.error.HTTPError as exc:
            raise OllamaAPIError(exc.code, self._error_message(exc)) from exc
        except (urllib.error.URLError, OSError) as exc:
            raise OllamaConnectionError(
                f"无法连接 Ollama 服务（{self.base_url}）：{exc}。"
                "请确认 Ollama 已启动（ollama serve）且地址正确。"
            ) from exc
        return last

    def delete_model(self, name: str) -> bool:
        """删除本地模型（DELETE /api/delete），成功返回 True。"""
        name = (name or "").strip()
        if not name:
            raise ValueError("模型名称不能为空")
        self._request("DELETE", "/api/delete", {"name": name})
        return True

    def show_model(self, name: str) -> Dict[str, Any]:
        """查看模型详情（POST /api/show），返回原始 JSON 字典。"""
        name = (name or "").strip()
        if not name:
            raise ValueError("模型名称不能为空")
        result = self._request("POST", "/api/show", {"name": name})
        return result if isinstance(result, dict) else {"result": result}
