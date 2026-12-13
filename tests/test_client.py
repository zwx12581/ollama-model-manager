"""client.py 单元测试：用 unittest.mock 模拟 Ollama API，不依赖真实服务。"""

import io
import json
import unittest
import urllib.error
from unittest import mock

from ollama_model_manager.client import (
    ModelInfo,
    OllamaAPIError,
    OllamaClient,
    OllamaConnectionError,
    format_size,
)


class FakeResponse:
    """模拟 urllib 响应：支持上下文管理器、read() 与逐行迭代。"""

    def __init__(self, body=b"", status=200):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode("utf-8")
        elif isinstance(body, str):
            body = body.encode("utf-8")
        self._body = body
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self):
        return self._body

    def __iter__(self):
        return iter(io.BytesIO(self._body).readlines())


def request_info(mock_urlopen):
    """从 mock 调用中取出 (method, url, payload)。"""
    request = mock_urlopen.call_args[0][0]
    payload = None
    if request.data:
        payload = json.loads(request.data.decode("utf-8"))
    return request.get_method(), request.full_url, payload


class TestFormatSize(unittest.TestCase):
    def test_units(self):
        self.assertEqual(format_size(None), "-")
        self.assertEqual(format_size(512), "512 B")
        self.assertEqual(format_size(2048), "2.0 KB")
        self.assertEqual(format_size(5 * 1024**3), "5.0 GB")


class TestListModels(unittest.TestCase):
    def test_list_models(self):
        body = {
            "models": [
                {
                    "name": "llama3.2:latest",
                    "size": 2019393189,
                    "digest": "abc123",
                    "modified_at": "2026-12-01T10:00:00+08:00",
                    "details": {"family": "llama", "parameter_size": "3.2B"},
                },
                {"name": "qwen2.5:7b", "size": 4683075271},
            ]
        }
        client = OllamaClient()
        with mock.patch(
            "urllib.request.urlopen", return_value=FakeResponse(body)
        ) as mock_urlopen:
            models = client.list_models()
        method, url, payload = request_info(mock_urlopen)
        self.assertEqual(method, "GET")
        self.assertEqual(url, "http://localhost:11434/api/tags")
        self.assertIsNone(payload)
        self.assertEqual([m.name for m in models], ["llama3.2:latest", "qwen2.5:7b"])
        self.assertEqual(models[0].details["family"], "llama")
        self.assertTrue(models[0].size_human.endswith("GB"))

    def test_list_models_empty(self):
        client = OllamaClient(base_url="http://localhost:11434/")
        with mock.patch(
            "urllib.request.urlopen", return_value=FakeResponse({"models": []})
        ) as mock_urlopen:
            self.assertEqual(client.list_models(), [])
        # 末尾斜杠应被去掉，不出现 //api
        self.assertEqual(
            request_info(mock_urlopen)[1], "http://localhost:11434/api/tags"
        )

    def test_custom_base_url(self):
        client = OllamaClient(base_url="http://192.168.1.10:11434")
        with mock.patch(
            "urllib.request.urlopen", return_value=FakeResponse({"models": []})
        ) as mock_urlopen:
            client.list_models()
        self.assertEqual(
            request_info(mock_urlopen)[1], "http://192.168.1.10:11434/api/tags"
        )


class TestPullModel(unittest.TestCase):
    def test_pull_without_progress(self):
        client = OllamaClient()
        with mock.patch(
            "urllib.request.urlopen",
            return_value=FakeResponse({"status": "success"}),
        ) as mock_urlopen:
            result = client.pull_model("llama3.2")
        method, url, payload = request_info(mock_urlopen)
        self.assertEqual((method, url), ("POST", "http://localhost:11434/api/pull"))
        self.assertEqual(payload, {"name": "llama3.2", "stream": False})
        self.assertEqual(result["status"], "success")

    def test_pull_with_progress_stream(self):
        lines = "\n".join(
            json.dumps(event)
            for event in [
                {"status": "pulling manifest"},
                {"status": "downloading", "total": 100, "completed": 50},
                {"status": "success"},
            ]
        )
        events = []
        client = OllamaClient()
        with mock.patch(
            "urllib.request.urlopen", return_value=FakeResponse(lines)
        ) as mock_urlopen:
            result = client.pull_model("llama3.2", on_progress=events.append)
        self.assertEqual(request_info(mock_urlopen)[2]["stream"], True)
        self.assertEqual(len(events), 3)
        self.assertEqual(result["status"], "success")

    def test_pull_empty_name(self):
        with self.assertRaises(ValueError):
            OllamaClient().pull_model("  ")


class TestDeleteAndShow(unittest.TestCase):
    def test_delete_model(self):
        client = OllamaClient()
        with mock.patch(
            "urllib.request.urlopen", return_value=FakeResponse(b"")
        ) as mock_urlopen:
            self.assertTrue(client.delete_model("llama3.2"))
        method, url, payload = request_info(mock_urlopen)
        self.assertEqual((method, url), ("DELETE", "http://localhost:11434/api/delete"))
        self.assertEqual(payload, {"name": "llama3.2"})

    def test_show_model(self):
        body = {
            "license": "MIT",
            "details": {"family": "llama", "parameter_size": "3.2B"},
        }
        client = OllamaClient()
        with mock.patch(
            "urllib.request.urlopen", return_value=FakeResponse(body)
        ) as mock_urlopen:
            info = client.show_model("llama3.2")
        method, url, payload = request_info(mock_urlopen)
        self.assertEqual((method, url), ("POST", "http://localhost:11434/api/show"))
        self.assertEqual(payload, {"name": "llama3.2"})
        self.assertEqual(info["details"]["parameter_size"], "3.2B")

    def test_empty_name_rejected(self):
        client = OllamaClient()
        with self.assertRaises(ValueError):
            client.delete_model("")
        with self.assertRaises(ValueError):
            client.show_model("")


class TestErrors(unittest.TestCase):
    def test_connection_error(self):
        client = OllamaClient()
        with mock.patch(
            "urllib.request.urlopen",
            side_effect=urllib.error.URLError("Connection refused"),
        ):
            with self.assertRaises(OllamaConnectionError):
                client.list_models()

    def test_api_error_with_message(self):
        error = urllib.error.HTTPError(
            url="http://localhost:11434/api/show",
            code=404,
            msg="Not Found",
            hdrs=None,
            fp=io.BytesIO(json.dumps({"error": "model not found"}).encode()),
        )
        client = OllamaClient()
        with mock.patch("urllib.request.urlopen", side_effect=error):
            with self.assertRaises(OllamaAPIError) as ctx:
                client.show_model("不存在的模型")
        self.assertEqual(ctx.exception.status, 404)
        self.assertIn("model not found", str(ctx.exception))


class TestModelInfo(unittest.TestCase):
    def test_from_dict_defaults(self):
        model = ModelInfo.from_dict({"model": "qwen2.5:7b"})
        self.assertEqual(model.name, "qwen2.5:7b")
        self.assertEqual(model.size_human, "-")
        self.assertEqual(model.to_dict()["name"], "qwen2.5:7b")


if __name__ == "__main__":
    unittest.main()
