"""cli.py 单元测试：mock 掉 OllamaClient，不依赖真实 Ollama 服务。"""

import contextlib
import io
import unittest
from unittest import mock

from ollama_model_manager import cli
from ollama_model_manager.client import ModelInfo, OllamaConnectionError


def run_cli(argv, client_mock):
    """以 mock 客户端运行 CLI，返回 (退出码, 标准输出)。"""
    stdout = io.StringIO()
    with mock.patch.object(cli, "OllamaClient", return_value=client_mock):
        with contextlib.redirect_stdout(stdout):
            code = cli.main(argv)
    return code, stdout.getvalue()


class TestCliList(unittest.TestCase):
    def test_list(self):
        client = mock.Mock()
        client.list_models.return_value = [
            ModelInfo(name="llama3.2:latest", size=2 * 1024**3,
                      modified_at="2026-12-01T10:00:00+08:00")
        ]
        code, out = run_cli(["list"], client)
        self.assertEqual(code, 0)
        self.assertIn("llama3.2:latest", out)
        self.assertIn("共 1 个模型", out)

    def test_list_json(self):
        client = mock.Mock()
        client.list_models.return_value = [ModelInfo(name="qwen2.5:7b")]
        code, out = run_cli(["list", "--json"], client)
        self.assertEqual(code, 0)
        self.assertIn('"qwen2.5:7b"', out)

    def test_list_empty(self):
        client = mock.Mock()
        client.list_models.return_value = []
        code, out = run_cli(["list"], client)
        self.assertEqual(code, 0)
        self.assertIn("暂无模型", out)


class TestCliPullDeleteShow(unittest.TestCase):
    def test_pull(self):
        client = mock.Mock()
        client.pull_model.return_value = {"status": "success"}
        code, out = run_cli(["pull", "llama3.2"], client)
        self.assertEqual(code, 0)
        client.pull_model.assert_called_once()
        self.assertEqual(client.pull_model.call_args[0][0], "llama3.2")
        self.assertIn("下载完成", out)

    def test_delete_with_yes(self):
        client = mock.Mock()
        code, out = run_cli(["delete", "llama3.2", "--yes"], client)
        self.assertEqual(code, 0)
        client.delete_model.assert_called_once_with("llama3.2")
        self.assertIn("已删除", out)

    def test_delete_cancelled(self):
        client = mock.Mock()
        with mock.patch("builtins.input", return_value="n"):
            code, out = run_cli(["delete", "llama3.2"], client)
        self.assertEqual(code, 0)
        client.delete_model.assert_not_called()
        self.assertIn("已取消", out)

    def test_show(self):
        client = mock.Mock()
        client.show_model.return_value = {
            "details": {"family": "llama", "parameter_size": "3.2B"},
            "license": "MIT",
        }
        code, out = run_cli(["show", "llama3.2"], client)
        self.assertEqual(code, 0)
        self.assertIn("llama", out)
        self.assertIn("3.2B", out)


class TestCliErrors(unittest.TestCase):
    def test_connection_error_returns_1(self):
        client = mock.Mock()
        client.list_models.side_effect = OllamaConnectionError("连不上")
        stderr = io.StringIO()
        with mock.patch.object(cli, "OllamaClient", return_value=client):
            with contextlib.redirect_stderr(stderr):
                code = cli.main(["list"])
        self.assertEqual(code, 1)
        self.assertIn("连不上", stderr.getvalue())

    def test_no_command_shows_help(self):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            code = cli.main([])
        self.assertEqual(code, 0)
        self.assertIn("list", stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
