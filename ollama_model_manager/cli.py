"""命令行界面：list / pull / delete / show / gui 子命令。

核心逻辑在 client.py，本模块只负责参数解析与终端输出。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import List, Optional

from .client import DEFAULT_BASE_URL, OllamaClient, OllamaError, format_size


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ollama-model-manager",
        description="管理 Ollama 本地模型：列表 / 下载 / 删除 / 查看详情。",
    )
    parser.add_argument(
        "--host",
        default=os.environ.get("OLLAMA_HOST", DEFAULT_BASE_URL),
        help="Ollama 服务地址（默认 http://localhost:11434，"
        "也可通过环境变量 OLLAMA_HOST 设置）",
    )
    sub = parser.add_subparsers(dest="command")

    p_list = sub.add_parser("list", help="列出本地已下载模型")
    p_list.add_argument("--json", action="store_true", help="以 JSON 形式输出")

    p_pull = sub.add_parser("pull", help="下载（拉取）模型")
    p_pull.add_argument("name", help="模型名称，如 llama3.2 或 qwen2.5:7b")

    p_delete = sub.add_parser("delete", help="删除本地模型")
    p_delete.add_argument("name", help="要删除的模型名称")
    p_delete.add_argument(
        "-y", "--yes", action="store_true", help="跳过删除前的确认询问"
    )

    p_show = sub.add_parser("show", help="查看模型详情")
    p_show.add_argument("name", help="模型名称")
    p_show.add_argument("--json", action="store_true", help="输出原始 JSON")

    sub.add_parser("gui", help="启动 tkinter 图形界面")
    return parser


def _print_progress(event: dict) -> None:
    status = event.get("status", "")
    total = event.get("total")
    completed = event.get("completed")
    if total and completed is not None:
        percent = completed * 100 // total if total else 0
        print(
            f"\r{status} {format_size(completed)} / {format_size(total)} "
            f"({percent}%)",
            end="",
            flush=True,
        )
    elif status:
        print(f"\r{status}", end="", flush=True)


def cmd_list(client: OllamaClient, args: argparse.Namespace) -> int:
    models = client.list_models()
    if args.json:
        print(json.dumps([m.to_dict() for m in models], ensure_ascii=False, indent=2))
        return 0
    if not models:
        print("本地暂无模型，可用 pull 命令下载，例如：pull llama3.2")
        return 0
    print(f"{'模型名称':<32} {'大小':>10}  修改时间")
    print("-" * 72)
    for model in models:
        print(f"{model.name:<32} {model.size_human:>10}  {model.modified_at}")
    print(f"\n共 {len(models)} 个模型")
    return 0


def cmd_pull(client: OllamaClient, args: argparse.Namespace) -> int:
    print(f"开始下载模型 {args.name} ...")
    result = client.pull_model(args.name, on_progress=_print_progress)
    print()  # 进度行后换行
    status = result.get("status", "") if isinstance(result, dict) else ""
    if status and status != "success":
        print(f"下载结束，状态：{status}")
    else:
        print(f"模型 {args.name} 下载完成。")
    return 0


def cmd_delete(client: OllamaClient, args: argparse.Namespace) -> int:
    if not args.yes:
        answer = input(f"确认删除本地模型 {args.name}？[y/N] ").strip().lower()
        if answer not in ("y", "yes"):
            print("已取消删除。")
            return 0
    client.delete_model(args.name)
    print(f"模型 {args.name} 已删除。")
    return 0


def cmd_show(client: OllamaClient, args: argparse.Namespace) -> int:
    info = client.show_model(args.name)
    if args.json:
        print(json.dumps(info, ensure_ascii=False, indent=2))
        return 0
    details = info.get("details") or {}
    print(f"模型名称：{args.name}")
    for label, key in (
        ("模型家族", "family"),
        ("参数规模", "parameter_size"),
        ("量化等级", "quantization_level"),
        ("格式", "format"),
    ):
        if details.get(key):
            print(f"{label}：{details[key]}")
    for label, key in (
        ("许可证", "license"),
        ("模型文件（Modelfile）", "modelfile"),
        ("系统提示词", "system"),
        ("参数", "parameters"),
        ("模板", "template"),
    ):
        if info.get(key):
            print(f"\n[{label}]\n{info[key]}")
    if not details and not any(info.get(k) for k in ("license", "modelfile")):
        print(json.dumps(info, ensure_ascii=False, indent=2))
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return 0
    if args.command == "gui":
        from .gui import run_gui

        return run_gui(base_url=args.host)
    client = OllamaClient(base_url=args.host)
    handlers = {
        "list": cmd_list,
        "pull": cmd_pull,
        "delete": cmd_delete,
        "show": cmd_show,
    }
    try:
        return handlers[args.command](client, args)
    except OllamaError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
