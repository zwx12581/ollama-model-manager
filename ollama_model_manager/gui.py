"""tkinter 图形界面入口。

核心逻辑在 client.py，本模块只负责窗口与交互；
tkinter 在函数内延迟导入，因此无图形环境时命令行功能不受影响。
耗时操作（下载等）放在后台线程执行，避免界面卡死。
"""

from __future__ import annotations

import json
import threading
from typing import List, Optional

from .client import DEFAULT_BASE_URL, ModelInfo, OllamaClient, OllamaError


def run_gui(base_url: str = DEFAULT_BASE_URL) -> int:
    """启动图形界面，返回进程退出码。"""
    try:
        import tkinter as tk
        from tkinter import messagebox, scrolledtext, simpledialog, ttk
    except ImportError:
        print("错误：当前 Python 环境未安装 tkinter，无法启动图形界面。")
        print("可改用命令行子命令：list / pull / delete / show。")
        return 1

    client = OllamaClient(base_url=base_url)
    models: List[ModelInfo] = []

    root = tk.Tk()
    root.title("Ollama 模型管理器")
    root.geometry("760x520")

    top = ttk.Frame(root, padding=8)
    top.pack(fill="x")
    ttk.Label(top, text=f"服务地址：{base_url}").pack(side="left")
    status_var = tk.StringVar(value="就绪")
    ttk.Label(top, textvariable=status_var).pack(side="right")

    tree = ttk.Treeview(
        root, columns=("name", "size", "modified"), show="headings", height=14
    )
    tree.heading("name", text="模型名称")
    tree.heading("size", text="大小")
    tree.heading("modified", text="修改时间")
    tree.column("name", width=300)
    tree.column("size", width=110, anchor="e")
    tree.column("modified", width=300)
    tree.pack(fill="both", expand=True, padx=8)

    detail = scrolledtext.ScrolledText(root, height=10, wrap="word")
    detail.pack(fill="both", expand=True, padx=8, pady=(8, 0))

    def set_status(text: str) -> None:
        root.after(0, status_var.set, text)

    def show_text(text: str) -> None:
        def _update() -> None:
            detail.delete("1.0", "end")
            detail.insert("1.0", text)

        root.after(0, _update)

    def selected_name() -> Optional[str]:
        selection = tree.selection()
        if not selection:
            messagebox.showinfo("提示", "请先在列表中选中一个模型。")
            return None
        return str(tree.item(selection[0], "values")[0])

    def run_in_thread(work, done_message: str) -> None:
        def _target() -> None:
            try:
                work()
                set_status(done_message)
            except OllamaError as exc:
                set_status("操作失败")
                root.after(0, lambda: messagebox.showerror("错误", str(exc)))

        threading.Thread(target=_target, daemon=True).start()

    def refresh() -> None:
        def _work() -> None:
            nonlocal models
            models = client.list_models()

            def _update() -> None:
                tree.delete(*tree.get_children())
                for model in models:
                    tree.insert(
                        "",
                        "end",
                        values=(model.name, model.size_human, model.modified_at),
                    )

            root.after(0, _update)

        set_status("正在刷新模型列表 ...")
        run_in_thread(_work, "刷新完成")

    def pull() -> None:
        name = simpledialog.askstring(
            "下载模型", "输入模型名称，如 llama3.2 或 qwen2.5:7b：", parent=root
        )
        if not name:
            return

        def _work() -> None:
            client.pull_model(
                name.strip(),
                on_progress=lambda e: set_status(
                    f"下载 {name}：{e.get('status', '')}"
                ),
            )
            refresh()

        set_status(f"正在下载 {name} ...")
        run_in_thread(_work, f"模型 {name} 下载完成")

    def delete() -> None:
        name = selected_name()
        if not name:
            return
        if not messagebox.askyesno("确认删除", f"确认删除本地模型 {name}？"):
            return

        def _work() -> None:
            client.delete_model(name)
            refresh()

        run_in_thread(_work, f"模型 {name} 已删除")

    def show() -> None:
        name = selected_name()
        if not name:
            return

        def _work() -> None:
            info = client.show_model(name)
            show_text(json.dumps(info, ensure_ascii=False, indent=2))

        run_in_thread(_work, f"已加载 {name} 详情")

    buttons = ttk.Frame(root, padding=8)
    buttons.pack(fill="x")
    ttk.Button(buttons, text="刷新列表", command=refresh).pack(side="left", padx=4)
    ttk.Button(buttons, text="下载模型", command=pull).pack(side="left", padx=4)
    ttk.Button(buttons, text="查看详情", command=show).pack(side="left", padx=4)
    ttk.Button(buttons, text="删除模型", command=delete).pack(side="left", padx=4)

    refresh()
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(run_gui())
