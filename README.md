# ollama-model-manager

一个用 Python 编写的 Ollama 本地模型管理工具，提供命令行界面和可选的 tkinter 图形界面，通过 Ollama 官方 HTTP API（默认 `http://localhost:11434`）管理本地模型：查看列表、下载、删除、查看详情。

核心逻辑与界面分离：`ollama_model_manager/client.py` 只负责与 API 通信，不依赖任何界面库；命令行（`cli.py`）和图形界面（`gui.py`）都复用同一个客户端。仅使用 Python 标准库，无第三方依赖。

## 功能

- **列表**：列出本地已下载模型（名称、大小、修改时间），支持 JSON 输出（`GET /api/tags`）
- **下载**：拉取模型并实时显示下载进度（`POST /api/pull`，流式响应）
- **删除**：删除本地模型，删除前有确认询问，可用 `-y` 跳过（`DELETE /api/delete`）
- **详情**：查看模型家族、参数规模、量化等级、许可证、Modelfile 等信息，支持原始 JSON 输出（`POST /api/show`）
- **图形界面**：tkinter 窗口，列表刷新 / 下载 / 删除 / 查看详情，耗时操作在后台线程执行不卡界面
- **自定义地址**：`--host` 参数或环境变量 `OLLAMA_HOST` 指定 Ollama 服务地址（例如局域网内另一台机器）
- **友好报错**：服务未启动、模型不存在等情况给出中文错误提示

## 安装

前置条件：

- Python 3.9 及以上
- 本机（或目标机器）已安装并启动 [Ollama](https://ollama.com/)：

  ```bash
  ollama serve
  ```

获取源码后可直接运行，无需安装：

```bash
git clone https://github.com/zwx12581/ollama-model-manager.git
cd ollama-model-manager
python -m ollama_model_manager list
```

也可以安装为命令行工具（可选）：

```bash
pip install .
ollama-model-manager list
```

> 图形界面需要 tkinter。Windows / macOS 官方 Python 一般自带；Linux 若缺失，可安装系统包（如 Debian/Ubuntu 的 `python3-tk`）。没有 tkinter 时命令行功能不受影响。

## 使用示例

以下示例以 `python -m ollama_model_manager` 为例，安装后可把命令换成 `ollama-model-manager`。

### 列出本地模型

```bash
python -m ollama_model_manager list
```

输出示例：

```
模型名称                                  大小  修改时间
------------------------------------------------------------------------
llama3.2:latest                        1.9 GB  2026-12-01T10:00:00+08:00
qwen2.5:7b                             4.4 GB  2026-12-02T09:30:00+08:00

共 2 个模型
```

JSON 输出（便于脚本处理）：

```bash
python -m ollama_model_manager list --json
```

### 下载模型

```bash
python -m ollama_model_manager pull llama3.2
python -m ollama_model_manager pull qwen2.5:7b
```

下载过程中会实时显示进度（已下载大小 / 总大小 / 百分比）。

### 查看模型详情

```bash
python -m ollama_model_manager show llama3.2
python -m ollama_model_manager show llama3.2 --json   # 原始 JSON
```

### 删除模型

```bash
python -m ollama_model_manager delete llama3.2        # 删除前会询问确认
python -m ollama_model_manager delete llama3.2 -y     # 跳过确认直接删除
```

### 图形界面

```bash
python -m ollama_model_manager gui
```

### 连接其他机器上的 Ollama

```bash
python -m ollama_model_manager --host http://192.168.1.10:11434 list
# 或
OLLAMA_HOST=http://192.168.1.10:11434 python -m ollama_model_manager list
```

> 远程机器需要让 Ollama 监听局域网地址（设置环境变量 `OLLAMA_HOST=0.0.0.0` 后重启 Ollama 服务），并注意防火墙与访问安全，不要把 Ollama 端口直接暴露到公网。

## 项目结构

```
ollama-model-manager/
├── ollama_model_manager/
│   ├── __init__.py      # 包入口，导出核心类
│   ├── __main__.py      # python -m ollama_model_manager 入口
│   ├── client.py        # 核心逻辑：Ollama HTTP API 客户端（无界面依赖）
│   ├── cli.py           # 命令行界面
│   └── gui.py           # tkinter 图形界面（延迟导入 tkinter）
├── tests/
│   ├── test_client.py   # 客户端测试（mock API）
│   └── test_cli.py      # 命令行测试（mock 客户端）
├── pyproject.toml
├── README.md
├── LICENSE
└── .gitignore
```

## 运行测试

单元测试使用 `unittest.mock` 模拟 Ollama API，**不依赖真实的 Ollama 服务**，无需启动 `ollama serve`：

```bash
python -m unittest discover -s tests -v
```

## 常见问题

**Q：运行后报「无法连接 Ollama 服务」？**

A：先确认 Ollama 已启动：运行 `ollama serve`，或在浏览器打开 `http://localhost:11434` 能看到 `Ollama is running`。如果 Ollama 在其他机器或端口上，用 `--host` 或环境变量 `OLLAMA_HOST` 指定正确地址。

**Q：下载模型很慢或中途失败？**

A：下载速度取决于网络与模型大小。失败后重新运行同一条 `pull` 命令即可，Ollama 会复用已下载的部分继续下载。

**Q：删除模型时报 404 / model not found？**

A：模型名称写错或该模型未下载。先用 `list` 确认本地模型的准确名称（注意带 `:latest` 等标签时需写全，或用不带标签的名称）。

**Q：`gui` 子命令报未安装 tkinter？**

A：当前 Python 环境缺少 tkinter 组件。Windows/macOS 请使用官方安装包并勾选 tcl/tk 组件；Linux 安装 `python3-tk`（Debian/Ubuntu）等对应系统包。或者直接使用命令行子命令，功能相同。

**Q：能管理远程服务器上的模型吗？**

A：可以。用 `--host http://服务器IP:11434` 连接，前提是远程 Ollama 监听了对外地址且端口可达。请只在可信网络内这样做，Ollama API 本身没有鉴权，不要暴露到公网。

## 许可证

本项目采用 [MIT 许可证](LICENSE)，版权归 zwx12581 所有。

## 联系作者

如有使用问题请与作者联系，获取帮助：请在 GitHub 仓库的 Issues 页面提问。
