# 仓库开发规范

本文规定本仓库自有代码和文档的修改方式。修改前，先读目标目录 README，再检查目标文件的调用方与依赖。涉及训练链路时，同时读[开发进度](development-status.md)。第三方目录遵循随附 README 和 AGENTS.md。

## Python 代码

- 执行 `code-review-style-guide` 的 P0–P4 规范，正确性优先。
- 名称体现领域含义，公开签名写完整类型。避免 `Any`、裸容器和动态属性；单次调用不抽 helper。
- 只捕获需要恢复的窄范围异常，让未预期错误暴露。
- 注释、docstring、日志和 CLI help 使用英文，只说明必要原因。
- 训练逻辑放在 trainer 模块，入口负责配置和调用。
- 用 Black 格式化项目代码。编译后检查数据格式、标签、过滤和重试语义。

## 文件组织

- 临时处理代码统一放在 `script_tmp/`，使用完后删除。
- 处理完成的标准数据统一放在 `data/`，按数据集和处理版本组织。
- 可复用代码放在 `src/`，按功能组织模块。
- 可执行 Shell 脚本放在 `scripts/`。
- 项目自有说明文档统一放在 `docs/`，目录 README 保留在各自目录。根目录 `AGENTS.md` 通过符号链接指向 `docs/` 内的开发规范。
- 所有修改、依赖安装、缓存和临时文件均限定在本项目目录内。写入其他目录须由用户明确授权。

## Python 环境

项目 Python 环境使用独立 venv 维护，设置 `include-system-site-packages = false`。训练使用 `src/train/.venv`，标注服务使用 `.venv-annotation`。运行、安装依赖和验证时，先加载 `scripts/project_env.sh`，再显式调用对应环境的 `bin/python`，通过 `python -m pip` 管理依赖。缓存和临时文件统一写入项目内的 `.cache/`。

## 训练数据

新增数据源、编写转换或标注代码、修改加载器、接入训练框架时，先读[统一训练数据格式](training-data-format.md)。所有来源统一转换为该 JSONL 格式，使用代码或 API 补充字段。涉及已有数据语义或新增标注规则的调整时，先与用户确认。

## 文档

项目自有说明文档默认使用简体中文。每个项目目录都应有 README，说明目录中的文件和子目录。模型权重随附的上游文档与第三方依赖文档保留原格式。

## 验证命令

在仓库根目录运行以下命令。

```bash
black data_process/1204_zhifei/*.py src/dataloader/*.py src/dataloader/utils/*.py src/train/train.py
python -m py_compile data_process/1204_zhifei/*.py src/dataloader/*.py src/dataloader/utils/*.py src/train/*.py
```
