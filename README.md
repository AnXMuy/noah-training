# Interactive LLM

本文面向接手训练代码的开发者，说明项目结构、数据流程和代码入口。项目目标是训练支持文本全双工交互的语言模型，当前包含数据转换、样本加载和原生 PyTorch 双卡模型并行、多节点数据并行训练代码。

## 目录导航

- [检查点目录](checkpoints/README.md)，存放 Qwen4 模型权重和加载所需文件。
- [数据处理目录](data_process/README.md)，构造带说话人和时间片信息的训练样本。
- [统一训练数据格式](docs/training-data-format.md)，规定所有来源接入训练时使用的 JSONL 字段与转换要求。
- [文本全双工训练机制](docs/training-design.md)，说明 loss、时间片监督、训练参数和优化手段。
- [交互推理演示](docs/inference.md)，在模型发言时追加输入，逐片查看两条文本轨。
- [源码目录](src/README.md)，包含训练样本加载器及当前训练入口。
- [开发进度](docs/development-status.md)，记录已实现部分和缺失环节。
- [开发规范](docs/repository-guidelines.md)，规定代码修改前的阅读顺序、编码风格和验证方式。

当前默认训练为 [datav2_run2](docs/datav2-run2.md)，使用五类各 24,000 条的数据和双节点 16 卡配置。

## 环境依赖

基础依赖版本列在 requirements.txt，Hopper 使用的 Triton 3.9.0 覆盖版本列在 requirements-triton.txt，安装顺序见执行脚本说明。[依赖安装](scripts/README.md#训练加速依赖)Python 环境使用独立 venv 维护，训练和转换使用 `src/train/.venv`，标注服务使用 `.venv-annotation`。两个环境均设置 `include-system-site-packages = false`。

在项目根目录执行 Python 或安装依赖前，先加载项目内的缓存与临时目录配置。

```bash
source scripts/project_env.sh
src/train/.venv/bin/python -m pip --version
.venv-annotation/bin/python -m pip --version
```

所有修改、依赖安装、缓存和临时文件均写入本项目目录。环境管理与启动方式见[执行脚本](scripts/README.md)。

处理完成的数据放在 `data/`，当前保留 `dataset_aligned_1207`。可复用代码放在 `src/`，可执行 Shell 脚本放在 [scripts](scripts/README.md)。临时处理代码放在 `script_tmp/`，使用完后删除。

## 当前代码路径

数据转换调用本机 Gemma 标注服务，生成标准 JSONL。数据加载器将记录按训练说话人展开，再转换为输入 token 和训练标签。`src/train/train.py` 提供并行编码入口，`src/train/train_parallel.py` 启动原生双卡训练循环。运行状态见[开发进度](docs/development-status.md)。

## 代码与文档约定

Python 代码遵循项目代码规范。新增或修改目录内代码前，先阅读该目录的 README。项目说明文档默认使用简体中文，模型上游随附文件保留其原格式。

项目自有说明文档集中放在 [docs](docs/README.md)，各目录 README 保留在原目录。根目录 `AGENTS.md` 链接到文档目录中的开发规范。
