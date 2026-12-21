# 执行脚本

当前启动脚本默认单机八卡，4 个双卡进程、微批 2、累积 4，全局 batch 32。直接运行 `bash scripts/train_duplex.sh` 即可。下面双节点相关说明仅在显式设置 `NODE_COUNT=2` 时适用。切换布局后不恢复原双节点检查点。

从任意工作目录调用本目录的 Shell 脚本。脚本自动定位项目根目录。

## 蒸馏数据静默清理

`clean_distilledqa.sh` 将 `/data/jiangzx/data_mining/chunkwise_data/standard` 的全部标准 JSONL 固定到本地原始快照，再清理连续全员空片。全部结尾空片删除，其余空片按 `floor(log₂(n)) + 1` 压缩并保留原时间覆盖。音频继续使用源文件，清理后的 `audio_path` 转为绝对路径。

```bash
bash scripts/clean_distilledqa.sh
```

默认输出到 `data/distilledQA_1217/standard/`，原始副本放在同级 `source_snapshot_<UTC时间>/standard/`，汇总报告为 `silence_audit.json`，逐条记录审查结果放在 `silence_audit/`。已有输出会保留。处理新批次时用 `OUTPUT_ROOT` 选择新的数据目录，可通过 `SOURCE_DIRECTORY` 和 `CLEANUP_WORKERS` 指定源目录和处理进程数，默认 4 个进程。

历史 `snapshot_fixed` 已清理，旧编码缓存保留。训练直接编码数据根目录下的 `standard/`。切换数据版本时保留旧目录，将目标 JSONL 放入 `standard/`，并指定独立的 `ENCODED_DATA`。数据目录说明见 [distilledQA_1217](../data/distilledQA_1217/README.md)。

## 将随机等待写入标准数据

```bash
bash scripts/augment_distilledqa_waits.sh
```

该命令就地替换 `data/distilledQA_1217/standard/`。每条对话仅保留一个增强结果，仅在相邻非空发言的单一说话人切换处加入一次 1～3 片全空等待。同一说话人内部的停顿和连续空片均不触发插入。开场、结尾和重叠说话不增加等待。用户到 AI、AI 到用户及其他单人话轮切换使用相同规则。

处理时先写临时目录，对每个文件重新完整读取并复核记录数量、原时间片恢复、发言内容和人物标注，再替换标准目录。增强前数据移动到 `standard_before_wait_v2/` 供回滚，不纳入默认训练。原始同步快照也保留。汇总和 SHA-256 写入 `wait_augmentation_audit.json`，再次执行会拒绝对同一批数据重复增强。`DATA_ROOT`、`WAIT_SEED`、`WAIT_WORKERS` 可覆盖数据目录、种子和进程数，默认种子 1205、4 个进程。

新增片带 `synthetic_wait=true`，后续时间片按插入量平移。原始音频、完整转写及原始时长字段保留，增强后的时间线用于文本训练，与原始音频不再直接对齐。不要对增强结果再执行结尾静默清理。训练编码阶段已取消额外增强和原版样本复制。

- `serve_annotation.sh` 使用 4 张 GPU 启动 Gemma 4 标注服务，上下文长度为 25,000 token。默认使用 GPU 4～7，端口为 8001。

```bash
bash scripts/serve_annotation.sh
```

可用 `CUDA_VISIBLE_DEVICES`、`ANNOTATION_PYTHON`、`ANNOTATION_MODEL` 和 `ANNOTATION_PORT` 覆盖设备、解释器、权重路径和端口。服务日志由调用方重定向到 `data/` 下对应任务的日志目录。

项目所在文件系统不支持 Unix socket 文件，标注服务使用 Linux abstract IPC 地址进行进程通信。

服务默认启用 eager 执行。该文件系统上的 Inductor 编译缓存曾出现 stale file handle 错误。

Triton 缓存按进程隔离，存放在 `.cache/triton/`，避免多卡进程同时替换同一缓存文件。

训练与转换使用 `src/train/.venv`，标注使用 `.venv-annotation`。两个 venv 均设置 `include-system-site-packages = false`，依赖安装在各自目录内。

`project_env.sh` 将 Python、pip、Hugging Face、ModelScope、PyTorch、Triton、CUDA 和 vLLM 缓存及临时文件统一设到项目内的 `.cache/`。Qwen4 的 PLE 表缓存使用 `MODELSCOPE_CACHE`。启动脚本自动加载该配置。手动运行 Python 或维护依赖时，先加载配置，再调用对应解释器。

```bash
source scripts/project_env.sh
src/train/.venv/bin/python -m pip list
```

`prepare_aligned.sh` 转换本批对齐数据，支持传入 `--workers` 和 `--limit`。完成的逐条标注可在续跑时复用。

## 新来源的 chunkwise 转换

`serve_chunkwise.sh` 使用项目 `.venv-annotation` 在 GPU 0、1 上启动 Gemma 4 12B IT Duplex SFT 的 vLLM 服务，默认张量并行度为 2、显存利用率为 0.95、最大上下文长度为 25600、最大并发序列数为 16，服务端口为 8002。可通过 `CUDA_VISIBLE_DEVICES`、`CHUNKWISE_TENSOR_PARALLEL_SIZE`、`CHUNKWISE_GPU_MEMORY_UTILIZATION`、`CHUNKWISE_MAX_MODEL_LEN`、`CHUNKWISE_MAX_NUM_SEQS` 和 `CHUNKWISE_PORT` 覆盖配置。默认模型位于 `/data/jiangzx/checkpoints/google/gemma-4-12B-it-duplex-sft-320-full`。

输入 JSONL 每行包含稳定的 `id`、2～5 位说话人的 `people` 列表，以及按顺序排列的 `complete_content` 轮次，每轮提供 `people_id` 和 `text`。可传入 `class`、`sub_class`、`language`、`topic`、`key_word`、`time_len` 与人物 `description`，作为生成上下文。说话人编号从 0 连续递增，对应模型格式的 `<S1>`～`<S5>`。

以下命令依次运行 12B chunkwise 生成、31B 上下文标注。请先在终端一启动两个服务，并按需分别设置 GPU 和日志位置。输出路径需位于项目 `data/` 下。

```bash
bash scripts/serve_chunkwise.sh

bash scripts/generate_chunkwise.sh \
    --input /path/to/dialogues.jsonl \
    --output data/my_dataset/chunkwise/generated.jsonl \
    --model gemma4-12B-it-duplex-sft-320-full

bash scripts/enrich_chunkwise.sh \
    --input data/my_dataset/chunkwise/generated.jsonl \
    --output data/my_dataset/standard/train.jsonl \
    --model gemma4-31B-it
```

标注阶段默认请求 `http://127.0.0.1:8001/v1` 上的 Gemma 4 31B 标注服务。生成结果含模型原文、`duplex_text` 及按 320 ms 还原的 `chunkwised_content`。标准输出沿用统一训练数据格式，可接入现有训练编码和训练脚本。两步均支持 `--resume`，通过输入记录 ID 跳过已写入输出的样本。生成长度不足或格式错误会重试，五次失败后退出，之前成功的记录保留供续跑。

generate 和 enrich 都默认并发处理 16 条记录，可通过 `--workers 32` 调整。TQDM 按成功落盘数更新，输出记录按完成顺序排列。单条任务失败后继续处理其余记录，在 `.failures.jsonl` 文件中保存失败 ID 和错误，批次结束后汇总报错。

单条格式或 API 请求重试耗尽后，失败 ID、错误及生成阶段最后一次原始响应写入输出旁的 `*.failures.jsonl`。批次继续处理其余记录，结束后返回退出码 3。重新运行并传入 `--resume` 可复用成功结果、补齐失败记录。

## 双卡进程训练

当前默认任务为 `datav2_run2`，使用 `data/datav2_1219/standard/` 的五个 JSONL，每类 24,000 条。默认双节点 16 卡、8 个双卡进程，micro batch 2、累积 4，有效 global batch 64。源文件均衡取样、复制隔离、预检、共享存储条件和两端启动命令见 [datav2_run2 运行指南](../docs/datav2-run2.md)。默认起始权重仍为 `checkpoints/qwen4_35b_a3b_modified/`。

```bash
NODE_COUNT=1 PREPARE_ONLY=1 bash scripts/train_duplex.sh
# Start both nodes with the same reachable node-0 address.
MASTER_ADDR=<node0-reachable-address> NODE_COUNT=2 NODE_RANK=0 bash scripts/train_duplex.sh
MASTER_ADDR=<node0-reachable-address> NODE_COUNT=2 NODE_RANK=1 bash scripts/train_duplex.sh
```

编码日志为 `runs/datav2_run2/prepare.log`，训练日志按 node rank 分别写入 `node-0/train.log` 和 `node-1/train.log`。已有 datav2_concat1 为历史版本，本次修改不启动正式训练。

训练脚本直接读取 `$TRAINING_DATA/standard/*.jsonl`，不创建或校验训练快照，也不移动、复制或改写输入数据。`TRAINING_DATA` 默认是 `data/datav2_1219`。训练前将所选版本放在该数据根目录的 `standard/` 中，旧版改用其他目录名保存。例如，要选用 `standard_before_wait_v2/` 时，先将原 `standard/` 改名保存，再将该目录改名为 `standard/`。正在运行训练或编码时保持其输入与缓存不变。

`DATASET_NAME` 默认取数据根目录名称。`MODEL_NAME` 默认是 `datav2_run2`，`RUN_DIR` 默认为 `runs/datav2_run2/`，`RUN_ID` 可为运行目录增加后缀。默认编码缓存为 `runs/<数据集名>_window_2048_overlap_512_prompt_v4_balanced_v1_concat_v2_s50_100/`，可用 `ENCODED_DATA` 指定其他目录。编码器比较输入摘要和划分清单，数据不变时复用完成的缓存，数据改变时拒绝复用旧目录。切换版本应指定新的编码缓存目录。`SNAPSHOT_ID` 和 `DATA_SNAPSHOT` 不再参与训练启动。

继续已有训练时，保留原数据和检查点，并显式设置原 `ENCODED_DATA`、`RUN_DIR` 与 `RESUME_FROM_CHECKPOINT`。此前累积 8 的任务恢复时还需设置 `ACCUMULATION_STEPS=8`，保持恢复参数一致。已有快照路径和旧编码缓存保持原样，正在运行的训练继续使用原输入。编码按来源并行，完成标记支持中断重跑。默认 `ENCODE_WORKERS=16`，训练 DataLoader 固定为 0 个 worker。

`MAX_STEPS`、`LEARNING_RATE`、`WARMUP_RATIO` 控制优化步数和调度。`MICRO_BATCH_SIZE`、`ACCUMULATION_STEPS` 默认分别为 2 和 4。`GPUS_PER_PROCESS=1` 表示一张卡一个进程，设为 2 表示两张卡一个进程。`OPTIMIZER_GPU_BUDGET_GIB=-1` 关闭 offload，`0` 将全部优化器状态放到 CPU，正数表示每卡 GPU 状态预算。`NODE_COUNT`、`NODE_RANK`、`MASTER_ADDR` 和 `MASTER_PORT` 控制多节点启动。双节点时每个节点使用本地 8 张卡、4 个进程，合计 8 个进程和 16 张卡。`EVAL_STEPS`、`SAVE_STEPS` 和 `VALIDATION_LIMIT` 控制验证、保存和 smoke test 范围。`MAX_TOKENS`、`OVERLAP_TOKENS` 控制编码，缓存名包含数据集名、窗口长度、重叠长度和提示词版本。`TRAINING_DATA`、`TRAINING_MODEL`、`TRAINING_PYTHON` 可覆盖输入路径和解释器。

新版默认数据保留源时间片，训练和验证按原始对话组划分，副本不跨分区。非 roleplay 在编码阶段拼接并插入跨话题 50～100 个空片，roleplay 独立，旧版随机等待数据与缓存保持原样。

`EARLY_STOPPING_PATIENCE` 默认是 `5`，表示连续 5 次验证没有改善后停止。`EARLY_STOPPING_MIN_DELTA` 默认是 `0`，可设置为正数要求 validation loss 至少下降指定幅度才算改善。checkpoint 轮换按每个 checkpoint 保存时的 validation loss 排序，旧 checkpoint 缺少该指标时不会优先保留。

```bash
MASTER_ADDR=<node0-reachable-address> NODE_RANK=0 \
    MAX_STEPS=20000 MICRO_BATCH_SIZE=2 ACCUMULATION_STEPS=4 \
    bash scripts/train_duplex.sh --loss-weights 1 1 1 1
```

四个权重依次对应目标文本、发言开始、发言结束和片结束，已有说话人、token 类型及重复历史 mask 生效。追加参数传给 `src.train.train_parallel`，使用连字符参数名。完整参数可通过以下命令查看。

加速开关也通过追加 CLI 参数设置，默认值如下。

| 参数 | 默认值 | 作用 |
| --- | --- | --- |
| `--supervised-logits-only` | 开启 | 仅投影有效监督位置，完整输入仍参与 decoder 计算 |
| `--fused-optimizer` | 开启 | GPU FP32 AdamW 使用融合算子，CPU offload 保留原实现 |
| `--metrics-steps` | 10 | 首步及每 10 步计算完整训练诊断，每步仍输出 loss |
| `--eval-batch-size` | 2 | 每进程验证批大小，全部验证窗口仍参与统计 |
| `--group-by-length` | 关闭 | 按长度分组以减少 padding，改变样本访问顺序 |

恢复旧 checkpoint 时保持原设备布局、微批和累积设置，可以使用新的投影、融合优化器、诊断频率及验证批大小。融合运算存在浮点舍入差异。长度分组默认关闭，启用后配置与旧 checkpoint 不匹配，需要开始独立实验。对照实验可以使用独立 `RUN_DIR`，追加 `--no-supervised-logits-only --no-fused-optimizer --metrics-steps 1 --eval-batch-size 1` 回退这些可选优化。梯度裁剪仍使用等价的 foreach 实现。[实现与实测](../docs/training-acceleration.md)

```bash
source scripts/project_env.sh
src/train/.venv/bin/python -m src.train.train_parallel --help
```

当前默认训练入口是仓库内的 `src.train.train_parallel` 原生训练器，负责可配置的设备布局、数据并行、定制损失和检查点恢复。`src/train/ms-swift/` 保留旧的 ms-swift 入口及依赖，`train_duplex.sh` 不会调用它，因为当前 JSONL 编码缓存、特殊 token 监督和原生 checkpoint 格式都由原生训练器直接消费。

恢复时沿用原运行目录、数据、微批、累积、学习率和目标步数。最新完整检查点包含 `_COMPLETE.json`。训练恢复和编码缓存复用分别由各自完成标记判断。

```bash
RUN_DIR="$PWD/runs/aligned_1207_full_时间戳" \
RESUME_FROM_CHECKPOINT="$PWD/runs/aligned_1207_full_时间戳/checkpoints/checkpoint-200" \
    bash scripts/train_duplex.sh
```

`--stop-after-steps 2` 会受至少完成一轮的约束，实际停止步数自动提高至一轮所需步数。检查运行可同时使用 `--eval-steps 2 --save-steps 2 --validation-limit 4` 缩小验证范围。正式训练使用完整验证缓存。实际验证范围见开发进度。[训练设计](../docs/training-design.md) · [开发进度](../docs/development-status.md)

## 手动运行本批数据

在项目根目录操作，先创建日志目录。

```bash
cd /data/jiangzx/interactive_LLM
set -o pipefail
mkdir -p data/dataset_aligned_1207/v5/logs
```

终端一启动标注服务，默认占用 GPU 4～7。服务就绪后保持终端运行。

```bash
bash scripts/serve_annotation.sh 2>&1 | tee data/dataset_aligned_1207/v5/logs/annotation_manual.log
```

终端二确认服务返回 `gemma4-31B-it`，再运行全量转换。

```bash
cd /data/jiangzx/interactive_LLM
set -o pipefail
curl --fail http://127.0.0.1:8001/v1/models
bash scripts/prepare_aligned.sh --workers 32 2>&1 | tee data/dataset_aligned_1207/v5/logs/conversion_manual.log
```

转换需要读取每个来源的完整词级时间戳，开始输出进度前可能等待数分钟。转换完成后，标准 JSONL 位于 `data/dataset_aligned_1207/v5/standard/`，汇总为 `summary.json`。中断后重跑同一命令会复用逐条标注。若只做预览，追加 `--limit 2`，预览输出位于 `preview/`。

全量转换完成后，在终端一按 Ctrl+C 停止标注服务，释放 GPU 4～7。确认 GPU 0～7 资源充足后启动训练。

```bash
TRAINING_DATA="$PWD/data/dataset_aligned_1207/v5" \
DATASET_NAME=dataset_aligned_1207_v5 \
bash scripts/train_duplex.sh 2>&1 | tee data/dataset_aligned_1207/v5/logs/training_full.log
```

训练输入始终为所选数据根目录下的 `standard/`。更换数据后，用 `ENCODED_DATA` 指定新的编码缓存目录，无需设置快照参数。

## 导出和逐片生成评估

先将原生四进程检查点导出为 Hugging Face 权重，再使用评估或网页脚本。导出约新增 104 GiB 文本权重，通过符号链接引用项目内的原始配置、视觉权重和分词器，原始模型目录需要保留。导出的索引同时保留 Transformers 所需的 `metadata` 和 `weight_map`。

```bash
bash scripts/export_duplex.sh \
    --checkpoint runs/aligned_1207_full_时间戳/checkpoints/checkpoint-200 \
    --output runs/aligned_1207_full_时间戳/export-200
bash scripts/evaluate_duplex.sh \
    --model runs/aligned_1207_full_时间戳/export-200 \
    --output runs/aligned_1207_full_时间戳/evaluation-200 \
    --sample-limit 32 --chunk-limit 300 --max-new-tokens 64
bash scripts/infer_duplex.sh --model runs/aligned_1207_full_时间戳/export-200
# Optional custom identities are also editable on the demo page.
# --listen-prompt "Visitor" --talk-prompt "Shopkeeper"
```

独立评估沿用验证对话 ID，后续历史使用自身生成结果。训练期间每 200 步的验证推理直接复用 GPU 上的原生模型，输出位于运行目录的 `validation_inference/step-步数.json`。`GENERATION_SAMPLES`、`GENERATION_MAX_NEW_TOKENS` 默认分别为 4 和 64。[推理指南](../docs/inference.md)

## 训练加速依赖

训练环境使用项目内的 `src/train/.venv`。加速依赖固定在根目录 requirements，CUDA 卷积扩展需在 PyTorch 安装完成后构建。

```bash
source scripts/project_env.sh
src/train/.venv/bin/python -m pip install flash-linear-attention==0.6.1 fla-core==0.6.1 causal-conv1d==1.7.0 --no-build-isolation
```

本机编译 wheel 保存在项目 pip 缓存。训练环境已升级到 Triton 3.9.0。安装基础依赖后，执行以下覆盖安装。Torch 2.14.0 的元数据仍要求 Triton 3.8，因而该覆盖单独记录在 requirements-triton.txt，pip check 会报告版本约束冲突。

```bash
source scripts/project_env.sh
src/train/.venv/bin/python -m pip install --no-deps -r requirements-triton.txt
```

验证范围及既有依赖约束告警见开发进度。[开发进度](../docs/development-status.md)

## 终端输出

train_duplex.sh 在终端显示 tqdm 总步数进度条、当前 epoch 编号及完成百分比，同时保留首步及每 10 步训练摘要、验证 loss 和退出状态。摘要包括 step、loss、学习率、梯度范数和耗时。CONSOLE_LOG_STEPS 可调整摘要间隔。完整输出保存在运行目录的 prepare.log 和 train.log，错误退出时显示日志路径。此设置在下次启动脚本时生效。

当前 epoch 百分比按各数据并行副本已消费的微批数除以该副本每轮微批总数计算，包含梯度累积和丢弃不完整批次的实际行为。进度条每个优化步更新，恢复后沿用检查点的数据游标。训练 JSON 日志包含 `max_steps`、`epoch` 和 `epoch_percent`。早停时总步数进度可低于 100%。这些显示改动在下次启动时生效。

验证摘要同时显示 `text_loss`、`text_first_loss`、`speak_recall`、发言与静默各自的 F1，以及两类等权的 `decision_macro_f1` 和 `decision_balanced_accuracy`。全量验证仍保留自然的静默比例，不更改标签或训练 loss。checkpoint 选择及早停仍使用原 `eval_loss`。周期生成默认展示 4 个片段，主要用于检查具体输出，不能替代全量验证指标。

## 非 roleplay 跨话题拼接

默认 CONCATENATE_CONVERSATIONS=1，按 1、2、3 条组数接近 1∶1∶1 组合，间隔均匀抽样 50～100 个空片。roleplay 独立，原始数据保持不变，新版数据按 JSONL 内原始对话组独立划分验证。默认使用 balanced_v1_concat_v2_s50_100 编码缓存及 datav2_run2 运行目录，非 roleplay 仅在同一个来源 JSONL 内拼接。CONCATENATE_CONVERSATIONS=0 关闭，SILENCE_MIN、SILENCE_MAX 调整范围，--recovery-validation-limit 控制额外验证窗口数。原起始权重不变，尚未自动启动正式训练。完整操作与评估命令见[拼接训练说明](../docs/conversation-concatenation.md)。

## 验证加速开关

训练默认启用验证 MoE 统计向量化和每 GPU 上限 16 GiB 的 FSDP 完整参数缓存，实际预算按显存余量缩减，并预留 8 GiB 验证工作空间。验证后恢复分片，训练批大小、完整验证集合与 checkpoint 排名规则保持原样。验证会输出进度，生成和 checkpoint 保存耗时单独显示。

可追加 `--validation-cache-gib 8` 调低缓存预算，或同时追加 `--validation-cache-gib 0 --no-fast-validation-router` 关闭本次计算加速。保持现有拓扑和训练配置即可恢复旧 checkpoint。真实模型性能与测试边界见[训练加速对照](../docs/training-acceleration.md)。
