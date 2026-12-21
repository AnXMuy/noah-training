# 文本全双工训练机制

本文说明当前默认脚本实际采用的数据组织、损失函数和训练优化，供运行本项目训练的开发者理解实验设置。阅读时可结合标准 JSONL 字段和启动命令。[统一数据格式](training-data-format.md) · [运行指南](../scripts/README.md)

## 训练目标与调用链

模型基于 `checkpoints/qwen4_35b_a3b_modified`，以因果语言模型的监督微调方式学习时间片文本。每个目标说话人展开为一组窗口，统一提示词将输入侧定义为现实用户、输出侧定义为自然个人助理。模型根据该提示词、历史输入输出及当前片输入，预测当前片发言及结束标记。听与说的重叠通过同一时间片同时保留两侧文本来表示。

默认脚本直接编码 `standard/*.jsonl`，输入摘要一致时复用 Arrow 缓存，再启动四个原生 PyTorch 进程。每个进程绑定两张 GPU，分别运行两个 decoder 阶段。同一阶段的四份副本通过 FSDP2 分片参数和梯度。

```text
standard/*.jsonl
  → src.train.train prepare / trainer.prepare_training_data
  → runs/数据集名_window_2048_overlap_512_prompt_v4/{shards,train,validation}
  → torchrun --nproc_per_node 4 / src.train.train_parallel
  → ParallelTrainer / Qwen4MoeForCausalLM
  → weighted_causal_objective / ShardedAdamW
```

文本模型直接加载原检查点的语言模型及输出头。视觉权重在推理导出时通过原检查点索引保留。预编码标签直接传入损失函数，动态补齐位置使用 `labels=-100`、`attention_mask=0`。[训练入口](../src/train/train_parallel.py) · [模型分片](../src/train/parallel.py)

## 一条对话如何变成训练样本

### 时间片与数据过滤

现有转换规则按 `floor((词起始秒数 + 0.080) / 0.320)` 分配词条，片宽为 320 ms。同片各说话人保留各自文本，词条按起始时间排序。一个词整体分配到起始时间所属片，词持续时间用于数据来源记录。

连续 n 个全员空片压缩为 `floor(log₂(n)) + 1` 条记录，按原网格均匀划分连续区间，保留完整时间跨度。此规则从处理版本 v5 起生效。序列化器按记录顺序生成 token，压缩区间的真实秒数保存在元数据中。既有 v4 数据采用超过五片压成五条的规则。[数据格式](training-data-format.md)

编码时要求对话 `ready=true`，并至少有一位 `trained=true` 的说话人。每位符合条件的说话人分别展开为样本。`quality`、`description`、`key_word` 和 `proactive` 参与上游标注、过滤或提示词生成，编码器实际使用 `ready`、`trained`、`prompt` 和分片文本。

沿用的质量规则包括 `normal`、`short_no_exchange`、`unintelligible`、`degenerate`。对齐密度问题也会影响 `ready`。中文或含汉字的片，全部轨道合计超过 5 个计数单位会触发密度过滤。其他语言按单轨检查，片内达到 12 个单位，或同一起始时间达到 6 个单位，也会触发过滤。计数单位为汉字或外文词，具体实现见转换代码。

标注提示要求至少 30% 实质参与才设置 `trained=true`，最终代码还要求该人有非空词条。这一资格依赖模型标注，`chunk_participation_pct` 作为统计字段保留。角色、场景和主动发起标记用于渲染角色提示词，场景背景限于开场前可知信息。[转换规则](../data_process/1204_zhifei/process_item.py) · [角色提示词](../data_process/1204_zhifei/training_prompts.py)

### 目标说话人与输入轨

以 `person_1` 为目标时，每片 `person_1` 文本成为 `talk`，其余说话人文本按 `content` 字典顺序直接拼接为 `listen`。拼接使用空字符串连接，多人上下文共享 `PERSON_0_BEGIN` 输入标记。原始人物编号保存在标准数据中，训练输入通过一条合并输入轨承载其他人发言。[说话人展开](../src/dataloader/utils/funcs_load_data.py)

每条样本以输入方与输出方身份共同渲染的双工前缀开始。身份直接来自 `people[].prompt`，目标人物作为输出方，其他人作为输入方，切换目标时同步切换。空身份按普通用户渲染，并随目标人物切换到对应一侧。提示词末尾追加 `TEXT_END`，随后按数组顺序串联所有片。`encode(..., add_special_tokens=False)` 负责普通文本编码，控制 token 由序列化器直接写入 ID。

| 标记 | ID | 训练语义 |
| --- | --- | --- |
| `PERSON_0_BEGIN` | 248077 | 当前片合并输入轨开始 |
| `TEXT_END` | 248099 | 提示词或输入文本结束 |
| `ASSISTANT_BEGIN` | 248100 | 当前片目标发言开始 |
| `ASSISTANT_END` | 248101 | 当前片目标发言结束 |
| `CHUNK_BEGIN` | 248108 | 当前片开始 |
| `CHUNK_END` | 248109 | 当前片结束，推进到下一片 |

目标人在连续多个片讲话时，每片各有一对 `ASSISTANT_BEGIN` 和 `ASSISTANT_END`。发言结束标记表达当前片输出边界，完整样本长度由数据序列和截断控制。

这些 ID 已位于检查点词表范围内，当前训练直接加载对应权重行。检查点 `tie_word_embeddings=false`，输入 embedding 与 `lm_head` 分别存储。上表中的开始类输入 embedding 行与 ID 248045 相同，结束类输入 embedding 行与 ID 248046 相同。对应 `lm_head` 行各自保留检查点数值。训练通过有效输出标签更新输出投影，输入 embedding 通过上下文梯度更新。[检查点配置](../checkpoints/qwen4_35b_a3b_modified/config.json)

### 序列与标签示例

下例有三个片。第一片对方说“你好”，目标静默。第二片对方说“最近怎样”，目标同时说“挺好”。第三片双方静默。普通文本在分词后可以对应多个 token。

```text
角色提示词 TEXT_END
CHUNK_BEGIN PERSON_0_BEGIN 你好 TEXT_END CHUNK_END
CHUNK_BEGIN PERSON_0_BEGIN 最近怎样 TEXT_END ASSISTANT_BEGIN 挺好 ASSISTANT_END CHUNK_END
CHUNK_BEGIN CHUNK_END
```

| 序列位置 | label | 对应学习信号 |
| --- | --- | --- |
| 角色提示词及其 `TEXT_END` | -100 | 提供角色条件 |
| 每片 `CHUNK_BEGIN` | -100 | 提供片边界条件 |
| `PERSON_0_BEGIN`、输入文本及其 `TEXT_END` | -100 | 提供当前片听到的上下文 |
| `ASSISTANT_BEGIN` | 同位置 token ID | 选择开始发言 |
| 目标文本 | 同位置 token ID | 生成发言内容 |
| `ASSISTANT_END` | 同位置 token ID | 结束当前片发言 |
| 每片 `CHUNK_END` | 同位置 token ID | 结束当前片，静默片也有监督 |
| 批处理 padding | -100 | 由 attention mask 屏蔽补齐位置 |

同片的 `listen` 排在 `talk` 前面，模型生成当前片输出时可以访问该片全部输入文本。每片内部仍按因果顺序预测 token。数据使用真实历史目标输出作为后续片上下文，这属于 teacher forcing。在线运行时输入到达顺序、片内等待和输出调度仍需与该序列约定配合。

被设为 `-100` 的输入位置仍参与模型前向计算，并可通过后续输出损失传播梯度。该值只控制对应预测目标是否计入交叉熵。[标签实现](../src/dataloader/InterLLM_dataloader_1204v0.py)

### 长度、重叠分窗与样本权重

训练按目标说话人展开完整对话，再按完整时间片切成多个窗口，每窗最多 2048 个 token。角色提示词、输入、输出和控制标记都占用窗口长度。预测窗口末尾 token 可访问窗内历史，窗口开头 token 的历史更短。实际可用历史随提示词、时间片长度和窗口位置变化。

编码器按标准 JSONL 来源文件启动多个进程。每个来源的 train 和 validation 分片单独写入 runs 编码目录，并在原子提交后写入 `_COMPLETE.json`。合并数据同样原子保存。重新执行相同参数时，已完成分片和合并结果直接加载，未完成分片重新编码。输入摘要、划分清单、模型路径、窗口长度和重叠长度不一致时，程序拒绝复用旧目录。

每窗重复统一角色提示词。从第二窗开始，尽量带入上一窗末尾完整时间片，历史预算默认 512 token。512 是本次实现选用的可调默认值，通过 `OVERLAP_TOKENS` 修改，尚未通过对照实验确定为最优值。历史只提供上下文，其标签全部设为 `-100`。新时间片继续使用原有说话人和 token 类型 mask，全部原始时间片有效目标恰好监督一次。窗口按片边界结束，避免在发言或控制结构中间切断。

提示词较长或首个新时间片较大时，编码器自动缩短重叠历史。若提示词和单个时间片之和超过 2048，则编码报错并给出片序号，由操作者处理该条数据。`OVERLAP_TOKENS=0` 关闭历史重叠。底层加载器原有前缀序列化接口保留，正式训练编码入口使用完整对话分窗。[窗口实现](../src/dataloader/windows.py)

同一对话的合格说话人数和每人窗口数共同决定样本数。较长发言贡献更多监督 token，来源、语言和角色按最终窗口与 token 数进入训练分布。当前沿用自然采样和长静默压缩规则。

## 损失函数

### 因果交叉熵

设输入序列为 `x[0:T]`，同位置标签为 `y[0:T]`。模型在位置 `t-1` 的 logits 预测 `y[t]`。参与监督的位置满足 `t≥1` 且 `y[t]≠-100`，记这些位置组成集合 `S`。优化目标为下式。

```text
CE[t] = -log pθ(y[t] | x[0:t])
L_token = Σ(t ∈ S) w[class(t)] × CE[t] / |S|
```

这里 `x[0:t]` 表示目标 token 之前的输入前缀。项目训练器默认先按左移标签选择有效监督对应的隐藏状态，再进行词表投影，仅将选中行转为 FP32 计算逐 token 交叉熵。完整输入及原标签保留，`-100` 位置继续提供上下文。关闭投影筛选时，损失函数仍先选择有效 logits 行，再转 FP32。标签平滑系数为 0。四类权重依次对应目标文本、`ASSISTANT_BEGIN`、`ASSISTANT_END`、`CHUNK_END`，默认均为 1，可用 `--loss-weights 1 1 1 1` 指定。权重有限且非负，至少一项大于零。分母始终使用原始有效监督 token 数，权重直接缩放各类贡献。原有 `-100` mask 和重叠历史 mask 先于权重生效。[损失实现](../src/train/objective.py)

每片结束时存在两类直接学习信号。目标发言片先预测 `ASSISTANT_BEGIN`，再预测文本与结束标记。目标静默片直接预测 `CHUNK_END`。即使双方都静默，`CHUNK_BEGIN → CHUNK_END` 也会贡献监督。静默行为因此通过词表预测学习。

各类训练监督按有效 token 数累计。较长发言片包含更多文字项，每个静默片只有一个监督项。数据中静默片与发言片占比会影响整体 loss 和 token accuracy 的解释。

### 多卡与梯度累积的归一化

`ParallelTrainer` 先统计所有进程、整个梯度累积窗口的有效因果标签总数。每个微批加权交叉熵之和除以该总数，再乘 `world_size`，抵消 FSDP 梯度平均。默认四个数据并行进程时乘数为 4。每个微批执行 reduce-scatter，梯度在本地分片上累积。较长输出按有效 token 数贡献梯度，重复历史的标签为 -100。

令微批有效监督数为 `n_b`，整个累积窗口跨卡监督数为 `N`，进程数为 `R`，辅助损失为 `A_b`，该微批反向传播的 loss 为下式。

```text
L_b = R × (Σ(t ∈ S_b) w[class(t)] × CE[t] + 0.001 × n_b × A_b) / N
```

辅助项按微批监督 token 数加权，整个更新窗口合计加入一次相应的加权均值。未提供全局计数时使用本批有效监督数。验证 loss 将全部验证窗口的加权损失与辅助项求和，再除以全局有效因果标签数。分类 CE 与准确率按累计 token 数独立统计。记录实验时应同时查看总 loss、分类 CE 和辅助 loss。[项目训练器](../src/train/objective.py)

### 附加目标的当前配置

| 配置 | 当前值 | 含义 |
| --- | --- | --- |
| `loss_type` | `None` | 使用项目加权因果交叉熵 |
| `label_smoothing_factor` | 0 | 使用原始目标分布 |
| `enable_dft_loss` | false | 保持普通交叉熵权重 |
| `enable_channel_loss` | false | 使用统一训练损失 |
| `router_aux_loss_coef` | 0.001 | 加入 MoE 负载均衡辅助项 |
| 时间、静默、重叠分类任务头 | 当前序列通过控制 token 表达这些行为 | 共享语言模型词表预测 |

训练器请求路由 logits，辅助系数固定为 0.001。辅助项沿用 Qwen4 的 top-k 路由负载均衡实现，计算范围为 attention mask 内全部非 padding 输入，包含提示词和历史上下文。日志记录辅助项原始值与专家负载分布。文本训练保留原有模型 next-token 路径。[损失实现](../src/train/objective.py)

配置包含多 token 预测 (MTP) 字段。当前加载类的训练 forward 使用一次 next-token logits 计算 loss，监督目标遵循上述因果交叉熵。[当前模型 forward](../src/train/.venv/lib/python3.12/site-packages/transformers/models/qwen4_moe/modeling_qwen4_moe.py)

## 训练配置与优化手段

### 默认超参数

| 项目 | 当前值 |
| --- | --- |
| GPU / 进程 / 数据并行副本 | 8 / 4 / 4 |
| 每个副本的设备 | (0, 1)、(2, 3)、(4, 5)、(6, 7) |
| 文本参数、梯度 | BF16 |
| Adam 主权重、一阶及二阶矩 | FP32，全部放置在 GPU，CPU offload 关闭 |
| 每进程微批 / 梯度累积 | 2 / 4 |
| 全局批大小 | 4 × 2 × 4 = 32 个窗口 |
| 优化步数 | 20000，可通过 `MAX_STEPS` 调整 |
| 峰值学习率 / warmup | `1e-5` / 3% |
| 学习率衰减 | cosine 衰减到 0 |
| Adam β1 / β2 / ε | 0.9 / 0.95 / `1e-8` |
| weight decay / 全局梯度裁剪 | 0.1 / 1.0 |
| MoE 辅助损失系数 | 0.001 |
| 窗口 / 历史预算 | 2048 / 512 token |
| attention / 线性 attention | PyTorch SDPA / Flash Linear Attention |
| 随机种子 / 数据种子 | 1205 / 1205 |
| DataLoader worker | 0 |
| 验证、生成、保存间隔 | 200 个优化步 |
| 检查点保留 | validation loss 最低的 2 个，加最新完整检查点，重合去重，最多 3 个 |

默认 600 步 warmup 后进入 cosine 衰减。20000 步读取约 640000 个窗口，按本次拼接缓存 133324 个训练窗口计约为 4.80 轮。步数、峰值学习率和 warmup 分别由 `MAX_STEPS`、`LEARNING_RATE`、`WARMUP_RATIO` 控制。四类损失权重通过 `--loss-weights` 传入，依次对应目标文本、发言开始、发言结束和片结束。[训练循环](../src/train/parallel_trainer.py) · [优化器](../src/train/parallel_state.py)

### 设备布局与数据并行

自动按参数量选择 decoder 边界。当前模型在第 8 层后切分，默认四个进程各占两张卡，依次执行输入 embedding、前 8 层、后 32 层、最终混合层和输出头。两段参数量分别为 27,809,098,368 和 27,708,967,424。每个阶段分别建立 NCCL 通信组，两张卡之间顺序执行，当前没有流水调度。`GPUS_PER_PROCESS=1` 可使用八个单卡进程，两段均放在该进程的同一张卡上。

FSDP2 在数据并行副本间分片参数和梯度，默认四份副本，每个模块前向及反向后重新分片。两个阶段各有独立 FSDP 根模块。参数从 safetensors 按本地行分片加载，加载时无需在单卡上构造完整模型。模型和梯度驻留 GPU，默认 FP32 AdamW 状态全部驻留 GPU，设置状态预算后才会将其余状态放在 CPU。[并行实现](../src/train/parallel.py)

PLE 包含 20,480,458,752 个参数。沿用原检查点的 128 个 embedding 分块，每块单独 FSDP 包装，单次聚合约 0.30 GiB。embedding 的整数索引输入无法触发常规输入梯度钩子，因此分块前向额外接入数值贡献为零的可微依赖，让反向及时释放完整分块。CPU 数值测试及八卡梯度对照测试验证该处理的数值语义。

普通 decoder 层启用非重入激活检查点。PLE 所在层关闭整层重算，分块按需聚合。显式反向预取设为模块自身，限制相邻模块参数同时驻留。每个微批归约梯度后，累积保留本地分片。优化器以固定大小分块更新 GPU 上的 FP32 主权重和矩状态，再写回 BF16 参数。当前默认关闭 CPU offload，以减少主机与设备之间的状态搬运。

### 加速依赖

训练 venv 安装 `flash-linear-attention==0.6.1`、`fla-core==0.6.1` 和 `causal-conv1d==1.7.0`。FLA 为 gated delta rule 提供 Triton 内核，causal-conv1d 为线性 attention 提供 CUDA 卷积。固定版本记录在根目录 requirements。causal-conv1d 需在安装好 PyTorch 后构建，项目缓存内已保存本机编译 wheel。[依赖清单](../requirements.txt)

```bash
source scripts/project_env.sh
src/train/.venv/bin/python -m pip install flash-linear-attention==0.6.1 fla-core==0.6.1 causal-conv1d==1.7.0 --no-build-isolation
```

训练环境已覆盖安装 Triton 3.9.0，以满足 FLA 对 Hopper 的版本建议。版本单独固定在 requirements-triton.txt，基础依赖安装后使用 --no-deps 安装该文件。Torch 2.14.0 的元数据要求 triton~=3.8.0，pip check 因而会报告此覆盖产生的约束冲突。[覆盖依赖](../requirements-triton.txt)

## 数据划分与复现

编码器先按原始对话 ID 收集合格对话，检查全局重复 ID，再排序并用种子 1205 打乱。验证对话数为 `max(1, ceil(N × 0.02))`，其余进入训练。同一对话展开的全部目标说话人继承同一集合。

这一规则保证原始对话 ID 层面的隔离。不同 ID 间相似文本、重复录音或同一人物仍取决于上游去重结果。数据按全体合格对话随机划分，来源和角色占比由随机结果决定。

`split_manifest.json` 保存源文件内容 SHA-256、训练与验证 ID、种子、模型绝对路径、长度和序列化版本。重复执行时先比较 manifest，再复用已有编码目录。源数据变化需要新的编码目录。分词器文件内容和序列化器源码版本由实验运行者与模型文件一同维护，当前 manifest 记录模型路径。[编码与划分](../src/train/trainer.py)

## 验证、保存与恢复

每 200 步遍历完整验证缓存，以有效监督 token 数归一化，计算四类 CE、准确率、发言及静默指标、MoE 负载。每进程默认一次验证 2 个窗口，四进程时全局每次覆盖 8 个窗口，末批不足时补齐同步前向，补齐行的 labels 全部为 -100，统计中权重为零。批内逐样本重算 MoE 辅助损失，再按有效监督 token 数加权，保持原先逐窗口验证的定义。可通过 --eval-batch-size 1 执行单窗口数值对照。真实 BF16 大模型的批形状会影响验证数值，跨实验比较时保持该参数一致。

验证生成默认固定抽取三个发言片和一个静默片，以四个均匀分布的窗口为搜索起点。每个窗口优先选择前缀至少有 512 token 的监督位置，再选择最接近上下文长度一半的位置。短窗口优先后半段。参考片必须完整落在生成预算内，前缀为整个生成预算预留空间。若目标类别缺失则向后搜索其他窗口，整个集合缺失该类别时使用可用类别。关闭生成或完全没有合格位置时样本数为零。

所有候选位置由真实标签确定，同一缓存及配置下选择固定，生成失败案例照常保存。greedy 解码最多 64 token，遇到首个 CHUNK_END 停止。各副本执行相同调用，由 rank 0 广播下一 token。结果写入 validation_inference/，含 window_index、start_position、scenario、context_tokens、完整前缀和参考、生成 token。发言案例生成静默将直接暴露为漏发言。单片抽样用于检查决策与片内输出，跨片复读仍由逐片评估测量。

文本指标进一步拆为 text_first 和 text_continuation，分别统计紧接 ASSISTANT_BEGIN 的首文本 token、其余监督文本的 token 数、平均 CE 和准确率。两组加权后还原原 text 指标，用于区分片段起始预测与片内续写。分类只影响诊断统计，训练目标仍按四类权重计算。

检查点位于 `checkpoints/checkpoint-步数/`。每个进程保存本地参数、FP32 优化器状态、优化步数和随机状态到 `rank-N.pt`，全部 rank 文件完成后原子写入 `_COMPLETE.json`。该标记记录数据摘要、模型配置摘要、并行边界、优化配置、训练游标与最佳 loss。CPU offload 状态会以 CPU tensor 保存，恢复时按当前预算重新放置。恢复通过 `--resume-from-checkpoint`，校验模型、数据、拓扑和优化设置。恢复要求沿用原始目标步数，调度器由保存步数重建。

数据游标包含 epoch 和 epoch 内已消费微批数，使用固定种子的 DistributedSampler 重建顺序。完成检查点可在中断后复用。训练目录保留两个 validation loss 最低的完整检查点，并额外保留最新完整检查点，重合时去重。首个 epoch 完成前禁止早停，期间照常更新验证指标和 patience 计数。MAX_STEPS 和显式 --stop-after-steps 小于一轮所需优化步数时均自动提高到一轮，学习率调度使用提高后的 MAX_STEPS。恢复时使用仍保留的任意完整检查点。最后一步及 `--stop-after-steps` 指定的检查步也保存状态。训练结束加载最佳参数，写入 `best_checkpoint.json`。

保存包含全量 FP32 主权重和 Adam 矩。当前 4 进程双卡布局下，每个完整检查点仍包含 4 份 rank 分片，文件写入期间需要预留临时文件空间。CPU 仅用于文件 I/O 和恢复过程，不参与默认优化器状态 offload。[检查点实现](../src/train/parallel_state.py)

## 导出与逐片生成评估

原生训练检查点通过 `scripts/export_duplex.sh` 导出为 Hugging Face safetensors。导出逐参数合并当前 world size 份 rank 分片，恢复原层编号和 PLE 分块名，文本权重写入新文件，视觉权重及分词器通过项目内原检查点的符号链接复用。导出目录依赖原检查点路径可访问。随后可交给已有独立评估和网页推理脚本。[运行指南](../scripts/README.md)

逐片评估沿用训练验证 ID，后续历史使用模型自己的生成结果。输出包括按场景分组的精确率、召回率、静默决策及生成时延。在线文本输入协议见推理指南。[逐片评估](../src/train/streaming.py) · [推理指南](inference.md)

## 实测范围

原生两阶段模型的 CPU embedding 数值及 AdamW 对照测试通过。八卡小模型测试已完成前向、全局 token 归一化梯度对照、优化器更新、检查点保存及恢复，恢复后 logits 完全一致。真实模型在 8 卡、8 进程、每进程 micro-batch 4、累积 4、每卡 56 GiB 优化器状态预算下，完成前向、反向、优化更新、8 条验证、完整 checkpoint 保存及跨进程恢复。恢复后的 step 2 使用 `5e-6` 学习率，梯度范数为 64.55，验证 loss 从 2.8394 降至 2.6259；checkpoint 对比确认优化器步数、FP32 主权重、BF16 参数及 Adam 一阶矩均有更新。step 1 与恢复后 step 2 峰值显存分别约 81.93 和 116.13 GiB/卡，用时约 250 和 293 秒。29 项训练回归测试、Black 检查和 `py_compile` 检查通过。完整训练收敛与长期运行稳定性尚未由短 smoke test 覆盖。[开发进度](development-status.md)

### 加速依赖与卷积适用范围

训练环境固定安装 Flash Linear Attention 0.6.1、fla-core 0.6.1 和 causal-conv1d 1.7.0，版本维护在根目录 requirements.txt。FLA 为 gated delta rule 提供 GPU 内核。causal-conv1d 支持 dilation=1，PLE 的 ngram 卷积使用更大的 dilation，因此该调用会输出回退提示并使用 Transformers 自带实现。该提示可以在加速包已正确安装的情况下出现。

Triton 3.9.0 的验证结果记录在开发进度，重新安装根目录基础依赖后需再应用覆盖文件。[开发进度](development-status.md)

## 训练进度与验证摘要

终端通过 tqdm 显示优化步数占 `max_steps` 的百分比。日志中的 `epoch` 从 1 开始编号，`epoch_percent` 为当前数据并行副本已消费微批数除以本轮 DataLoader 微批总数。该计数包含梯度累积跨轮和断点恢复的实际游标，梯度累积默认 4 次。

验证保留原始对话级 2% 划分，评估全部验证窗口。文本 loss、片首文本 loss 与发言召回率单独展示。`decision_macro_f1` 为发言和静默 F1 的平均值，`decision_balanced_accuracy` 为两类召回率的平均值，两类采用相同权重。checkpoint 选择和早停仍使用原 `eval_loss`，本次没有更换选择指标。


## 训练加速开关

GPU 上的 FP32 AdamW 默认使用融合算子，主权重和矩的精度、衰减规则与 checkpoint 字段保持原样。梯度范数和裁剪使用 foreach 算子，保留跨所有 rank 的全局范数。首步及每 10 步收集完整训练诊断，每个优化步仍输出 loss、学习率、梯度范数和进度。验证始终收集完整指标。日志另列 validation_seconds、generation_seconds 和 checkpoint_seconds，便于区分训练和周期操作开销。

长度分组默认关闭，显式启用 --group-by-length 可减少 padding。该选项改变样本访问顺序，进入恢复配置检查，应单独开始实验。其余加速选项允许在相同拓扑的旧 checkpoint 上使用。实现对照、测试及性能测量范围见[训练加速对照](training-acceleration.md)。

## 跨话题静默增强

默认启动脚本启用非 roleplay 拼接，组数比例接近 1∶1∶1，成员间新增 10～30 个空 chunk。原始训练验证划分和独立验证编码保持不变。新增拼接验证损失用于监控，原 validation loss 仍用于早停和 checkpoint 排序。边界保护分窗、监督守恒、固定随机计划、独立运行和自由生成评估见[完整设计](conversation-concatenation.md)。
