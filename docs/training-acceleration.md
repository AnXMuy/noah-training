# 训练加速对照与验证

本次于 2026-12-18 对照仓库内 ms-swift 4.7.0.dev0 与当前安装的 Transformers、PyTorch 实现，修改原生 FSDP2 训练链路。原训练由用户主动停止，本次没有恢复原任务，也没有覆盖 `runs/distilledQA_1218/`。

## 保持不变的训练定义

- 按对话 ID 划分训练与验证，验证比例 2%，seed 1205。当前缓存含 165,551 条训练对话、3,379 条验证对话，分别展开为 291,960 和 5,927 个窗口。
- 完整提示词、历史和输入仍进入 decoder。四类标签、`-100` mask、重叠窗口历史 mask、四类损失权重、全局监督 token 分母及 MoE 辅助系数均保持原定义。
- 默认四进程各占两张 GPU，micro-batch 2、累积 4、全局 batch 32。默认每 200 步完整验证、生成和保存，早停与 checkpoint 保留仍依据 eval_loss。
- AdamW 的 FP32 主权重和两个矩、β1=0.9、β2=0.95、ε=1e-8、衰减规则及 checkpoint 字段保持原样。融合算子会产生正常浮点舍入差异。

## ms-swift 对照与采用情况

| 上游实现 | 当前处理 |
| --- | --- |
| `swift/trainers/mixin.py` 的 `prepare_logits_to_keep` | 使用当前模型支持的二维 bool mask，在 lm_head 前选取有效因果监督对应的隐藏状态。保留完整 labels，供片首文本、决策和历史指标使用 |
| `swift/trainers/utils.py` 的 `per_token_loss_func` | 先选取有效监督行，再转 FP32 计算 CE，避免在被忽略位置创建词表大小的 FP32 中间结果 |
| `swift/trainers/mixin.py` 的 foreach 梯度范数 | 按设备及 dtype 分组使用 foreach norm 和乘法，保留跨 rank 的全局范数归约 |
| logging 配置 | 首步和每 10 步计算完整训练诊断，每个优化步继续计算并输出真实 loss、学习率、梯度范数和进度。验证始终计算全部指标 |
| PyTorch 融合优化器思路 | GPU resident 状态使用 fused AdamW，融合路径每块最多 16,777,216 元素，FP32 梯度临时量为 64 MiB，减少原 1,048,576 元素分块的内核启动次数。CPU offload 保留原分块算法 |
| `group_by_length` | 直接复用 Transformers 的分布式长度分组 sampler，通过 `--group-by-length` 显式启用，默认关闭以保持原采样顺序与恢复游标 |
| evaluation batch size | 默认每 rank 验证 2 个窗口，减少前向调用次数。逐样本计算原 MoE 辅助损失，再按监督 token 数加权，避免批内聚合改变验证目标 |
| packing / padding-free | 暂未接入。该模型同时含线性注意力、PLE ngram 和完整注意力，需要证明跨窗口状态隔离后才能拼接独立样本 |
| Liger / fused linear CE | 暂未替换。需要额外适配四类逐 token 权重、完整任务指标、跨设备 FSDP2 输出头及空监督 rank |
| MoE grouped GEMM | 当前 Transformers 已有 grouped_mm 路径，本次没有重复添加开关，也没有宣称当前模型仍逐专家 eager 执行 |
| Megatron 专家并行、张量并行、流水并行 | 属于另一套执行与 checkpoint 体系，本次保留当前原生检查点恢复能力 |

本机 causal-conv1d 1.7.0 可以正常导入。PLE 卷积的 dilation=3 超过该扩展支持范围，因此对应调用仍使用 Transformers 参考实现。FLA 和普通 dilation=1 的 CUDA 卷积与此分别处理。

## 使用与恢复

参数均可追加到 `bash scripts/train_duplex.sh`。

| 参数 | 默认值 |
| --- | --- |
| `--supervised-logits-only` | 开启 |
| `--fused-optimizer` | 开启 |
| `--metrics-steps` | 10 |
| `--eval-batch-size` | 2 |
| `--group-by-length` | 关闭 |

相同拓扑的旧 checkpoint 可使用新的投影、融合优化器、诊断频率和验证批大小。长度分组进入恢复配置检查，启用后应开始独立实验。改变进程数、每进程 GPU 数、micro-batch 或累积次数也需要遵循现有恢复配置限制。多节点启动接口保留，本次测试机器只有一个节点，未进行真实双节点 16 卡验证。

回退可选加速项可追加以下参数，梯度裁剪仍使用等价 foreach 实现。

```bash
--no-supervised-logits-only --no-fused-optimizer --metrics-steps 1 --eval-batch-size 1
```

训练 JSON 继续逐步输出 `seconds`。验证、生成和保存分别新增 `validation_seconds`、`generation_seconds` 和 `checkpoint_seconds`。训练 step 耗时包含整个累积窗口的前向、反向、裁剪、AdamW 和训练日志归约，周期验证、生成与保存另计。每份真实模型完整 checkpoint 约 723.73 GiB，I/O 耗时应与常规训练步分开统计。

## 性能测量方法

使用本机八张 L20X、真实模型 `checkpoints/qwen4_35b_a3b_modified` 和当前真实编码缓存。独立运行目录位于 `.cache/tmp/training-acceleration-*`，没有写入正式训练目录。

第一轮交替执行原实现、优化后完整指标、优化后关闭额外指标，各 4 次，首轮预热。固定全局 32 个窗口，每次执行真实 `1e-5` 参数更新。该轮验证实际更新链路。权重更新导致专家路由变化，三次计时的波动足以覆盖首版实现的耗时差异，因此没有据此声称单步已经提速。

后续计时固定输入及模型权重，优化器学习率设为 0，仍执行完整前向、反向、梯度裁剪、AdamW 状态计算和参数写回，排除不同专家路由带来的干扰。分别测试四个双卡进程与八个单卡进程，使用相同全局窗口和 batch 32。计时前后同步 GPU，首轮编译与状态初始化不计入稳态中位数。正确性中的非零学习率参数更新由第一轮真实模型及分布式数值测试覆盖。

长度分组对当前完整训练缓存的采样统计中，padding 占比从 13.72% 降到 0.44%，补齐 token 总数从 551,397,024 降到 477,871,078。该结果描述计算量变化，尚不能直接换算成整体训练加速比例。

## 可重复验证

从仓库根目录加载项目环境后运行。GPU 测试依次执行，避免性能测量与其他 GPU 任务竞争。

```bash
source scripts/project_env.sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 src/train/.venv/bin/python -m unittest \
    src.train.test_acceleration src.train.test_parallel src.train.test_duplex \
    src.train.test_console src.train.test_export_parallel src.dataloader.test_supervision \
    src.data_processing.test_aligned src.data_processing.test_silence \
    src.data_processing.test_chunkwise src.data_processing.test_waits src.infer.test_infer

OMP_NUM_THREADS=4 src/train/.venv/bin/python -m unittest \
    src.train.test_acceleration src.train.test_parallel

OMP_NUM_THREADS=4 src/train/.venv/bin/python -m torch.distributed.run \
    --nproc_per_node=4 --master_port=29674 --module src.train.test_parallel

GPUS_PER_PROCESS=1 OMP_NUM_THREADS=4 src/train/.venv/bin/python -m torch.distributed.run \
    --nproc_per_node=8 --master_port=29675 --module src.train.test_parallel

src/train/.venv/bin/python -m black --check \
    data_process/1204_zhifei/*.py src/dataloader/*.py src/dataloader/utils/*.py src/train/*.py
src/train/.venv/bin/python -m py_compile \
    data_process/1204_zhifei/*.py src/dataloader/*.py src/dataloader/utils/*.py src/train/*.py
bash -n scripts/train_duplex.sh scripts/project_env.sh
```

新增测试覆盖四类加权 CE、梯度和指标一致性，关闭诊断的损失一致性，空监督投影，预测位置左移，诊断间隔，长度分组可复现与跨 rank 去重，融合优化器跨分块和恢复后的状态，foreach 全局裁剪，以及验证尾批中整 rank 无有效样本时的损失与统计量。

分布式真实 Qwen 小模型测试包含线性注意力、完整注意力、PLE、FSDP2，比较 dense 参考前向和完整参数梯度，执行融合优化器更新、完整检查点保存与恢复，并比较 batch 1、batch 2 和 dense 回退验证损失。大型模型本次不重复保存约 724 GiB 的 checkpoint，其完整状态保存与恢复由小模型覆盖。长期收敛、长时间稳定性及跨节点通信性能仍需正式训练观察。

## 大模型批量验证的实测边界

真实 35B BF16 模型的 15 个固定验证窗口中，batch 1 两次均为 4.2837366520，batch 2 两次均为 4.3040542828，最大差值 0.0203176308，约 0.474%。逐样本 MoE 辅助项只相差约 1.73e-5，主要差异来自批形状相关的模型数值。该次严格数值检查未通过后，继续执行逐层定位，结果见下文。最终训练与验证 batch 均保持 2。小模型测试通过不能替代大模型边界验证。

## 固定权重的最终单步测速

最终 16M 分块实现，在 8 张 L20X、4 个双卡进程、micro-batch 2、累积 4、全局 batch 32 下，使用相同固定输入交替测量三种模式。每种模式预热一次，随后五次取中位数。学习率为 0，保留全部优化器状态计算与写回。三个模式每次的 loss 均为 4.160078048706055。

| 模式 | 完整优化步 | 前向与反向 | 梯度裁剪 | AdamW |
| --- | ---: | ---: | ---: | ---: |
| 原实现与完整指标 | 8.851869 s | 7.884572 s | 0.100663 s | 0.855896 s |
| 优化后与完整指标 | 8.523730 s | 8.264688 s | 0.066871 s | 0.191213 s |
| 优化后跳过额外诊断 | 8.511083 s | 8.253558 s | 0.066697 s | 0.191180 s |

完整指标下每步减少 0.328140 秒，耗时减少 3.71%。跳过额外诊断时减少 0.340786 秒，耗时减少 3.85%。AdamW 阶段约快 4.48 倍，整体收益受到模型前向与反向主导。选取投影后前向反向在该固定输入上的中位耗时略高，不能将局部算子加速直接等同于训练步提速。每列独立取中位数，不保证各分项之和等于总耗时中位数。

rank 0 输出侧 GPU 峰值分配显存由约 117.02 GiB 降至 112.67 GiB，减少约 4.35 GiB。输入侧约 113.13 GiB。峰值分配显存不等于 nvidia-smi 中的进程占用。

八个单卡进程、micro-batch 1 的独立实验，在相同全局 32 窗口下五次中位数为 6.905391 秒。该配置改变每进程微批大小，没有作为当前默认设置，用户要求的 micro-batch 2 保持不变。该实验后续的严格批量验证对照未通过，原因和处理单独记录，不能将整套实验标为全部通过。

固定权重基准日志为 .cache/tmp/training-acceleration-fixed.log，机器可读结果为 .cache/tmp/training-acceleration-fixed/benchmark.json。非零学习率真实更新与小模型完整梯度、优化器、保存恢复测试另行覆盖。以上单步均不包含周期验证、生成、完整 checkpoint 保存和首次编译，不代表长期收敛或跨节点吞吐。

## 多节点支持范围

启动器已有 NODE_COUNT、NODE_RANK、MASTER_ADDR、MASTER_PORT，并根据 LOCAL_RANK 绑定本节点设备，FSDP 与指标归约使用全局 rank。两节点各八卡、每进程两卡时共八个训练进程，micro-batch 2、累积 4 对应全局 batch 64。若需保持全局 batch 32，可将累积调整为 2，但恢复既有 checkpoint 必须符合原拓扑和累积配置。

各节点需能访问相同模型和已编码数据，并具备可互通的 NCCL 网络。首次编码应先单独完成，避免多个节点同时向同一新缓存目录写入。训练启动 Shell 会在各节点执行 prepare，已完成且配置一致的缓存可复用。共享训练目录下各节点 Shell 的 train.log 可能混合输出，可按节点重定向日志。当前实际验证范围为本机八卡，两节点十六卡的网络、共享存储和吞吐尚未实测。

## 验证 batch 差异的逐层定位与最终决定

四进程真实模型对照使用同一权重和输入，执行单样本、batch 2、重复 batch 2、batch 2 dense 投影。batch 2 重复运行一致，dense 与稀疏投影的逐 token CE 一致。四类 CE 与逐样本辅助项可以重建总 loss，偏差仅为统计舍入，监督 token 数完全相同。单样本与批量样本都未改变标签或文本。

进一步对四个样本捕获全部 40 层前 128 个有效 token 的输出与 router logits。四个 rank 最早出现差异的零基层号分别为 24、8、13、13，之前捕获的层输出完全一致。首次差异的最大绝对值分别为 0.0078125、0.0048828125、0.001953125、0.001953125，相对 RMS 分别约 6.59e-5、1.16e-3、1.20e-4、1.21e-4。随后出现 MoE Top-8 集合变化并逐层放大，例如 rank 0 在第 25 层约 0.78% 的捕获位置路由集合变化，第 26 层约 12.5%。

这些结果支持批形状相关 BF16 舍入经离散 MoE 路由放大的解释，没有发现投影优化、标签或损失汇总错误。没有将整个模型转为 FP32 重跑，因此不声称已经证明每个内核的数值误差上界。最初把严格跨 batch 等价作为默认开关门槛过于保守，完成定位后遵照用户要求，训练 micro-batch 与默认验证 batch 均保持 2。固定 batch 2 的验证结果可重复。更改验证 batch 后应重新建立可比的验证基线。

诊断记录保存在 .cache/tmp/validation-batch-diagnosis/ 和 .cache/tmp/validation-batch-layers/，真实模型 batch 2 验证与四 token 生成 smoke 均完成。长时间训练与收敛不属于此次短测覆盖范围。

## 最终补充回归与组件计时

默认验证 batch 恢复为 2 后，102 项 CPU 回归通过，其中 3 项 CUDA 跳过。单 GPU 可见环境的 20 项回归通过，较早的多 GPU 可见环境 47 项及四进程、八进程分布式测试另有日志保留。Black 与编译检查通过。

空闲 GPU 的组件测试中，248320 词表投影、CE、反向和指标从 3.658848 ms 降至 3.148800 ms，关闭额外诊断为 1.562176 ms，额外峰值显存从 1639.75 MiB 降至 834.48 MiB。8M 元素 AdamW 从 0.442320 ms 降至 0.124144 ms。此处均为组件耗时，整体单步收益仍以真实模型表为准。日志为 .cache/tmp/training-acceleration-final-components.log。临时基准源码归档至 .cache/tmp/training-acceleration-scripts/，任务结束后清空 script_tmp/ 中本次处理文件。

## 2026-12-19 验证专用加速

本次使用 datav2_run1 导出的 step 4000 权重、八张 GPU、四个双卡进程、每 rank batch 2 做只读对照。原完整验证包含 2906 个窗口，日志耗时 195.17 秒。profiling 显示一次前向触发 171 次 FSDP all-gather，参数反复收集占主要开销，此外存在逐样本辅助损失与专家诊断的重复 Top-k。

已加入以下优化。

- 验证时缓存部分 FSDP 叶模块的完整参数，连续 batch 复用。默认每 GPU 上限 16 GiB，按空闲显存和可回收分配器缓存自动缩减，并预留 8 GiB 工作空间。各 rank 对预算取最小值，确保模块选择一致。验证结束或抛出异常时释放完整参数，并恢复原来的逐前向分片设置。
- 验证 MoE 统计按设备批量计算，保持逐窗口辅助损失及监督 token 加权。专家诊断仍使用原始 logits Top-k，避免 BF16 softmax 并列值改变诊断。无监督尾批行不计入专家负载。
- 完整验证约每 10% 报告已完成批数与预计剩余时间。终端分别展示完整验证、恢复验证、生成、参数缓存和 checkpoint 保存耗时，验证事件不会推动训练步数。

验证集合、窗口顺序、batch 形状、损失定义、训练采样、早停和 checkpoint 排名保持原样。未开启验证长度排序或增大 batch，以保持 BF16 MoE 的计算形状及路由。

### 实测结果

在均匀抽取的固定 64 个窗口上，每模式预热后重复三次，单次覆盖全部 64 个窗口，各 GPU 同步计时。

| 模式 | rank 0 稳态中位耗时 |
| --- | --- |
| 原实现 | 4.306 秒 |
| 仅 MoE 统计优化 | 4.255 秒 |
| 统计优化及参数缓存 | 3.616 秒 |

四个 rank 的逐批 loss 和全部指标在上述对照中完全一致。每个双卡进程缓存 32 个模块，完整参数计量共 31.76 GiB。

完整 2906 窗口验证耗时 164.74 秒，相比原日志 195.17 秒缩短约 15.6%，约为原吞吐的 1.18 倍。新 validation loss 为 0.5565876140581056，原值为 0.5565876141429547，差异约 8.5e-11，其余全部共同指标完全一致。完整验证加 64 个恢复窗口合计 168.48 秒，本次屏蔽了生成调用。原运行生成约 5.57 秒、checkpoint I/O 约 186.21 秒，保存阶段耗时没有被本次优化覆盖。

对照报告保存在 `.cache/validation_speed/summary.json`，原 profiler 报告在其 `original/` 子目录。本次真实模型基准没有加载完整优化器状态，也没有启动正式训练。正式训练显存较少时缓存会自动缩减，实际加速可能低于只读对照；8 GiB 工作空间预留并非任意配置下无 OOM 的保证。可调小缓存或设为零。分布式小模型另验证带优化器的更新、缓存验证后继续更新、checkpoint 保存与恢复。

### 开关与回退

参数可追加到现有启动脚本。

| 参数 | 默认行为 |
| --- | --- |
| `--validation-cache-gib 16` | 每 GPU 完整参数缓存上限 16 GiB |
| `--validation-cache-gib 0` | 关闭验证参数缓存 |
| `--fast-validation-router` | 默认开启统计向量化 |
| `--no-fast-validation-router` | 使用原逐样本统计路径 |

已有同拓扑 checkpoint 可直接恢复，两项优化不进入训练恢复约束。完整 JSON 日志保留每阶段耗时，终端同步显示。修改仅在重新加载代码的进程中生效。

### 本次回归

训练和数据加载测试合计 90 项，87 项通过、3 项 GPU 专用测试在 CPU 环境跳过。四张 GPU 上的两个双卡进程另通过前向及梯度数值对照、批量验证、缓存中和释放后的 logits 逐位一致、checkpoint 保存与恢复，以及真实拼接缓存映射小词表后的两次训练更新。第二次更新发生在缓存验证和保存之后。

Black 检查项目 Python 文件通过，Python 编译与 Shell 语法检查通过。机械风格检查覆盖新增模块及修改差异，未引入新问题；旧 ms-swift 路径中已有的宽 try/finally 没有改动。

可在项目根目录复现回归。

```bash
source scripts/project_env.sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 src/train/.venv/bin/python -m unittest     src.train.test_duplex src.train.test_parallel src.train.test_export_parallel     src.train.test_acceleration src.train.test_concatenation src.train.test_console     src.train.test_validation src.dataloader.test_supervision src.dataloader.test_identities

CUDA_VISIBLE_DEVICES=0,1,4,5 GPUS_PER_PROCESS=2     CONCATENATION_TEST_CACHE=runs/datav2_1218_window_2048_overlap_512_prompt_v4_rep3_concat_v1_s10_30     OMP_NUM_THREADS=2 src/train/.venv/bin/python -m torch.distributed.run     --nproc_per_node 2 --master_port 29584 --module src.train.test_parallel
```
