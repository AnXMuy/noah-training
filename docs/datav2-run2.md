# datav2_run2 双节点训练

当前启动脚本默认单机八卡，4 个双卡进程、微批 2、累积 4，全局 batch 32。直接运行 `bash scripts/train_duplex.sh` 即可。下面双节点相关说明仅在显式设置 `NODE_COUNT=2` 时适用。切换布局后不恢复原双节点检查点。

本版使用 `data/datav2_1219/standard/` 的五个 JSONL，大类各 24,000 条，共 120,000 条。默认从 `checkpoints/qwen4_35b_a3b_modified/` 开始新训练，运行目录为 `runs/datav2_run2/`。已有 run1、旧数据和旧缓存保持原样。本次准备工作没有启动正式训练。

## 数据构造

来源为 `/data/xiezhifei/interactive_LLM/data/1218`。先按原始 ID 去掉 v1 与 v2 完全相同的重叠记录，同 ID 内容不同会报错。agentic 去重后 11,977 条、collaboration 去重后 11,950 条，按小类比例扩到 24,000 条。每个小类对全部原始记录进行等次数复制，余数用固定随机种子无放回补齐，因此同小类每条原始记录的出现次数最多相差一次。其余三类按小类比例无放回抽样，roleplay 的原始 24,000 条全部保留。

小类配额按最大余数法分配，与理论比例的误差小于一条。复制记录有独立 ID、replication 来源和共同的 split_group_id。训练与验证按原始对话组划分，同组副本始终在同一分区。每个 JSONL 独立划出约 2% 原始对话组作为验证，因此复制后各文件的验证记录数可能略有不同。

roleplay 保留原 prompt 和 description。其他四类统一普通用户与自然 AI 助理，原身份保存在 identity_normalization 中。保留源时间片、完整文本与训练资格，不额外写入话轮间短等待。缺失的人物词量统计按 Unicode 文本单位估算，方法写入 words_count_method，缺失的片参与率按全部时间片计算。源 annotation_version 字符串保存在 balance_provenance 中，输出采用整数版本 1。

数据根目录的 manifest.json 保存实际配额和输出 SHA256，source_audit.json 保存全部输入文件摘要。源数据目录只读。

```bash
source scripts/project_env.sh
src/train/.venv/bin/python -m src.data_processing.balanced_dataset \
  --source /data/xiezhifei/interactive_LLM/data/1218 \
  --output data/datav2_1219 \
  --target-per-category 24000 --seed 1205 --workers 5
```

目标目录已存在时转换器报错，避免覆盖已有数据。

## 训练取样与拼接

默认启用 BALANCE_SOURCES=1，每个编码窗口携带来源 JSONL 的 source_id。采样器以窗口为取样单位，在全体进程间轮流抽取五个来源，每个来源内部随机打乱。全局 batch 64 中每类有 12 或 13 个窗口，连续五个优化步各类恰好各 64 个窗口。单个 rank 的每个微批不单独要求五类平衡。

一个 epoch 以窗口最多的来源为基准，将各来源补齐到同一取样数，并对齐完整梯度累积周期与五类周期。因此一个 epoch 覆盖所有训练窗口，较短来源会循环采样。五类的原始对话数相等，编码后由于长度不同，各类窗口数会不同。均衡窗口采样会提高窗口较少来源的重复率，实际计数应结合 encoding_verification.json 查看。

非 roleplay 在同一个 JSONL 内、相同身份定义下按 1、2、3 条组数接近 1∶1∶1 拼接，每个边界独立均匀随机加入 50～100 个空 chunk，包含两个端点。同一原始对话的副本不放在同一个组合中。roleplay 始终独立。可以设 CONCATENATE_CONVERSATIONS=0 关闭拼接，或设 BALANCE_SOURCES=0 恢复普通窗口随机采样，两种配置使用隔离缓存。

至少完整训练一个 epoch 才允许早停，步数上限过小会提升到完整 epoch 所需步数。每次执行 validation 都保存可排名的完整 checkpoint，即使保存周期与验证周期不同。按照完整 validation loss 永久保留最低两份和最新一份完整 checkpoint，三者重合时只保留对应目录。恢复验证只报告指标，不参与排名。均衡采样只作用于训练，普通 validation 仍遍历完整验证窗口，不做循环补样，损失计算方式保持原样。

## 双节点启动条件

默认 NODE_COUNT=2，每台机器 8 张 GPU，每个进程占 2 张 GPU，每台 4 个进程，共 8 个训练进程。micro batch 为 2，梯度累积为 4，有效 global batch 为 `8 × 2 × 4 = 64`。

训练默认使用 hybrid HSDP。参数在本机四个训练进程之间分片，同一分片在另一节点保留一份副本。前向参数收集和反向 reduce-scatter 留在节点内，梯度累积期间只做节点内 reduce-scatter，累积末尾再同步节点副本梯度。这样保留每节点 8 张卡的参数切分粒度，同时减少跨节点通信。`run_config.json` 会记录策略和实际分片组大小。可以在启动命令末尾传 `--sharding-strategy full` 回退为跨全部进程分片。切换分片拓扑后不能从拓扑不一致的检查点恢复。

两台机器需要访问一致的项目代码、独立训练 venv、模型和编码缓存，并共同读写同一个运行目录。现有 checkpoint 将各 rank 分片保存在同一目录，完整标记由 rank0 发布，因此运行目录需要共享存储。启动前会检查运行目录互相可见，并比较代码、训练参数、split manifest、模型 config、PyTorch 与 Python 版本。该检查不校验完整大模型权重字节。模型路径和编码路径应在两台机器上一致。

MASTER_ADDR 填 node0 对 node1 可达的地址，MASTER_PORT 默认 29521。SSH 入口地址和训练网络地址可能不同。若机器有多块网卡，通过 GLOO_SOCKET_IFNAME 和 NCCL_SOCKET_IFNAME 指定实际通信网卡，两边配置一致。需要网络允许 rendezvous 和分布式通信。

此前连接 `ssh -p 31245 xzf@47.117.143.162` 超时，尚未核实远端共享挂载、环境、GPU 与跨节点通信。当前不能视为物理双节点 16 卡验收通过。

先在 node0 只准备缓存，下面命令不会启动训练。

```bash
NODE_COUNT=1 PREPARE_ONLY=1 bash scripts/train_duplex.sh
```

准备完成后，在 node0 启动。

```bash
MASTER_ADDR=<node0-reachable-address> NODE_COUNT=2 NODE_RANK=0 \
  bash scripts/train_duplex.sh
```

在远端对应共享项目目录启动 node1。

```bash
MASTER_ADDR=<same-node0-address> NODE_COUNT=2 NODE_RANK=1 \
  bash scripts/train_duplex.sh
```

node0 会准备或复用 s50_100 缓存，node1 等待共享缓存完成。两端日志分别在 `runs/datav2_run2/node-0/train.log` 和 `node-1/train.log`，编码日志在根目录 prepare.log。显式设置 NODE_COUNT=1 可使用本机八卡，有效 global batch 为 32。

默认不自动恢复旧 checkpoint，变更静默范围后应开始新训练。旧缓存和检查点保持原样。下一次编码会生成 s50_100 缓存，历史 s10_30 的窗口数与每轮步数不能直接用于当前配置。

## 验证与回退

新增测试覆盖五源均衡、多 rank 分配、每 epoch 全覆盖、确定性恢复、来源内拼接、roleplay 独立、复制分组隔离和转换保真。分布式检查覆盖共享目录成功、非共享目录拒绝和跨 rank 配置不一致拒绝。

```bash
source scripts/project_env.sh
CUDA_VISIBLE_DEVICES='' src/train/.venv/bin/python -m unittest \
  src.train.test_sampling src.data_processing.test_balanced_dataset
src/train/.venv/bin/python -m torch.distributed.run --standalone \
  --nproc_per_node 8 --module src.train.test_distributed
bash -n scripts/train_duplex.sh
```

新缓存后缀为 `_prompt_v4_balanced_v1_concat_v2_s50_100`。切回旧数据时应显式设置 TRAINING_DATA、MODEL_NAME 和 BALANCE_SOURCES，避免把新运行配置误用到旧缓存。不要在训练中修改源数据、代码和缓存。

## 历史 10～30 片、双节点配置的全量编码结果

训练 117,599 条标准记录编码为 248,823 个窗口，独立验证 2,401 条、5,181 个窗口，额外恢复验证为 4,400 个窗口。训练非 roleplay 组合的 1、2、3 条组数分别为 15,679、15,680、15,680，47,040 个静默边界全部保留到后续监督回复。roleplay 的 23,520 条训练记录独立编码为 31,986 个窗口。

| 来源 | 原始训练窗口 | 每 epoch 实际抽取窗口 |
| --- | --- | --- |
| agentic.jsonl | 75,217 | 75,264 |
| chitchat.jsonl | 29,304 | 75,264 |
| collaboration.jsonl | 71,109 | 75,264 |
| knowledge.jsonl | 41,207 | 75,264 |
| roleplay.jsonl | 31,986 | 75,264 |

本次 16 卡配置下每 epoch 共 376,320 个窗口、5,880 个优化步，各类恰好 75,264 个窗口，已实测采样器覆盖全部 248,823 个训练窗口。较短来源需要重复，因此实际 epoch 的抽取窗口数高于编码缓存行数。首轮完成以前不会因 validation loss 不改善而早停。

本次训练、转换和加载器共 102 项回归，其中 98 项通过，4 项专用 GPU 或分布式入口在普通单测中跳过。独立八进程 Gloo 预检通过，本机八卡四个双卡进程的小模型已完成数值对照及新缓存的训练、验证与保存加载检查。相关日志保存在 .cache/datav2_1219/。

为排查 datav2_run2 16 卡训练显存偏低、单步时间异常增加，已停止本机训练进程。检查发现训练原先将每个 FSDP 单元在 8 个双节点进程上完整分片，导致大量参数收集和梯度同步跨节点。默认拓扑现改为节点内分片、节点间复制，并将累积期的跨副本 all-reduce 延后到最后一个微批。四个双卡进程在本机模拟两副本、每副本两分片，通过前向与参考梯度对照、优化器更新、检查点保存恢复、验证缓存和真实编码缓存两步累积训练。CPU 回归 30 项通过，3 项按环境跳过，另验证混合拓扑检查点导出的副本一致性检查。Black、编译、Shell 语法和风格扫描通过。该模拟验证了数值与执行链路，未测量真实模型显存、生产步速或物理双节点网络性能。此前远端 SSH 连通超时，远端进程退出状态无法直接核实。正式训练没有自动重启。

补充八卡八个单卡进程测试也已通过，使用同一真实编码缓存完成 global batch 64 的两次更新、验证和 checkpoint 流程。该测试覆盖八个数据并行 rank，本机四个双卡进程测试覆盖双 GPU 阶段。两种本地布局均通过，物理双节点 16 卡仍待远端连通后验证。
