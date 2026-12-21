# 训练目录

当前启动脚本默认单机八卡，4 个双卡进程、微批 2、累积 4，全局 batch 32。直接运行 `bash scripts/train_duplex.sh` 即可。下面双节点相关说明仅在显式设置 `NODE_COUNT=2` 时适用。切换布局后不恢复原双节点检查点。

本目录负责标准 JSONL 编码、多节点双卡进程训练、检查点恢复和推理导出。训练机制、损失函数及优化设置见训练设计，启动与续训命令见脚本说明。[训练设计](../../docs/training-design.md) · [运行指南](../../scripts/README.md) · [开发进度](../../docs/development-status.md)

- `snapshot.py` 保留供数据清理时捕获原始来源使用。训练启动不调用该模块，直接编码数据根目录下的 `standard/*.jsonl`。

- `train.py`、`trainer.py` 提供并行编码及持久缓存。按 split_group_id 分组划分 98% / 2%，缺省使用原始对话 ID，按目标说话人展开并按完整时间片分窗，保留已有标签。当前默认缓存带 `_prompt_v4_balanced_v1_concat_v2_s50_100` 后缀，隔离身份编码和跨话题静默拼接。

- `train_parallel.py` 提供原生训练 CLI。`parallel_trainer.py` 管理默认四个双卡进程的优化、验证、生成和恢复游标，并支持多节点扩展。

- `parallel.py` 构造两个 GPU 阶段，为每个进程建立独立 FSDP2 通信上下文，按检查点原始 128 个 PLE 分块包装 embedding。

- `parallel_state.py` 实现 GPU FP32 AdamW 主权重及矩、原子完成标记、训练状态恢复和按 validation loss 保留最低的两份检查点及最新完整检查点。

- `export_parallel.py` 合并原生检查点并恢复原始权重键，同时保留 Transformers 分片索引元数据，供现有推理脚本使用。

- `objective.py` 共享四类加权因果 CE、MoE 辅助项及指标，单独报告片段首文本和片内续写指标，并输出发言与静默等权的宏平均 F1 和 balanced accuracy。

- `streaming.py`、`evaluate.py` 使用模型自身历史执行逐片生成评估。

- `test_duplex.py`、`test_parallel.py` 验证编码、mask、损失、原生分片梯度和检查点。后者默认以四进程双卡布局执行八卡数值对照，也覆盖批量验证及单卡进程布局。

- `test_acceleration.py` 验证监督位置投影、关闭诊断、融合 AdamW、批量验证尾批、梯度裁剪和长度分组的一致性。

- `fsdp2.json` 及 `ms-swift/` 保留旧训练入口的配置和第三方框架。默认脚本调用原生 FSDP2 训练入口。

- `.venv/` 是独立训练环境。执行前加载 `scripts/project_env.sh`，缓存与临时文件写入项目 `.cache/`。

编码分片先原子发布数据和 `_COMPLETE.json`，再释放 Arrow 映射并清理临时缓存。共享文件系统返回目录非空或资源忙时，缓存清理会产生警告，已完成分片仍可复用。输入摘要一致且 train、validation 编码缓存完整时，启动会复用整个编码缓存。切换数据时将目标 JSONL 放在 `standard/`，原版改名保存，并指定新的 `ENCODED_DATA`。启动脚本本身不移动或复制数据。

每台默认 GPU 0～7、每进程绑定 2 张 GPU、每台 4 个进程。默认双节点共 8 个进程，每进程微批 2、累积 4，全局批大小 64。显式 NODE_COUNT=1 时为本机八卡、全局批大小 32。文本参数、梯度和 FP32 AdamW 状态均放在 GPU，默认关闭 CPU offload。默认 20000 步、每 200 步验证生成及保存，完成至少 1 个 epoch 后，连续 5 次 validation loss 没有改善时允许早停，并恢复最低 validation loss 对应的权重。训练目录保留 validation loss 最低的两份完整检查点及最新完整检查点，重合时去重，最多三份。MAX_STEPS 或显式 --stop-after-steps 小于一轮所需步数时自动提高至一轮。已有编码缓存可复用，训练从完整检查点恢复。

周期生成默认抽取三个有历史的发言片和一个静默片，记录具体监督位置。

`console.py` 显示 tqdm 总步数进度、当前 epoch 编号和完成百分比，并输出精简摘要。完整 JSON 输出由启动脚本写入运行目录日志。`test_console.py` 覆盖进度显示及恢复行为。


默认训练来源为 `data/datav2_1219/standard/`，五个大类各 24,000 条。复制记录按 split_group_id 隔离训练与验证。roleplay 保留身份且不拼接，其他类别统一用户与自然 AI 助理，在来源 JSONL 内拼接 1～3 条、边界插入 50～100 个空 chunk。数据目录原时间片保持不变。

默认运行名 `datav2_run2`，双节点 16 卡、8 个双卡进程，有效 global batch 64。起始权重仍为 `checkpoints/qwen4_35b_a3b_modified/`。`sampling_trainer.py` 按来源均衡取样窗口，保证完整 epoch 覆盖，较短来源循环补齐。`distributed_trainer.py` 验证共享运行目录、代码与配置一致性。默认参数、验证范围、启动与回退见 [datav2_run2 运行指南](../../docs/datav2-run2.md)。

`validation_trainer.py` 提供验证期间的 MoE 统计向量化和有界完整参数缓存，默认每 GPU 上限 16 GiB，并预留 8 GiB 工作空间。退出验证时恢复参数分片，完整验证范围、损失和 checkpoint 排名规则保持不变，支持 --validation-cache-gib 0 回退。实现与对照见 [训练加速](../../docs/training-acceleration.md)。
