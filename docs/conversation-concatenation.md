# 跨话题静默拼接训练

## 目标与范围

训练时让模型经历一段完整对话、长静默、下一段新话题，学习在重新收到输入后恢复发言。此增强作用于标准数据的训练编码，原始 JSONL 保持原样。已有数据中的短等待仍保留。

仅非 roleplay 参与拼接。roleplay 始终独立编码。按人物编号、身份 prompt 和 trained 标记建立兼容桶，默认仅在同一个来源 JSONL 内随机配对，关闭来源均衡时允许跨文件配对。不同身份、训练方向及不同分区之间不会拼接。同一 split_group_id 的副本不能出现在同一组合中，已有数据复制权重保留。

## 分组与静默

1、2、3 条原对话组成的组数接近 1∶1∶1。每六条可分成一个单条组、一个双条组、一个三条组。桶内余数全部保留，副本无法避开自身来源时保留为单条，报告实际比例。比例按组合数量统计。原始对话数、窗口数和 token 数的占比会不同。

相邻成员之间独立均匀抽取 50～100 个全员空 chunk，包含两个端点。三条组合有两段独立抽样的间隔。原对话已有的头尾静默不删除，因此实际连续静默可能超过 100 个 chunk。

组合共享身份前缀，保持连续因果注意力，跨话题位置不增加重置标记。插入空片沿用现有 CHUNK_BEGIN、CHUNK_END 序列，只监督 CHUNK_END。四类损失权重保持 1、1、1、1，先通过评估观察变化。

分组、顺序和间隔受 seed 控制，并持久化到编码缓存。首版固定增强结果，各 epoch 使用相同组合。每条原对话在所属分区的计划中恰好出现一次。

## 分窗与监督

仍按完整 chunk 分窗，最大 2048 token，默认重叠历史预算 512 token。重复历史的标签全部为 -100。编码逐组检查非 mask 标签序列与原成员加插入静默的标签序列完全一致，发现丢失、重复或顺序变化即失败。

若“插入静默开始至下一成员首个目标发言 chunk”的完整范围能放入窗口，分窗优先保证它一起出现。空间不足时会提前结束前一个窗口，并在需要时放弃该边界窗口的重叠历史。范围本身超过容量时继续完整分窗，不截断原数据，报告未覆盖边界数。覆盖只说明静默到首个回复片的上下文连续性，不要求完整回答全部进入一个窗口。

## 缓存与验证

先按原 split_group_id 划分训练及验证，再各自建立组合，原验证集保持独立对话编码。新增 validation_recovery 专供拼接场景评估，包含验证分区中的非 roleplay 单条、双条和三条组合，不参与训练。

- split_manifest.json 保存源文件摘要、分区、参数与计划摘要。
- concatenation_plan.json 保存成员、源文件字节位置及各间隔长度。
- concatenation_report.json 汇总组数、标签数、额外静默监督数及边界覆盖。
- verification_report.json 保存本次全量核验结果。

默认启动脚本开启拼接，使用独立缓存 `runs/datav2_1219_window_2048_overlap_512_prompt_v4_balanced_v1_concat_v2_s50_100/` 和运行目录 `runs/datav2_run2/`。双节点 16 卡、8 个双卡进程，微批 2、累积 4，全局 batch 64。已有缓存、runs/datav2_run1 和 checkpoints/datav2_run1 保持原样。默认起始权重仍为 checkpoints/qwen4_35b_a3b_modified，导出的 datav2_run1 没有被自动设为起点。

```bash
MASTER_ADDR=<node0-reachable-address> NODE_RANK=0 bash scripts/train_duplex.sh
```

另一台机器使用同一个 MASTER_ADDR 和 NODE_RANK=1 启动，完整命令见 [datav2_run2 运行指南](datav2-run2.md)。

通过 CONCATENATE_CONVERSATIONS=0 关闭增强，默认使用原独立编码缓存与 runs/datav2_run2_independent。SILENCE_MIN、SILENCE_MAX 控制间隔，修改后默认缓存名同步变化。MODEL_NAME、RUN_DIR、ENCODED_DATA 可单独覆盖。变更输入或设置时需独立缓存，已有不兼容 manifest 会明确报错。

```bash
CONCATENATE_CONVERSATIONS=0 bash scripts/train_duplex.sh
SILENCE_MIN=50 SILENCE_MAX=100 MODEL_NAME=datav2_concat_trial bash scripts/train_duplex.sh
```

不要用新编码缓存恢复旧运行的优化器状态。若从已有训练权重继续微调，可以将导出权重作为 TRAINING_MODEL，并使用新的 RUN_DIR。检查点规则沿用至少训练一轮、保留原 validation loss 最低两份及最新一份。原 validation loss 仍决定早停和最佳检查点。

## 效果观察与回退

训练验证增加 recovery_ 前缀的 teacher-forcing 指标，默认取拼接验证缓存前 64 个窗口，使用 --recovery-validation-limit 调整，0 关闭。这些窗口包含不同位置的监督，适合观察拼接分布的损失与发言判断，不能直接当作长静默后的自由生成恢复率。

独立评估器使用模型自身生成的滚动历史，默认测试 0、10、20、30、60、120、300 个空片。保存逐片输入输出、结构合法性、静默段误发言、提前回复、恢复率及延迟。评估器从相同验证计划顺序取样，比较模型时保持全部参数一致，使用不同输出目录。默认只取 8 个案例，正式判断需扩大样本并人工查看回答相关性。

```bash
source scripts/project_env.sh
CUDA_VISIBLE_DEVICES=0 src/train/.venv/bin/python -m src.train.evaluate_recovery \
  --model checkpoints/datav2_run1 \
  --base-model checkpoints/qwen4_35b_a3b_modified \
  --encoded-data runs/datav2_1218_window_2048_overlap_512_prompt_v4_rep3_concat_v1_s10_30 \
  --output runs/recovery_datav2_baseline
```

恢复率要求下一话题的首个合法非空发言落在参考首回复位置至其后 16 个 chunk 内，提前回复单独记录且该例不计恢复成功。当前训练范围为 50～100 片，120 与 300 片属于更长静默的外推评估。该指标没有自动评判回答的语义质量。评估器使用现有单卡推理加载器，需要选择空闲且显存足够的 GPU。

建议同一起始权重、相同优化参数各训练一个独立编码对照与拼接实验，至少完成一轮，再在同一批案例上比较。重点检查训练范围内恢复率、长间隔外推、静默误发言、正常聊天和 roleplay 的质量。若恢复率改善同时误发言或原验证指标明显退化，应保留原模型并调整下一次独立实验。功能测试和边界覆盖无法保证训练后的行为改善。

## 历史 10～30 片版本全量核验

训练分区包含 80287 条原记录，其中 roleplay 23519 条，非 roleplay 56768 条。非 roleplay 的单条、双条、三条组分别为 9461、9462、9461，共 28384 个跨话题边界，均实现插入静默到下一成员首个监督发言片的同窗覆盖。训练缓存有 133324 个窗口，独立验证 2906 个窗口，拼接验证 2137 个窗口。

源文件 SHA-256 与原缓存一致，训练验证 ID 保持原样。原独立验证全部 token 与标签完全一致，原 roleplay 的 32491 个窗口通过完整输入与标签哈希逐一匹配。新增静默监督 567350 个 token。重新编码时，一条原有泰文片段的 token 切分与旧缓存不同，原 3 个文本 token 变为 4 个，解码文本完全相同且与当前分词器的直接编码一致。因此训练监督数相对旧缓存增加 567351，其中 1 个来自该等价分词差异。具体记录和 token 序列已写入 verification_report.json。

全量编码及回归测试检验训练数据与程序正确性。四 GPU 分布式短测使用小型 Qwen4 和真实窗口映射到小词表，覆盖优化更新、验证、保存和恢复，不能替代完整规模训练的显存测试或训练后行为评估。本次没有启动正式长训练，也没有生成增强训练后的效果结论。
