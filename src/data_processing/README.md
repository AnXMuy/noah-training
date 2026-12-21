# 数据转换

本目录存放可复用的数据转换代码。转换结果遵循[统一训练数据格式](../../docs/training-data-format.md)。

`silence.py` 清理已有标准 JSONL 的连续全员空片，先删除全部结尾空片，再将保留的连续 n 个原始网格空片压缩为 `floor(log₂(n)) + 1` 条记录。压缩保留时间覆盖、原始网格编号和全部发言片，支持重复归一化。`time_len` 和 `audio_duration` 保留原始时长，`silence_processing.training_time_end` 记录清理后的训练终点。音频使用源文件绝对路径，音频内容保持原样。`test_silence.py` 覆盖压缩、结尾删除、重叠发言、幂等性和元数据保留。批处理入口见[执行脚本](../../scripts/README.md#蒸馏数据静默清理)。

`aligned.py` 将带词级时间戳的对齐数据转换为标准记录，并调用标注服务补充角色、质量和训练资格。分片、过滤和提示词沿用 `data_process/1204_zhifei` 的实现。

`test_aligned.py` 检查说话人映射补全、文本轨道编号和标注缓存复用。

当前输出版本为 v5，连续 n 个全员空片压缩为 floor(log₂(n)) + 1 条连续区间。prepare_aligned.sh 默认写入 data/dataset_aligned_1207/v5/。重新转换需要标注服务，新版本使用独立目录和编码缓存。

`chunkwise.py` 接入 Gemma 4 12B IT Duplex SFT，将多说话人轮次对话转换为 320 ms chunkwise 数据，再调用 Gemma 4 31B 标注服务补齐统一训练格式所需字段。输入要求每条记录包含稳定的 `id`、2～5 人的 `people`、按对话顺序排列的 `complete_content`（每项含 `people_id` 和 `text`）。可附加类别、语言、场景、主题、关键词、时长和说话人描述。

12B 模型输出 `<S1>`～`<S5>` 说话人标记、`<chunk>` 片段边界和 `<silence>N` 连续静默。转换器将其还原为 `chunkwised_content` 分轨记录，静默区间按 v5 规则压缩为 floor(log₂(n)) + 1 条连续记录，再交由 31B 服务生成 `ready`、角色描述、提示词、训练资格及质量标注，最终写入统一训练 JSONL。转换器不会把输入中的人物描述作为风格标签传给 12B 模型，标准记录中的说话人描述和提示词由 31B enrich 标注生成。生成中间文件保留在数据集目录的 `chunkwise/` 下，标准数据放在 `standard/`。

模型服务脚本 `scripts/serve_chunkwise.sh` 默认使用 GPU 0、1 做张量并行，显存利用率 0.95，上下文长度 25600，最大并发序列数 16。生成及标注分别使用 `scripts/generate_chunkwise.sh` 和 `scripts/enrich_chunkwise.sh`。两个处理步骤都支持 `--resume`，输出文件已存在时必须显式传入该参数。

generate 和 enrich 均默认使用 16 个线程并发调用模型 API，可通过 `--workers` 调整。主线程按完成顺序写入并刷新 JSONL，TQDM 显示成功落盘数、速度和预计剩余时间，续跑时计入已完成记录。单条请求重试耗尽后，继续处理其余记录，并将失败 ID 和错误写入输出文件同目录的 `.failures.jsonl` 文件。批次结束后汇总报错，使用 `--resume` 重试失败记录。

解析器保留文本前导空格，支持外层代码围栏、控制标记前的空白、重复的同说话人标记、相邻静默区间及末尾分隔符。同片同说话人的文本按原顺序拼接，相邻静默按总片数进入 v5 压缩。首片缺少说话人标记时沿用原始首轮说话人，其余无标签片、越界说话人、空发言和非法静默计数进入重试。错误包含片段编号和文本，重试请求保留原始对话并追加格式反馈。

生成重试耗尽时，失败文件同时保存最后一次原始响应。批次存在失败记录时，CLI 返回退出码 3。标准文件中的每条记录都经过 enrich，使用 `--resume` 可补齐失败记录。

`waits.py` 仅在单人话轮的说话人切换处将 1～3 个随机等待片写入标准 JSONL，每条对话只保留增强版。新增片标记为 `synthetic_wait=true`，后续训练网格平移，原始音频和完整转写保留。输出先完整重读复核，再替换 `standard/`，旧目录移动到独立回滚目录。`test_waits.py` 覆盖等待边界、重叠发言、确定性、时间线恢复、原标注保留及重复增强拒绝。入口为 `scripts/augment_distilledqa_waits.sh`，默认训练编码不再额外增强。

CLI 可重复传入 `--category`，仅处理文件名为 `类别__小类.jsonl` 的指定类别，其他 JSONL 逐字节保留，包括已经增强过的记录。省略时沿用处理全部文件的行为。

等待规则 v2 跨过已有空片保留上一位说话人，同一说话人停顿不触发插入，开场、结尾与重叠说话不加等待。每个实际切换边界只采样一次。全量重读还会逐个检查插入位置与长度，并检查没有话轮外等待。

`balance.py` 根据已完成的源数据统计，按大类最小条数均衡抽样。小类配额使用最大余数法，小类内部固定种子无放回抽样。保留原分类和标注版本的来源映射，补充缺失的人物文本词量估计与片参与率，并对全部输出执行当前 tokenizer 和窗口编码验证。入口支持 `--verify-only`，配额、保真和真实编码测试见 `test_balance.py`。1218 数据的具体转换边界、抽样配额和复验命令见 [数据说明](../../data/datav2_1218/README.md)。

`identities.py` 将普通双人对话规范为用户与自然 AI 助理，保存原身份以便恢复。命令显式指定要保留的类别，仅数据准备使用分类，训练器始终读取数据 prompt。对 datav2_1218 执行的命令为 `python -m src.data_processing.identities --data data/datav2_1218 --preserve-category roleplay`。该操作为单次迁移，重复执行会报错，修改前副本位于数据根目录 backups/before_identity_v1。

1218 新增类别全量接入并按用户要求原样复制至三倍，复制操作记录 replication 与 split_group_id，避免副本跨训练和验证分区。来源副本、配额、检查结果与当前训练配置见数据说明。原 balance.py 的均衡入口仍按输入大类的最小条数抽样，不能用它重新生成包含新类的当前数据集。验证当前版本使用 --verify-only。

`balanced_dataset.py` 为新版五文件数据集执行精确 ID 去重、小类最大余数配额、无放回抽样与均衡复制，固定 seed，拒绝同 ID 不同内容。复制携带 replication 和 split_group_id，所有来源输出采用当前训练格式。每类 24,000 条的数据与验证见 [datav2_run2](../../docs/datav2-run2.md)。`test_balanced_dataset.py` 检查重复、配额、角色和时间片保留。
