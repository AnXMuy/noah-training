# 统一训练数据格式

项目训练数据统一使用本文定义的 JSONL 格式。本文供开发者转换、标注和接入训练数据时查阅，规定对话记录、说话人、时间片及元数据含义。新增来源通过转换代码、标注 API 或二者结合，整理成此格式后接入数据加载器。

## 文件与记录

文件采用 UTF-8 编码，每个非空行包含一个完整 JSON 对象，每个对象保存一段对话。逐条文件和多条聚合文件使用相同结构。`id` 在项目数据中标识一段对话，重复导入同一段对话时保留相同 ID。训练集与验证集按原始对话 ID 划分，同一对话展开出的所有说话人样本归入同一个集合。

下表定义统一记录的字段。除 `audio_path` 外，转换后的记录包含表中全部字段。

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `id` | 字符串 | 原始对话的稳定标识 |
| `data_path` | 字符串 | 原始条目目录路径 |
| `ready` | 布尔值 | 当前记录是否具备训练条件 |
| `annotation_version` | 整数 | 生成当前标注的处理版本，当前预处理版本为 `5`，已有 v4 记录仍保留原版本号 |
| `ready_reasons` | 对象数组 | 影响训练资格的原因，每项用 `code` 标识原因，可携带时间片、人物编号等信息 |
| `num_person` | 整数 | 说话人数，与 `people` 数组长度一致 |
| `class` | 字符串 | 数据大类，如 `chitchat` |
| `sub_class` | 字符串 | 数据子类，如 `casual_conversation` |
| `language` | 字符串 | 语言标记，中文为 `CN`，英文为 `EN`，其他语言沿用来源语言代码的大写形式 |
| `time_len` | 数值 | 原始对话时长，单位为秒 |
| `quality` | 字符串 | 质量标注，取值见下文 |
| `key_word` | 字符串数组 | 对话的主题词，现有标注生成 1 至 3 个 |
| `people` | 对象数组 | 按人物编号排列的说话人信息 |
| `chunkwised_content` | 对象数组 | 按时间顺序排列的分轨文本 |
| `complete_content` | 对象数组 | 按发言起始时间排列的完整转写片段 |
| `audio_path` | 字符串数组，可选 | 音频文件路径 |

`annotation_version` 沿用现有标注处理版本语义。转换程序采用的版本应能对应实际转换和标注逻辑。

`quality` 取 `normal`、`short_no_exchange`、`unintelligible` 或 `degenerate`，分别表示正常、有效交流过少、大部分内容难以理解、空白或无意义循环重复。现有预处理将质量问题及时间对齐密度问题写入 `ready_reasons`，该数组为空时设置 `ready=true`。

## 说话人信息

`people` 中的每个对象包含以下字段。

词级时间戳含有源 `speaker_map` 遗漏的说话人时，转换器保留已有编号，按时间戳文件顺序追加说话人，并同步生成 `num_person`、`people` 和文本轨道。输出 `speaker_map` 保存完整映射，发生补全时另用 `source_speaker_map` 保存原映射。源映射中的说话人缺少时间戳，或说话人 ID 重复时，转换器报错。

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `people_id` | 整数 | 从 `0` 开始连续编号，对应时间片中的 `person_N` |
| `words` | 整数 | 非空词级时间戳条目的数量，沿用现有预处理统计口径 |
| `chunk_participation_pct` | 数值 | 该人有文本的记录数除以全部时间片记录数，再乘以 100，分母包含压缩静默记录 |
| `proactive` | 布尔值 | 是否主动开场、提出新问题或带动话题 |
| `description` | 字符串 | 中文角色与话量描述，供标注和检查使用 |
| `prompt` | 字符串 | 训练该说话人时使用的角色提示词 |
| `trained` | 布尔值 | 是否将该说话人作为训练目标展开样本 |

`prompt` 是实际进入模型上下文的身份定义，所有说话人必须提供字符串。训练每个目标说话人时，将其 prompt 绑定输出方身份，将另一人的 prompt 绑定输入方身份。使用 `src/dataloader/prompts.py` 共用渲染函数，不根据分类决定身份，也不要求人物 1 总是 AI。切换目标时同步切换身份和文本轨，保留原有 trained 资格。空字符串或纯空白表示普通用户，渲染时使用共用用户定义，身份在切换训练目标后仍跟随同一人物。包含 NUL 或特殊控制 token 语法的身份会报错。

非 roleplay 数据转换阶段统一人物 0 为用户、人物 1 为自然 AI 助理，原 prompt 与 description 保存在 identity_normalization.original_people。roleplay 保留原身份。该区分属于数据准备阶段，后续新来源只需正确填写每个人的 prompt。多人输入仍沿用合并轨道，前缀列出其他人的身份，输入文本没有逐人边界，当前 1218 数据均为两人对话。

## 时间片与完整转写

`chunkwised_content` 的每项包含 `chunk_id`、`time` 和 `content`。

- `chunk_id` 表示原始 320 ms 网格的起始编号。
- `time.time_begin` 和 `time.time_end` 表示该记录覆盖的起止时间，单位为秒。
- `content` 包含全部 `person_0` 至 `person_{num_person-1}` 键，值均为字符串。沉默使用空字符串，同片交叠发言分别写入各自轨道。

有文本的记录覆盖一个 320 ms 时间片。现有预处理按 `floor((词起始秒数 + 0.080) / 0.320)` 分配词条，同轨文本按词起始时间排序。中文文本拼接及英文词间空格沿用 `process_item.py` 的 `join_words` 行为。

连续 n 个全员空白时间片压缩为 `floor(log₂(n)) + 1` 条记录，n 为正整数。没有空片时输出零条。实现使用整数 `n.bit_length()`，避免对数浮点误差。数量对应关系为 1 → 1、2～3 → 2、4～7 → 3、8～15 → 4、16～31 → 5。

压缩时将原网格均匀分成 k 个连续整数区间，第 i 条覆盖 `[floor(n×i/k), floor(n×(i+1)/k))`，再加上该静默段的网格起点。每条记录的 `chunk_id` 取区间起点，`time` 覆盖整个区间，全部记录连续覆盖原静默时段。只要任一说话人有文本，该片就按发言片保留。

本规则从处理版本 v5 起生效。v4 使用超过五片压成五条的规则。已有 v4 JSONL 和 token 缓存需要重新转换、编码后才能体现新规则。

`complete_content` 每项包含整数 `people_id` 和字符串 `text`，保存完整转写片段。现有预处理按发言起始时间排列片段，该字段用于标注与检查。

## 音频路径

记录提供 `audio_path` 时，加载器直接保留该字段。省略时，加载器读取 `data_path/datainfo.json` 的 `files.audio`，并将文件名与 `data_path` 拼接成音频路径。转换时确保所选方式在训练环境中可解析。

当前文本训练加载器将音频路径作为元数据保存，模型输入来自时间片文本。

## 记录示例

以下示例使用虚构内容，路径表示转换后对应的文件位置。文件中将整个对象序列化为单行。

```json
{
  "id": "example_dialogue_001",
  "data_path": "/path/to/example_dialogue_001",
  "audio_path": ["/path/to/example_dialogue_001/raw/audio.wav"],
  "ready": true,
  "annotation_version": 5,
  "ready_reasons": [],
  "num_person": 2,
  "class": "chitchat",
  "sub_class": "casual_conversation",
  "language": "CN",
  "time_len": 0.96,
  "quality": "normal",
  "key_word": ["问候"],
  "people": [
    {
      "people_id": 0,
      "words": 1,
      "chunk_participation_pct": 33.333333,
      "proactive": true,
      "description": "主动问候对方。",
      "prompt": "你是一个随和、好奇的人，陪我像朋友一样聊聊天。",
      "trained": true
    },
    {
      "people_id": 1,
      "words": 1,
      "chunk_participation_pct": 33.333333,
      "proactive": false,
      "description": "回应对方的问候。",
      "prompt": "你是一个随和、好奇的人，陪我像朋友一样聊聊天。",
      "trained": true
    }
  ],
  "chunkwised_content": [
    {
      "chunk_id": 0,
      "time": {"time_begin": 0.0, "time_end": 0.32},
      "content": {"person_0": "你好", "person_1": ""}
    },
    {
      "chunk_id": 1,
      "time": {"time_begin": 0.32, "time_end": 0.64},
      "content": {"person_0": "", "person_1": "你好"}
    },
    {
      "chunk_id": 2,
      "time": {"time_begin": 0.64, "time_end": 0.96},
      "content": {"person_0": "", "person_1": ""}
    }
  ],
  "complete_content": [
    {"people_id": 0, "text": "你好"},
    {"people_id": 1, "text": "你好"}
  ]
}
```

现有数据样例见 [sample.jsonl](../src/dataloader/sample.jsonl)。

## 新来源转换要求

接入其他格式的数据时，转换程序输出上述统一记录，并沿用现有分片、静默压缩、过滤和提示词规则。

1. 从来源字段映射对话 ID、文本、说话人、语言、分类及文件路径，保存可追溯的来源关系。
2. 使用已有词级时间戳生成分轨时间片。缺少时间戳时，根据可用音频和转写补充对齐，转换说明记录时间戳的来源与生成方法。
3. 通过代码计算人数、时长和参与度等统计，通过规则或标注 API 补充质量、训练资格及角色提示词。API 请求与响应的解析和重试沿用项目实现方式。
4. 检查字段类型、人物编号对应关系、时间顺序、文本轨道、路径解析，以及 `ready` 和 `trained` 的过滤结果。缺少训练所需信息的记录使用 `ready=false`，并在 `ready_reasons` 中记录原因。

转换时需要新增标注规则或改变已有数据语义，先与用户确认，再更新本规范和对应实现。

### 从轮次对话生成 chunkwise

新来源可以先使用 Gemma 4 12B IT Duplex SFT 将多人轮次转写转换为时间片，再由 Gemma 4 31B 标注服务补齐训练标注。12B 输入 JSONL 每行至少包含稳定的 `id`、2～5 人的 `people` 数组，以及按顺序排列的 `complete_content` 数组。每位说话人提供从 0 开始连续的 `people_id`，每条轮次包含 `people_id` 和 `text`。`class`、`sub_class`、`language`、`topic`、`key_word` 和 `time_len` 可作为模型上下文。输入中的人物 `description` 不会作为最终训练风格标签使用。

12B 模型输出使用 `<S1>`～`<S5>` 表示说话人，`<chunk>` 分隔 320 ms 时间片，`<silence>N` 表示连续静默片数。请求需保留这些特殊 token。转换器将其还原为 `chunkwised_content`，并保留原始轮次作为 `complete_content`。随后 31B 标注服务通过 enrich 补齐 `ready`、`quality`、`key_word`、说话人描述、提示词和 `trained` 等字段，写出本节规定的 JSONL 训练记录。标准输出需要检查标注结果，并按现有流程编码后训练。

NaturalConv 和 DailyDialog 的原始发布数据不含说话人标签，之前整理时按轮次奇偶推定两位交替说话人。`daily_dialogue_mixed_chinese_english` 曾根据每轮文本前缀映射人物编号。这些输入数据已清理。使用其他输入时，生成及标注命令见[脚本指南](../scripts/README.md)。

对应的运行脚本、输入示例字段、续跑方式及 vLLM 配置见[脚本指南](../scripts/README.md)和[数据转换目录说明](../src/data_processing/README.md)。

## 加载与训练接入

加载器跳过 `ready=false` 记录，然后为每个标记为 `trained=true` 的说话人生成一个样本。目标说话人进入 `talk`，其余说话人文本按 `content` 字段顺序拼接进入 `listen`。每片先序列化 `listen`，再序列化 `talk`。

训练编码复用上述样本展开和序列化逻辑。训练控制 token 的监督方式由序列化代码构造 `labels`。当前实现和待完成环节见[开发进度](development-status.md)，字段读取逻辑见[加载工具](../src/dataloader/utils/funcs_load_data.py)。

## 数据内的随机等待

随机等待直接写入标准 JSONL，每条原始对话只保留一个增强结果。增强前数据单独备份，不进入默认训练。训练和验证均按增强后记录的原始对话 ID 划分，编码时不再复制未增强版本或再次插入等待。

遍历非空发言，以实际说话人标识识别话轮，跨过已有全员空片时保留上一位说话人。仅当相邻非空发言均为单人且说话人不同时，在后一话轮的首个发言片前插入一次 1～3 个全员空片。同一说话人中途停顿、连续空白、开场、结尾及重叠说话均不触发插入。已有空片保留，合并后的连续空片总数可能超过 3。随机长度由对话 ID 和处理种子确定。

新增片带 `synthetic_wait=true`，每片占一个 `chunk_ms` 网格。后续片的 `chunk_id` 和 `time` 同步平移，原有压缩静默的时间覆盖长度保持不变。逐条删除新增片并扣除累计平移量，可以恢复增强前全部时间片。`duplex_text`、说话人参与率和 `silence_processing.training_time_end` 同步更新。

`wait_augmentation` 记录版本 `speaker_turn_wait_1_3_v2`、种子、插入数量、边界数量、原训练终点和增强后训练终点。`timeline=synthetic_text` 表示仅用于文本训练。`time_len`、`audio_duration`、`audio_path` 和 `complete_content` 沿用原始数据，音频未插入静音，与增强时间线不再直接对齐。音频训练需要另行处理。

空片的 `listen`、`talk` 均为空，仅 `CHUNK_END` 参与监督。增强后不再执行静默压缩或结尾空片删除，不额外增加结尾空片。

## 1218 数据的兼容转换

`data/datav2_1218` 初次转换保留上游 TTS 强制对齐生成的完整时间片，不重复执行静默压缩。后续按用户要求，仅对 chitchat 和 roleplay 采用上述 v2 规则新增随机等待，knowledge 保持逐字节一致。新增片使文本训练时间线延长，原音频时间线不变。其原始标注版本为字符串，转换后 annotation_version=1 表示 balanced_standard_v1 格式适配，原值保存在 balance_provenance.source_annotation_version。该版本不对应现有词级对齐预处理 v5。

上游缺少人物 words 和 chunk_participation_pct。转换器按原时间片补充参与率，并用文本中的中文单字和连续字母或数字单元估算 words，同时标记 words_count_method=unicode_lexical_units_without_timestamps_v1。该统计不是词级时间戳数量，不用于当前训练 loss 或资格过滤。ready、trained、quality 及源文本均保持原值。2026-12-18 身份规范化仅改非 roleplay 的人物 prompt 与 description，原值可恢复，roleplay 身份保持原值。分类依据来源目录统一，原细分类保存在来源映射。

## 原样复制与分区隔离

对同一条对话增加训练副本时，每份必须使用唯一 id，并设置同一个非空字符串 split_group_id。prepare 按 split_group_id 分组，缺省使用 id，固定种子抽取 2% 对话组作为验证集，再展开组内记录。单份对话没有该字段时沿用原先划分结果。至少需要两个合格对话组。复制元数据 replication 记录 original_id、copy_index、factor 和 version，不参与 prompt 或标签生成。1218 新增 agentic 与 collaboration 全量接入后复制至三倍，其余三类保持原样。

## 训练编码中的跨话题拼接

标准 JSONL 中每行仍是独立原对话，长静默拼接只存在于训练编码。先完成来源分组划分，再仅对身份兼容的非 roleplay 记录组合。同一来源副本不组成同一组，roleplay 不参与。原始时间线、音频与标注不改写。比例、监督与验证规范见[跨话题静默拼接训练](conversation-concatenation.md)。
