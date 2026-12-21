# 数据加载器

本目录把预处理后的 JSONL 样本转换为因果语言模型可用的 token 序列和标签。

所有来源的输入数据遵循[统一训练数据格式](../../docs/training-data-format.md)。其他格式先在数据处理阶段完成转换和字段补充。

- `InterLLM_dataloader_1204v0.py`：定义 `InterLLMDataset`、分块序列化逻辑和 `build_dataloader`。
- `special_tokens.py`：列出人物、文本、助手、图像、工具和分块 token ID。
- `prompts.py` 定义训练与推理共用的身份渲染函数、普通用户与 AI 助理默认身份及缓存版本。
- [utils](utils/README.md)：负责发现和读取 JSONL 文件，并按说话人展开训练样本。
- `sample.jsonl`：小型样例输入，用于查看加载器预期的数据结构。
- `test_supervision.py` 验证静默、重叠输入和截断时的训练标签。
- `windows.py` 按完整时间片生成重叠训练窗口，重复历史全部 mask，后续对话全部覆盖。

每个目标说话人样本均读取 `people[].prompt`，将目标身份放在输出方，其余身份放在输入方，通过 `prompts.py` 的共用函数渲染双工前缀。切换目标人物时，身份和文本轨同时切换。空字符串或纯空白按普通用户渲染，字段缺失报错。训练不按 roleplay 或目录分支。提示词、输入文本和 `CHUNK_BEGIN` 的标签为 `-100`。目标输出的 `ASSISTANT_BEGIN`、文本、`ASSISTANT_END` 和 `CHUNK_END` 均参与损失。静默时间片监督 `CHUNK_END`。

跨话题拼接由训练层按数据类别和身份兼容性规划，仅非 roleplay 参与。windows.py 接收边界信息，在容量允许时将插入静默至下一成员首个回复片放入同一窗口，重复历史继续 mask。单条独立编码保持原行为。详见[拼接训练说明](../../docs/conversation-concatenation.md)。
