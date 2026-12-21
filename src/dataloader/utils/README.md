# 数据加载工具

`funcs_load_data.py` 查找 JSONL 文件，过滤未就绪或未标记为训练的样本，并按说话人展开为数据加载器使用的记录。样本包含分块文本和源音频路径元数据。从双方 `people[].prompt` 渲染样本前缀，目标人物进入输出方。共用渲染函数位于 `src/dataloader/prompts.py`。
