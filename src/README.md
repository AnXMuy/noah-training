# 源码目录

本目录包含训练样本加载器和训练入口。模型权重位于项目根目录的 `checkpoints`。

- [dataloader](dataloader/README.md)：读取 JSONL，并构造输入序列、标签和批次。
- [train](train/README.md) 提供数据编码、原生并行训练、检查点恢复和导出代码。
- [utils](utils/README.md)：预留通用工具代码目录。
- [data_processing](data_processing/README.md) 保存对齐数据转换，以及基于 Gemma 4 12B Duplex SFT 生成 chunkwise 数据并交由 31B 标注的代码。

- [infer](infer/README.md) 提供文本全双工推理及网页演示。
