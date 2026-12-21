# 数据处理目录

本目录包含原始语音交互数据到训练 JSONL 的预处理代码。输入数据目录 `data` 未随项目复制，因此需要在运行前提供符合脚本预期的源数据。

- [1204_zhifei](1204_zhifei/README.md)：生成时间片样本、调用本地标注服务，并生成聚合样本。
- [training-data-format.md](../docs/training-data-format.md) 规定项目统一的训练 JSONL 格式。新增来源通过代码或 API 补充字段并转换为该格式后接入训练。
