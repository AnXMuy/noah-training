# 项目文档

本目录集中存放项目自有说明文档。各代码目录的 README 提供本地文件说明和入口导航。

- [统一训练数据格式](training-data-format.md) 规定所有来源接入训练时使用的 JSONL 字段、标注和转换要求。
- [distilledQA_1218 数据统计](distilledQA_1218-data-statistics.md) 列出当前训练数据的领域标签、来源及对话数量。
- [文本全双工训练机制](training-design.md) 说明序列组织、重叠分窗、loss、训练参数、优化手段和生成评估。
- [训练加速对照](training-acceleration.md) 记录 ms-swift 实现对照、已落地优化、性能测试与恢复兼容范围。
- [全双工文本生成复读调研](repetition-research.md) 分析重复退化风险，整理评估、数据、训练和解码方案，供确认开发方向。
- [本次训练指标与优化选项](training-improvement-research.md) 分析本次正式运行的收敛、生成评估覆盖和检查点选择问题，列出待确认方案。
- [交互推理演示](inference.md) 说明检查点加载、网页操作和时间片推进方式。
- [开发进度](development-status.md) 记录实现情况、验证状态和待开发部分。
- [仓库开发规范](repository-guidelines.md) 规定文件组织、环境维护、编码和验证方式。

启动、续训和评估命令见[执行脚本](../scripts/README.md)，项目目录导航见[根目录 README](../README.md)。

- [跨话题静默拼接训练](conversation-concatenation.md) 说明非 roleplay 分组、50～100 片间隔、边界分窗、缓存和恢复评估。
