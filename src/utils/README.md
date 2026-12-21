# 通用工具目录

本目录存放源码共用工具。

- `triton_cache.py` 按进程隔离 Triton 编译缓存，避免多个 GPU 进程在项目文件系统上替换同一缓存文件时出现 stale file handle 错误。`scripts/project_env.sh` 配置缓存管理器和项目内缓存路径。
- `zipper/` 预留数据打包工具。
