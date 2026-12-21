import os

from triton.runtime.cache import FileCacheManager


class ProcessCacheManager(FileCacheManager):
    def __init__(self, key: str, override: bool = False, dump: bool = False) -> None:
        super().__init__(f"process-{os.getpid()}/{key}", override=override, dump=dump)
