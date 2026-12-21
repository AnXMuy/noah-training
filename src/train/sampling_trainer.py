import math
import random
from collections import defaultdict
from collections.abc import Iterator, Sequence

from torch.utils.data import Sampler


class BalancedSourceSampler(Sampler[int]):
    def __init__(
        self,
        source_ids: Sequence[int],
        num_replicas: int,
        rank: int,
        batch_size: int,
        accumulation_steps: int,
        seed: int,
    ) -> None:
        if (
            not source_ids
            or num_replicas < 1
            or not 0 <= rank < num_replicas
            or batch_size < 1
            or accumulation_steps < 1
        ):
            raise ValueError("Invalid balanced sampler configuration.")
        self.pools: dict[int, list[int]] = defaultdict(list)
        for index, source_id in enumerate(source_ids):
            self.pools[source_id].append(index)
        self.num_replicas = num_replicas
        self.rank = rank
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = 0
        global_batch = num_replicas * batch_size * accumulation_steps
        source_count = len(self.pools)
        block_size = math.lcm(global_batch, source_count)
        self.total_size = (
            math.ceil(max(map(len, self.pools.values())) * source_count / block_size)
            * block_size
        )
        self.num_samples = self.total_size // num_replicas

    def __len__(self) -> int:
        return self.num_samples

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self) -> Iterator[int]:
        generator = random.Random(self.seed + self.epoch)
        pools = {
            source: indices.copy() for source, indices in sorted(self.pools.items())
        }
        for indices in pools.values():
            generator.shuffle(indices)
        positions = dict.fromkeys(pools, 0)
        sources = list(pools)
        # Note (Codex): Rotation keeps every contiguous global batch within one per source.
        generator.shuffle(sources)
        global_indices = []
        for position in range(self.total_size):
            source = sources[position % len(sources)]
            indices = pools[source]
            cursor = positions[source]
            if cursor == len(indices):
                generator.shuffle(indices)
                cursor = 0
            global_indices.append(indices[cursor])
            positions[source] = cursor + 1
        global_micro_batch = self.num_replicas * self.batch_size
        for offset in range(
            self.rank * self.batch_size, self.total_size, global_micro_batch
        ):
            yield from global_indices[offset : offset + self.batch_size]
