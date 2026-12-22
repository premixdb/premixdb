"""Thin zero-copy PyTorch datasets over Rust mmap shard buffer views and Feistel shuffling."""

from __future__ import annotations

import sys
import warnings
from array import array
from collections.abc import Buffer, Iterable, Iterator

import torch
import torch.distributed
from torch.utils.data import Dataset, IterableDataset, get_worker_info

from premixdb import _premixdb_core as _core


def _decode_buffers(
    tokens_buf: Buffer,
    attention_buf: Buffer,
    loss_buf: Buffer,
    sequence_length: int,
    count: int,
) -> list[dict[str, torch.Tensor]]:
    if count == 0:
        return []
    tok_src: Buffer = tokens_buf
    if sys.byteorder != "little":
        swapped = array("I", memoryview(tokens_buf).tobytes())
        swapped.byteswap()
        tok_src = bytearray(swapped.tobytes())
    # Read-only mmap views are immediately widened/cloned into fresh tensors; never mutated in place.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="The given buffer is not writable",
            category=UserWarning,
        )
        ids = (
            torch.frombuffer(tok_src, dtype=torch.int32)
            .to(torch.long)
            .bitwise_and_(0xFFFFFFFF)
            .reshape(count, sequence_length)
        )
        attention = (
            torch.frombuffer(attention_buf, dtype=torch.uint8)
            .to(torch.long)
            .reshape(count, sequence_length)
        )
        loss = torch.frombuffer(loss_buf, dtype=torch.uint8).reshape(count, sequence_length)
    labels = ids.clone()
    labels[loss == 0] = -100
    return [
        {"input_ids": ids[i], "attention_mask": attention[i], "labels": labels[i]}
        for i in range(count)
    ]


class TorchDataset(Dataset[dict[str, torch.Tensor]]):
    """Map-style PyTorch dataset backed directly by zero-copy `_premixdb_core.ShardReader` views."""

    def __init__(
        self,
        storage: str,
        dataset_id: str,
        *,
        window: tuple[int, int] | None = None,
    ) -> None:
        self._storage = storage
        self._dataset_id = dataset_id
        self._reader: _core.ShardReader | None = None
        reader = self._open()
        total = reader.num_sequences
        self._start, self._stop = (0, total) if window is None else window
        if not 0 <= self._start <= self._stop <= total:
            raise ValueError("sequence window is outside the dataset")
        self._sequence_length = reader.sequence_length

    def _open(self) -> _core.ShardReader:
        if self._reader is None:
            engine = _core.Engine(self._storage, read_only=True)
            self._reader = engine.open_shard_reader(self._dataset_id)
        return self._reader

    def __len__(self) -> int:
        return self._stop - self._start

    def _resolve_index(self, index: int) -> int:
        if type(index) is not int:
            raise TypeError("sequence index must be an integer")
        length = len(self)
        resolved = index + length if index < 0 else index
        if not 0 <= resolved < length:
            raise IndexError("sequence index out of range")
        return self._start + resolved

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        ordinal = self._resolve_index(index)
        reader = self._open()
        return _decode_buffers(
            reader.sequence_token_view(ordinal),
            reader.sequence_attention_view(ordinal),
            reader.sequence_loss_view(ordinal),
            self._sequence_length,
            1,
        )[0]

    def __getitems__(self, indices: Iterable[int]) -> list[dict[str, torch.Tensor]]:
        ordinals = [self._resolve_index(i) for i in indices]
        if not ordinals:
            return []
        reader = self._open()
        # Zero-copy fast path for any contiguous range of ordinals (e.g. sequential DataLoader).
        first = ordinals[0]
        if all(ord_val == first + offset for offset, ord_val in enumerate(ordinals)):
            stop = first + len(ordinals)
            return _decode_buffers(
                reader.window_token_view(first, stop),
                reader.window_attention_view(first, stop),
                reader.window_loss_view(first, stop),
                self._sequence_length,
                len(ordinals),
            )
        tokens = b"".join(reader.sequence_token_bytes(o) for o in ordinals)
        attention = b"".join(reader.sequence_attention_bytes(o) for o in ordinals)
        loss = b"".join(reader.sequence_loss_bytes(o) for o in ordinals)
        return _decode_buffers(tokens, attention, loss, self._sequence_length, len(ordinals))

    def __getstate__(self) -> dict[str, object]:
        return {
            "_storage": self._storage,
            "_dataset_id": self._dataset_id,
            "_start": self._start,
            "_stop": self._stop,
            "_sequence_length": self._sequence_length,
            "_reader": None,
        }


def streaming_topology(
    *, seed: int, epoch: int, rank: int | None, world_size: int | None
) -> tuple[int, int]:
    if any(type(v) is not int or not 0 <= v < 2**64 for v in (seed, epoch)):
        raise ValueError("seed and epoch must be uint64")
    if (rank is None) != (world_size is None):
        raise ValueError("provide both rank and world_size, or neither")
    if rank is None:
        distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
        rank = torch.distributed.get_rank() if distributed else 0
        world_size = torch.distributed.get_world_size() if distributed else 1
    if type(rank) is not int or type(world_size) is not int or not 0 <= rank < world_size:
        raise ValueError("invalid distributed rank or world_size")
    return rank, world_size


class StreamingDataset(IterableDataset[dict[str, torch.Tensor]]):
    """Deterministic distributed streaming dataset using Rust 6-round Feistel permutation."""

    def __init__(
        self,
        storage: str,
        dataset_id: str,
        *,
        window: tuple[int, int] | None = None,
        seed: int = 0,
        epoch: int = 0,
        rank: int | None = None,
        world_size: int | None = None,
    ) -> None:
        rank, world_size = streaming_topology(
            seed=seed, epoch=epoch, rank=rank, world_size=world_size
        )
        self.data = TorchDataset(storage, dataset_id, window=window)
        self.rank = rank
        self.world_size = world_size
        self.seed = seed
        self.epoch = epoch
        seed_bytes = _core.blake3_digest(seed.to_bytes(8, "big") + epoch.to_bytes(8, "big"))
        self._seed = int.from_bytes(seed_bytes[:8], "big")

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        worker = get_worker_info()
        worker_id, num_workers = (0, 1) if worker is None else (worker.id, worker.num_workers)
        count = len(self.data)
        if count == 0:
            return
        stride = self.world_size * num_workers
        first = self.rank + self.world_size * worker_id
        for pos in range(first, count, stride):
            permuted = _core.feistel_permutation(pos, count, self._seed)
            yield self.data[permuted]
