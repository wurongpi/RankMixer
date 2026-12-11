"""High-throughput pure PyTorch batch loader for Criteo-45M."""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass

import torch
from torch import Tensor

from rankmixer.data.criteo import CriteoSplit


@dataclass(slots=True)
class CriteoBatch:
    """Single mini-batch of Criteo features and binary click labels."""

    dense: Tensor   # (B, 13) float32
    sparse: Tensor  # (B, 26) int32 / int64
    label: Tensor   # (B,)    float32


class CriteoBatchLoader:
    """Zero-overhead mini-batch iterator supporting mmap streaming and CUDA preloading.

    - For 40-80 GB NVIDIA GPUs (A100/H100), set ``preload_to_gpu=True`` to keep the
      entire split (~7.5 GB for Criteo-45M) in VRAM for zero host-to-device latency.
    - For 16-24 GB GPUs (RTX 4090/A10G), ``preload_to_gpu=False`` streams contiguous
      slices (or block-shuffled slices) via pinned memory with ``non_blocking=True``.
    """

    def __init__(
        self,
        split: CriteoSplit,
        batch_size: int,
        shuffle: bool = False,
        device: torch.device | str = "cpu",
        preload_to_gpu: bool = False,
        block_shuffle_size: int = 16,
        seed: int = 42,
    ) -> None:
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.device = torch.device(device)
        self.n = split.num_samples
        self.block_shuffle_size = max(1, block_shuffle_size)
        self.seed = seed
        self._epoch = 0

        if preload_to_gpu and self.device.type == "cuda":
            self.dense = split.dense.to(self.device, non_blocking=True)
            self.sparse = split.sparse.to(self.device, non_blocking=True)
            self.label = split.label.to(self.device, non_blocking=True)
            self._on_gpu = True
        else:
            self.dense = split.dense
            self.sparse = split.sparse
            self.label = split.label
            self._on_gpu = False

    def __len__(self) -> int:
        return math.ceil(self.n / self.batch_size)

    def __iter__(self) -> Iterator[CriteoBatch]:
        epoch_seed = self.seed + self._epoch
        self._epoch += 1

        if self._on_gpu:
            yield from self._iter_gpu(epoch_seed)
        else:
            yield from self._iter_stream(epoch_seed)

    def _iter_gpu(self, epoch_seed: int) -> Iterator[CriteoBatch]:
        if self.shuffle:
            gen = torch.Generator(device=self.device).manual_seed(epoch_seed)
            perm = torch.randperm(self.n, generator=gen, device=self.device)
            for start in range(0, self.n, self.batch_size):
                idx = perm[start : min(start + self.batch_size, self.n)]
                yield CriteoBatch(
                    dense=self.dense.index_select(0, idx),
                    sparse=self.sparse.index_select(0, idx),
                    label=self.label.index_select(0, idx),
                )
        else:
            for start in range(0, self.n, self.batch_size):
                end = min(start + self.batch_size, self.n)
                yield CriteoBatch(
                    dense=self.dense[start:end],
                    sparse=self.sparse[start:end],
                    label=self.label[start:end],
                )

    def _iter_stream(self, epoch_seed: int) -> Iterator[CriteoBatch]:
        """Sequential or block-shuffled mmap streaming with CUDA pinned-memory transfer."""
        is_cuda = self.device.type == "cuda"
        num_batches = len(self)

        if not self.shuffle:
            for b_idx in range(num_batches):
                start = b_idx * self.batch_size
                end = min(start + self.batch_size, self.n)
                yield self._to_device(
                    self.dense[start:end], self.sparse[start:end], self.label[start:end], is_cuda
                )
            return

        # Block-level shuffling preserves sequential mmap disk/page-cache locality while
        # providing strong sample randomization within each super-batch block.
        super_size = self.batch_size * self.block_shuffle_size
        num_blocks = math.ceil(self.n / super_size)
        gen = torch.Generator().manual_seed(epoch_seed)
        block_order = torch.randperm(num_blocks, generator=gen).tolist()

        for blk in block_order:
            b_start = blk * super_size
            b_end = min(b_start + super_size, self.n)
            blk_len = b_end - b_start

            d_blk = self.dense[b_start:b_end]
            s_blk = self.sparse[b_start:b_end]
            y_blk = self.label[b_start:b_end]

            local_perm = torch.randperm(blk_len, generator=gen)
            for off in range(0, blk_len, self.batch_size):
                idx = local_perm[off : min(off + self.batch_size, blk_len)]
                yield self._to_device(
                    d_blk.index_select(0, idx),
                    s_blk.index_select(0, idx),
                    y_blk.index_select(0, idx),
                    is_cuda,
                )

    def _to_device(self, d: Tensor, s: Tensor, y: Tensor, is_cuda: bool) -> CriteoBatch:
        if is_cuda:
            d = d.pin_memory().to(self.device, non_blocking=True)
            s = s.pin_memory().to(self.device, non_blocking=True)
            y = y.pin_memory().to(self.device, non_blocking=True)
        return CriteoBatch(dense=d, sparse=s, label=y)
