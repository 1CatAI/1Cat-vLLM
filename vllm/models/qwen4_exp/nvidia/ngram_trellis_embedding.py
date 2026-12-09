# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""EXL3 n-gram embedding table ("exl3_ngram_trellis") for the Qwen4Exp PLE.

The checkpoint stores the hashed n-gram table as 128 ``shard_N.trellis``
tensors of int16 rings (one ring = one 160-wide row: an fp16 scale word and
a tail-biting mul1 trellis bitstream), plus a per-head bias vector. The
table is 48 GiB packed, so the CPU PLE offload process keeps the checkpoint
shards memory-mapped and decodes only the rows a step looks up; the GPU
workers hold a placeholder, as for the packed GGUF table.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from vllm.logger import init_logger
from vllm.model_executor.layers.ple_offload_layer import is_offload_process
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.layers.quantization.exl3 import (
    NGRAM_ROW_DIM,
    mul1_codebook,
    ngram_trellis_decode_rows,
)
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
from vllm.model_executor.parameter import ModelWeightParameter

logger = init_logger(__name__)


class NgramTrellisRowReader:
    """Decodes rows of the checkpoint's ``shard_N.trellis`` tensors on CPU.

    ``shards[i]`` is the int16 [shard_rows_i, words] view of checkpoint shard
    ``i``; a global row id maps to shard ``row // shard_rows``. ``head_bias``
    [heads, 160] is gathered per row through ``head_offsets``."""

    def __init__(
        self,
        shards: list[torch.Tensor],
        head_bias: torch.Tensor,
        head_offsets: torch.Tensor,
        K: int,
        out_dtype: torch.dtype = torch.float16,
    ):
        self.shards = shards
        self.out_dtype = out_dtype
        self.shard_rows = shards[0].shape[0]
        if any(s.shape[0] != self.shard_rows for s in shards[:-1]):
            raise ValueError("EXL3 n-gram shards have unequal row counts")
        self.num_rows = sum(s.shape[0] for s in shards)
        self.words = shards[0].shape[1]
        if (self.words - 1) * 16 // K != NGRAM_ROW_DIM:
            raise ValueError(
                f"EXL3 n-gram ring has {(self.words - 1) * 16 // K} positions at "
                f"K={K}, expected {NGRAM_ROW_DIM}"
            )
        self.hidden_size = NGRAM_ROW_DIM
        self.data = shards[0]
        self.head_bias = head_bias
        self.head_offsets = head_offsets
        self.K = K
        self.codebook = mul1_codebook(torch.device("cpu"))

    def lookup(self, ids: np.ndarray) -> torch.Tensor:
        """Rows for global row ids [N] -> out_dtype [N, 160]."""
        rows = torch.from_numpy(np.ascontiguousarray(ids, dtype=np.int64)).reshape(-1)
        if rows.numel() == 0:
            return torch.empty((0, NGRAM_ROW_DIM), dtype=self.out_dtype)
        if self.out_dtype == torch.float16 and hasattr(
            torch.ops._C, "exl3_ngram_trellis_decode_rows_cpu"
        ):
            if not hasattr(self, "_shard_ptrs"):
                self._shard_ptrs = [int(s.data_ptr()) for s in self.shards]
            return torch.ops._C.exl3_ngram_trellis_decode_rows_cpu(
                self._shard_ptrs,
                self.shard_rows,
                self.words * 2,
                self.num_rows,
                self.K,
                self.head_bias,
                self.head_offsets,
                rows,
                16,
            )
        rmin, rmax = int(rows.min()), int(rows.max())
        if rmin < 0 or rmax >= self.num_rows:
            raise ValueError(
                f"EXL3 n-gram row ids [{rmin}, {rmax}] leave the table "
                f"({self.num_rows} rows)"
            )
        shard_index = torch.div(rows, self.shard_rows, rounding_mode="floor")
        local = rows - shard_index * self.shard_rows
        packed = torch.empty((rows.numel(), self.words), dtype=torch.int16)
        for index in torch.unique(shard_index).tolist():
            mask = shard_index == index
            packed[mask] = self.shards[index][local[mask]]
        heads = torch.searchsorted(self.head_offsets, rows, right=True) - 1
        bias = self.head_bias[heads]
        return ngram_trellis_decode_rows(packed, self.K, self.codebook, bias).to(
            self.out_dtype
        )


class Qwen4ExpPLENgramTrellisMethod(QuantizeMethodBase):
    """Placeholder quant method for the EXL3 n-gram table: the embedding has
    no device weight, its rows arrive decoded from the PLE offload process."""

    def create_weights(
        self,
        layer: nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        weight = ModelWeightParameter(
            data=torch.empty((0, input_size_per_partition), dtype=params_dtype),
            input_dim=1,
            output_dim=0,
            weight_loader=extra_weight_attrs.get("weight_loader"),
        )
        weight._vllm_keep_on_cpu = True
        layer.register_parameter("weight", weight)

    def apply(self, layer: nn.Module, x: torch.Tensor, bias=None) -> torch.Tensor:
        raise NotImplementedError("EXL3 n-gram PLE only supports embedding lookup")

    def embedding(self, layer: nn.Module, input_: torch.Tensor) -> torch.Tensor:
        return layer.embedding_lookup(input_)


class Qwen4ExpNgramTrellisEmbedding(VocabParallelEmbedding):
    """PLE n-gram table stored as EXL3 trellis rings (``shard_N.trellis``).

    The GPU side keeps only an empty placeholder ``weight``; the PLE offload
    process holds the mapped shards in ``_cpu_reader`` and decodes the rows a
    step looks up (``embedding_lookup``)."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        params_dtype: torch.dtype,
        padding_size: int,
        prefix: str,
        num_shards: int,
        K: int,
    ):
        super().__init__(
            num_embeddings,
            embedding_dim,
            params_dtype=params_dtype,
            padding_size=padding_size,
            prefix=prefix,
            quant_method=Qwen4ExpPLENgramTrellisMethod(),
        )
        self._cpu_reader: NgramTrellisRowReader | None = None
        self._num_shards = num_shards
        self._K = K
        self._shards: list[torch.Tensor | None] = [None] * num_shards
        self._head_bias: torch.Tensor | None = None
        self._head_offsets: torch.Tensor | None = None
        self._output_dtype = params_dtype
        # The checkpoint's offsets arrive at load time; start from the layer's
        # prime-derived ones so an early shard already has a valid table.
        self.set_head_offsets(torch.zeros(1, dtype=torch.int64))
        self._checkpoint_shard_loaded = False

    def load_header(self, head_bias: torch.Tensor) -> None:
        """Per-head bias [heads, 160] of the checkpoint's n-gram table. The
        head start offsets come with ``set_head_offsets``; both may arrive in
        either order, the reader is built once everything is in."""
        self._head_bias = head_bias.to(device="cpu", dtype=torch.float16)
        self._finalize()

    def set_head_offsets(self, head_offsets: torch.Tensor) -> None:
        """Head start offsets [heads]: the layer's ``ngram_heads_offsets``."""
        self._head_offsets = head_offsets.detach().to(device="cpu", dtype=torch.int64)
        self._finalize()

    def load_trellis_shard(self, shard: torch.Tensor, shard_index: int) -> None:
        """Checkpoint ``shard_<i>.trellis``: int16 [rows, 1 + 160*K/16]."""
        if shard.device.type != "cpu" or shard.dtype != torch.int16 or shard.ndim != 2:
            raise ValueError("EXL3 n-gram shards must be 2-D int16 CPU tensors")
        expected_words = 1 + NGRAM_ROW_DIM * self._K // 16
        if shard.shape[1] != expected_words or not 0 <= shard_index < self._num_shards:
            raise ValueError(
                f"EXL3 n-gram shard {shard_index}: {tuple(shard.shape)} int16, "
                f"expected [rows, {expected_words}] with {self._num_shards} shards"
            )
        self._shards[shard_index] = shard
        self._finalize()

    def _finalize(self) -> None:
        if self._head_bias is None or self._head_offsets is None:
            return
        if self._head_offsets.numel() != self._head_bias.shape[0]:
            # Still the constructor's placeholder: the checkpoint offsets
            # have not arrived yet.
            return
        if any(s is None for s in self._shards):
            return
        if self._cpu_reader is None and is_offload_process():
            self._cpu_reader = NgramTrellisRowReader(
                self._shards,  # type: ignore[arg-type]
                self._head_bias,
                self._head_offsets,
                self._K,
                out_dtype=self._output_dtype,
            )
            logger.info(
                "EXL3 n-gram table: %d shards, %d rows, K=%d, kept memory-mapped "
                "in the PLE offload process.",
                len(self._shards),
                self._cpu_reader.num_rows,
                self._K,
            )
        self._checkpoint_shard_loaded = True

    def embedding_lookup(self, input_, remote_rows=None) -> torch.Tensor:
        if self._cpu_reader is None:
            raise ValueError("EXL3 n-gram rows are decoded by the CPU PLE process")
        return self._cpu_reader.lookup(input_.numpy())

    def prepare_accelerator_weight(self) -> None:
        if not is_offload_process():
            raise NotImplementedError(
                "EXL3 n-gram PLE needs the CPU offload process (VLLM_PLE_CPU_OFFLOAD)"
            )
