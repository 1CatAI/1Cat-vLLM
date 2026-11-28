# SPDX-License-Identifier: Apache-2.0
import types
import unittest

import torch

from vllm.v1.attention.backends.triton_attn import (
    TritonAttentionMetadataBuilder,
    _choose_num_par_softmax_segments,
)


class TestTritonDecodeSegments(unittest.TestCase):
    def test_choose_num_par_softmax_segments(self):
        self.assertEqual(_choose_num_par_softmax_segments(1), 64)
        self.assertEqual(_choose_num_par_softmax_segments(2), 32)
        self.assertEqual(_choose_num_par_softmax_segments(4), 16)
        self.assertEqual(_choose_num_par_softmax_segments(8), 16)

    def test_builder_uses_per_group_kv_heads_and_head_size(self):
        from vllm.config.compilation import CUDAGraphMode

        # Simulate a hybrid model like Gemma 4 31B at TP=4:
        # model-wide defaults report SWA (4 KV heads, head_size=256), while
        # the global layer group's kv_cache_spec has 1 KV head and head_size=512.
        kv_cache_spec = types.SimpleNamespace(
            block_size=16,
            num_kv_heads=1,
            head_size=512,
        )
        model_config = types.SimpleNamespace(
            get_num_attention_heads=lambda _pc: 8,
            get_num_kv_heads=lambda _pc: 4,
            get_head_size=lambda: 256,
            hf_config=types.SimpleNamespace(),
            is_encoder_decoder=False,
        )
        vllm_config = types.SimpleNamespace(
            model_config=model_config,
            parallel_config=types.SimpleNamespace(tensor_parallel_size=4),
            cache_config=types.SimpleNamespace(block_size=16, kv_cache_dtype="fp8_e5m2"),
            compilation_config=types.SimpleNamespace(
                cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
                cudagraph_capture_sizes=[1],
                static_forward_context={},
            ),
            speculative_config=None,
            scheduler_config=types.SimpleNamespace(max_num_seqs=1, max_num_batched_tokens=1024),
        )
        builder = TritonAttentionMetadataBuilder(
            kv_cache_spec=kv_cache_spec,
            layer_names=[],
            vllm_config=vllm_config,
            device=torch.device("cpu"),
        )
        self.assertEqual(builder.num_heads_kv, 1)
        self.assertEqual(builder.headdim, 512)
        self.assertEqual(builder.num_par_softmax_segments, 64)
        self.assertEqual(tuple(builder.softmax_segm_output.shape), (1, 8, 64, 512))
        self.assertEqual(tuple(builder.softmax_segm_max.shape), (1, 8, 64))
        self.assertEqual(tuple(builder.softmax_segm_expsum.shape), (1, 8, 64))


if __name__ == "__main__":
    unittest.main()
