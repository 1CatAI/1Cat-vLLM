# SPDX-License-Identifier: Apache-2.0
import unittest

import torch

from vllm.v1.attention.ops.sm70_fp8_decode import (
    choose_sm70_fp8_decode_splits,
    try_sm70_fp8_e5m2_decode,
)


class TestSm70Fp8Decode(unittest.TestCase):
    def test_choose_splits_global(self):
        self.assertEqual(choose_sm70_fp8_decode_splits(1, 1, 0), 80)
        self.assertEqual(choose_sm70_fp8_decode_splits(1, 4, 0), 20)
        self.assertEqual(choose_sm70_fp8_decode_splits(4, 4, 0), 16)

    def test_choose_splits_swa(self):
        self.assertEqual(choose_sm70_fp8_decode_splits(1, 4, 1024), 20)
        self.assertEqual(choose_sm70_fp8_decode_splits(1, 1, 1024), 32)
        self.assertEqual(choose_sm70_fp8_decode_splits(1, 4, 128), 4)

    def test_fallback_on_non_cuda_or_missing_op(self):
        q = torch.zeros((1, 8, 256), dtype=torch.float16)
        k = torch.zeros((2, 16, 4, 256), dtype=torch.float8_e5m2)
        v = torch.zeros((2, 16, 4, 256), dtype=torch.float8_e5m2)
        out = torch.zeros_like(q)
        bt = torch.zeros((1, 2), dtype=torch.int32)
        sl = torch.ones((1,), dtype=torch.int32)
        handled = try_sm70_fp8_e5m2_decode(
            q=q,
            k=k,
            v=v,
            out=out,
            max_seqlen_q=1,
            seqused_k=sl,
            softmax_scale=1.0,
            window_size=(-1, -1),
            block_table=bt,
            softcap=0.0,
            q_descale=None,
            k_descale=None,
            v_descale=None,
            alibi_slopes=None,
            output_scale=None,
            qq_bias=None,
            sinks=None,
            mm_prefix_range=None,
            chunk_lookback=-1,
            is_fp8_per_tensor=True,
        )
        self.assertFalse(handled)


if __name__ == "__main__":
    unittest.main()
