import unittest

import torch


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class TestCausalKeyScales(unittest.TestCase):
    def test_short_last_tile_does_not_read_the_next_head(self):
        from sageattention.triton.attn_qk_int8_per_block_causal import forward

        # Each head has one key block. Keep a spare scale in the backing storage
        # so even the last head can run on the old kernel without an invalid access.
        q = torch.ones((1, 2, 64, 64), device="cuda", dtype=torch.int8)
        v = torch.ones_like(q, dtype=torch.float16)
        q_scale = torch.ones((1, 2, 1), device="cuda")
        scales = torch.tensor([1.0, float("nan"), 1.0], device="cuda")
        out, _ = forward(q, q, v, q_scale, scales[:2].view(1, 2, 1))
        torch.testing.assert_close(out[:, 0], v[:, 0])

    def test_short_sequence_does_not_read_the_next_sequence(self):
        from sageattention.triton.attn_qk_int8_per_block_causal_varlen import forward

        # Sequence lengths 64 and 128, one head. The second sequence has two
        # key blocks, neither of which belongs to the first sequence.
        q = torch.ones((192, 1, 64), device="cuda", dtype=torch.int8)
        v = torch.ones_like(q, dtype=torch.float16)
        lengths = torch.tensor([0, 64, 192], device="cuda", dtype=torch.int32)
        q_blocks = torch.tensor([0, 1, 2], device="cuda", dtype=torch.int32)
        k_blocks = torch.tensor([0, 1, 3], device="cuda", dtype=torch.int32)
        q_scale = torch.ones((2, 1), device="cuda")
        k_scale = torch.tensor([[1.0], [float("nan")], [1.0]], device="cuda")
        out = forward(q, q, v, lengths, lengths, 128, q_scale, k_scale, q_blocks, k_blocks)
        torch.testing.assert_close(out[:64], v[:64])

    def test_future_key_block_does_not_affect_the_prefix(self):
        from sageattention.triton.attn_qk_int8_per_block_causal import forward

        # Both blocks exist, but the first 64 queries cannot see the second one.
        q = torch.ones((1, 1, 128, 64), device="cuda", dtype=torch.int8)
        v = torch.ones_like(q, dtype=torch.float16)
        q_scale = torch.ones((1, 1, 1), device="cuda")
        k_scale = torch.tensor([[[1.0, float("nan")]]], device="cuda")
        out, _ = forward(q, q, v, q_scale, k_scale)
        torch.testing.assert_close(out[:, :, :64], v[:, :, :64])
