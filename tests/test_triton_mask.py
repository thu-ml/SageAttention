import unittest

import torch
import torch.nn.functional as F


@unittest.skipUnless(torch.cuda.is_available(), "Triton attention requires CUDA")
class TestTritonMask(unittest.TestCase):
    def test_mixed_rows(self):
        from sageattention import sageattn_qk_int8_pv_fp16_triton

        q = torch.ones(1, 1, 128, 64, device="cuda", dtype=torch.float16)
        k = torch.ones_like(q)
        v = torch.full_like(q, 2)
        v[:, :, 64:] = 6
        keep = torch.ones(128, 128, device="cuda", dtype=torch.bool)
        keep[1] = False
        keep[2, :64] = False
        keep[3, 64:] = False
        bias = torch.zeros_like(keep, dtype=q.dtype).masked_fill_(~keep, -torch.inf)

        for mask in (keep, bias):
            with self.subTest(dtype=mask.dtype):
                out, lse = sageattn_qk_int8_pv_fp16_triton(
                    q, k, v, attn_mask=mask, smooth_k=False, return_lse=True
                )
                expected = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
                torch.testing.assert_close(out, expected)
                # Every allowed key has the same scaled score of 8.
                expected_lse = 8 + keep.sum(dim=-1).float().log()
                torch.testing.assert_close(lse[0, 0], expected_lse)

    def test_large_negative_score_in_partial_block(self):
        from sageattention import sageattn_qk_int8_pv_fp16_triton

        q = torch.full((1, 1, 2, 64), 512, device="cuda", dtype=torch.float16)
        k = torch.full((1, 1, 65, 64), -512, device="cuda", dtype=q.dtype)
        v = torch.full_like(k, 2)
        v[:, :, -1] = 6
        # Row 0 keeps the first tile active. Row 1 can attend only to the last key.
        k[:, :, :64] = 512
        keep = torch.ones(2, 65, device="cuda", dtype=torch.bool)
        keep[1, :64] = False
        out = sageattn_qk_int8_pv_fp16_triton(q, k, v, attn_mask=keep, smooth_k=False)
        torch.testing.assert_close(out, F.scaled_dot_product_attention(q, k, v, attn_mask=keep))
