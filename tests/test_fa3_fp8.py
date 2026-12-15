import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FA3 wrapper expects CUDA tensors")
@pytest.mark.parametrize("zero_input", range(3))
def test_fa3_fp8_zero_input(monkeypatch, zero_input):
    from sageattention import fa3_wrapper

    def check_inputs(q, k, v, *, descale_q, descale_k, descale_v, **kwargs):
        for tensor, scale in zip((q, k, v), (descale_q, descale_k, descale_v)):
            assert torch.isfinite(tensor.float()).all()
            assert scale > 0
        assert (q, k, v)[zero_input].float().count_nonzero() == 0
        return (q.float(),)

    monkeypatch.setattr(fa3_wrapper, "FA3_ENABLED", True)
    monkeypatch.setattr(fa3_wrapper, "flash_attn_func_v3", check_inputs, raising=False)
    inputs = torch.ones(3, 1, 2, 32, 64, dtype=torch.float16, device="cuda")
    inputs[zero_input].zero_()
    fa3_wrapper.fa3_fp8(*inputs)
