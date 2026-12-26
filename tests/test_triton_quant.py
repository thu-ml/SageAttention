"""SageAttention #423. Run pytest -q tests/test_triton_quant.py from the repo.

Alternatively set SAGEATTN_TRITON_DIR to its sageattention/triton directory.
No SageAttention extension build is needed. CUDA is the default device.
TRITON_INTERPRET=1 opts in to a CPU-only debugging run.

Masked loads without 'other' are undefined, so tail tests can pass on the
original kernels. Full zero blocks separately exercise division by zero.
"""

import importlib.util
import os
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
DEVICE = "cpu" if INTERPRET else "cuda"
DTYPE = torch.float16
HEAD_DIM = 64
EPS = 1e-7
LOG2E = 1.44269504
Q_FACTOR = HEAD_DIM**-0.5 * LOG2E
pytestmark = pytest.mark.skipif(
    not INTERPRET and not torch.cuda.is_available(), reason="CUDA required"
)


def _source_dir():
    override = os.environ.get("SAGEATTN_TRITON_DIR")
    if override:
        return Path(override).resolve()
    for root in (Path.cwd(), *Path(__file__).resolve().parents):
        path = root / "sageattention" / "triton"
        if (path / "quant_per_block.py").is_file():
            return path
    spec = importlib.util.find_spec("sageattention")
    if spec and spec.submodule_search_locations:
        return Path(next(iter(spec.submodule_search_locations))) / "triton"
    pytest.fail(
        "Set SAGEATTN_TRITON_DIR to the source directory with quant_per_block.py"
    )


@pytest.fixture(scope="module")
def kernels():
    # Bypass unrelated CUDA extensions and the attention dispatch in __init__.
    root = _source_dir()

    def load(name):
        spec = importlib.util.spec_from_file_location(name, root / (name + ".py"))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    return (
        load("quant_per_block").per_block_int8,
        load("quant_per_block_varlen").per_block_int8,
        load("quant_per_thread"),
    )


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(423)


def _rand(seq, b=1, h=4):
    return torch.randn(b, h, seq, HEAD_DIM, device=DEVICE, dtype=DTYPE)


def _round_half_away(x):
    return torch.trunc(x + torch.where(x >= 0, 0.5, -0.5)).to(torch.int8)


def _reference_block(x, blk, factor):
    """HND. Preserve the original scale for every nonzero block."""
    b, h, seq, d = x.shape
    padded = F.pad(x.float() * factor, (0, 0, 0, -seq % blk))
    blocks = padded.reshape(b, h, -1, blk, d)
    scale = blocks.abs().amax(dim=(3, 4)) / 127.0
    scale = torch.where(scale == 0, EPS, scale)
    quant = _round_half_away(blocks / scale[..., None, None])
    return quant.reshape(b, h, -1, d)[:, :, :seq], scale


def _assert_close_quant(values, scale, ref):
    expected, ref_scale = ref
    assert values.dtype == torch.int8 and values.shape == expected.shape
    assert torch.isfinite(scale).all() and (scale > 0).all()
    # An absolute tolerance of 1e-6 would hide errors at the 1e-7 scale.
    torch.testing.assert_close(scale, ref_scale, rtol=2e-6, atol=0)
    # GPU reciprocal rounding can move a value across a half-integer.
    torch.testing.assert_close(values.int(), expected.int(), rtol=0, atol=1)
    assert (values >= -127).all()


def _assert_zero(values, scale):
    assert torch.isfinite(scale).all() and (scale > 0).all()
    torch.testing.assert_close(scale, torch.full_like(scale, EPS), rtol=1e-6, atol=0)
    assert torch.count_nonzero(values).item() == 0


@pytest.mark.parametrize("seq", [1, 63, 64, 65, 100, 127, 128, 129, 200, 255])
def test_per_block_tail_length_scale_not_polluted(kernels, seq):
    q, k = _rand(seq), _rand(seq)
    qi, qs, ki, ks = kernels[0](q, k)
    _assert_close_quant(qi, qs, _reference_block(q, 128, Q_FACTOR))
    _assert_close_quant(ki, ks, _reference_block(k, 64, 1.0))


def test_per_block_tail_with_large_valid_values(kernels):
    q = _rand(129, h=2).fill_(0.125)
    k = _rand(65, h=2).fill_(0.125)
    q[:, :, -1, 0] = 8
    k[:, :, -1, 0] = -4
    qi, qs, ki, ks = kernels[0](q, k, sm_scale=1.0)
    _assert_close_quant(qi, qs, _reference_block(q, 128, LOG2E))
    _assert_close_quant(ki, ks, _reference_block(k, 64, 1.0))
    assert (qi[:, :, -1, 0] == 127).all()
    assert (ki[:, :, -1, 0] == -127).all()


def test_per_block_all_zero(kernels):
    # Full tiles isolate the zero guard from the masked-load behavior.
    q, k = _rand(128).zero_(), _rand(64).zero_()
    qi, qs, ki, ks = kernels[0](q, k)
    _assert_zero(qi, qs)
    _assert_zero(ki, ks)


def test_per_block_constant_k_after_mean_subtraction(kernels):
    q, k = _rand(100), _rand(64).fill_(1)
    _, _, ki, ks = kernels[0](q, k, km=k.mean(dim=2, keepdim=True))
    _assert_zero(ki, ks)


@pytest.mark.parametrize("value", [0.5, 2.0**-14], ids=["constant", "tiny_nonzero"])
def test_per_block_constant_nonzero(kernels, value):
    q = _rand(100, h=2).fill_(value)
    k = _rand(100, h=2).fill_(-value)
    qi, qs, ki, ks = kernels[0](q, k, sm_scale=1.0)
    _assert_close_quant(qi, qs, _reference_block(q, 128, LOG2E))
    _assert_close_quant(ki, ks, _reference_block(k, 64, 1.0))
    assert (qi == 127).all() and (ki == -127).all()


def test_per_block_dequant_reconstruction(kernels):
    q, k = _rand(129, b=2), _rand(100, b=2)
    q[:, :, 128:] *= 0.001
    k[:, :, 64:] *= 0.001
    qi, qs, ki, ks = kernels[0](q, k)
    for x, quant, scales, blk, factor in (
        (q, qi, qs, 128, Q_FACTOR),
        (k, ki, ks, 64, 1.0),
    ):
        step = scales.repeat_interleave(blk, dim=2)[:, :, : x.shape[2], None]
        error = (quant.float() * step - x.float() * factor).abs()
        assert (error <= 0.501 * step).all(), "rounding error exceeds half a local step"


def _offsets(lengths):
    return torch.tensor([0, *lengths], device=DEVICE).cumsum(0, dtype=torch.int32)


def _varlen_reference(x, lengths, blk, factor):
    values, scales, counts = [], [], []
    for seg in x.split(lengths, dim=0):
        qi, qs = _reference_block(seg.transpose(0, 1).unsqueeze(0), blk, factor)
        values.append(qi[0].transpose(0, 1))
        scales.append(qs[0].T)
        counts.append(qs.shape[-1])
    return torch.cat(values), torch.cat(scales), _offsets(counts).long()


@pytest.mark.parametrize("ql,kl", [([100, 37], [100, 37]), ([129, 37], [65, 128])])
def test_varlen_tail_lengths_not_polluted(kernels, ql, kl):
    q = torch.randn(sum(ql), 4, HEAD_DIM, device=DEVICE, dtype=DTYPE)
    k = torch.randn(sum(kl), 2, HEAD_DIM, device=DEVICE, dtype=DTYPE)
    # Mixing the next sequence into the first tail would inflate its scale.
    q[ql[0] :] *= 64
    k[kl[0] :] *= 64
    qi, qs, ki, ks, cq, ck = kernels[1](
        q, k, _offsets(ql), _offsets(kl), max(ql), max(kl)
    )
    for x, lens, blk, factor, quant, scale, cu in (
        (q, ql, 128, Q_FACTOR, qi, qs, cq),
        (k, kl, 64, 1.0, ki, ks, ck),
    ):
        expected, ref_scale, ref_cu = _varlen_reference(x, lens, blk, factor)
        torch.testing.assert_close(cu, ref_cu, rtol=0, atol=0)
        _assert_close_quant(quant, scale, (expected, ref_scale))


def test_varlen_zero_and_constant(kernels):
    q = torch.zeros(165, 2, HEAD_DIM, device=DEVICE, dtype=DTYPE)
    k = torch.zeros(101, 2, HEAD_DIM, device=DEVICE, dtype=DTYPE)
    q[128:] = 0.5
    k[64:] = -0.25
    qi, qs, ki, ks, _, _ = kernels[1](
        q, k, _offsets([128, 37]), _offsets([64, 37]), 128, 64
    )
    _assert_zero(qi[:128], qs[:1])
    _assert_zero(ki[:64], ks[:1])
    _assert_close_quant(
        qi[128:], qs[1:], _varlen_reference(q[128:], [37], 128, Q_FACTOR)[:2]
    )
    _assert_close_quant(ki[64:], ks[1:], _varlen_reference(k[64:], [37], 64, 1.0)[:2])
    assert (qi[128:] == 127).all() and (ki[64:] == -127).all()


def _reference_per_thread(x, is_q, limit=127):
    """Match the wrapper's full block grid, including completely empty warps."""
    b, h, seq, d = x.shape
    block, warp, groups = (128, 32, 8) if is_q else (64, 64, 4)
    padded = F.pad(x.float(), (0, 0, 0, -seq % block))
    # Each group selects 1 Q row or 2 adjacent K rows from every 8 rows.
    lanes = padded.reshape(b, h, -1, warp // 8, groups, 8 // groups, d)
    scale = lanes.abs().amax(dim=(3, 5, 6)) / limit + EPS
    quant = _round_half_away(lanes / scale[:, :, :, None, :, None, None])
    return quant.reshape(b, h, -1, d)[:, :, :seq], scale.flatten(2)


@pytest.mark.parametrize("seq", [1, 37, 65, 100, 127, 128, 129, 200])
def test_per_thread_tail_length_scale_not_polluted(kernels, seq):
    q, k = _rand(seq), _rand(seq)
    qi, qs, ki, ks = kernels[2].per_thread_int8(q, k)
    _assert_close_quant(qi, qs, _reference_per_thread(q, True))
    _assert_close_quant(ki, ks, _reference_per_thread(k, False))


def test_per_thread_all_zero_and_constant(kernels):
    q, k = _rand(100, h=2).zero_(), _rand(100, h=2).fill_(1)
    qi, qs, ki, ks = kernels[2].per_thread_int8(q, k, km=k.mean(dim=2, keepdim=True))
    _assert_zero(qi, qs)
    _assert_zero(ki, ks)


def test_per_thread_constant_nonzero(kernels):
    q, k = _rand(100, h=2).fill_(0.5), _rand(100, h=2).fill_(-0.25)
    qi, qs, ki, ks = kernels[2].per_thread_int8(q, k)
    _assert_close_quant(qi, qs, _reference_per_thread(q, True))
    _assert_close_quant(ki, ks, _reference_per_thread(k, False))
    assert (qi == 127).all() and (ki == -127).all()


@pytest.mark.parametrize("is_q", [True, False], ids=["query", "key"])
def test_per_thread_int4_tail(kernels, is_q):
    # The int8 wrapper never launches these kernels. Their codes use int8
    # containers. The K length leaves the last row pair incomplete.
    mod = kernels[2]
    if is_q:
        kernel = mod.quant_query_per_thread_int4_kernel
        seq, warp, slots = 129, 32, 64
    else:
        kernel = mod.quant_key_per_thread_int4_kernel
        seq, warp, slots = 65, 64, 8
    x = _rand(seq, h=2).contiguous()
    values = torch.empty_like(x, dtype=torch.int8)
    scale = torch.empty(*x.shape[:2], slots, device=DEVICE, dtype=torch.float32)
    kernel[(slots, x.shape[1], x.shape[0])](
        x,
        values,
        scale,
        seq,
        *x.stride()[:3],
        *values.stride()[:3],
        *scale.stride()[:2],
        C=HEAD_DIM,
        BLK=warp,
    )
    _assert_close_quant(values, scale, _reference_per_thread(x, is_q, limit=7))
    assert ((values >= -7) & (values <= 7)).all()
