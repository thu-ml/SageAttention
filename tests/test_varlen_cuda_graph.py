import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph capture requires a GPU")
def test_sageattn_varlen_cuda_graph():
    from sageattention import sageattn_varlen

    generator = torch.Generator(device="cuda").manual_seed(42)
    q, k, v = torch.randn(3, 256, 2, 64, device="cuda", dtype=torch.float16, generator=generator)
    cu_q = torch.tensor([0, 128, 256], dtype=torch.int32, device="cuda")
    cu_k = cu_q.clone()

    def run():
        return sageattn_varlen(q, k, v, cu_q, cu_k, 256, 256, is_causal=False)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()  # Compile the Triton kernels before capture.
    torch.cuda.current_stream().wait_stream(stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = run()

    # Splitting off a single token needs an extra scale block despite the fixed total.
    for q_split, k_split in [(128, 128), (1, 255), (192, 64)]:
        cu_q[1] = q_split
        cu_k[1] = k_split
        graph.replay()
        torch.testing.assert_close(output, run(), rtol=0, atol=0)
