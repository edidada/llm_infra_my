"""Triton Paged Attention decode 的正确性测试（需要 NVIDIA GPU）。

运行：pytest gpu/triton -q
无 CUDA 环境自动 skip，因此不会在普通 CPU 机器上报错。
"""

import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from paged_attention import paged_attention_decode  # noqa: E402

cuda_required = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")


def reference_paged_attention(query, k_cache, v_cache, block_tables, seq_lens, block_size):
    """纯 PyTorch 参考实现：按 block_tables 取出每条序列的 K/V，再做缩放点积注意力。"""
    batch, head_dim = query.shape
    out = torch.zeros((batch, head_dim), dtype=torch.float32, device=query.device)
    scale = 1.0 / math.sqrt(head_dim)
    for b in range(batch):
        length = int(seq_lens[b].item())
        keys = []
        values = []
        for pos in range(length):
            phys = int(block_tables[b, pos // block_size].item())
            offset = pos % block_size
            keys.append(k_cache[phys, offset].float())
            values.append(v_cache[phys, offset].float())
        k = torch.stack(keys, dim=0)  # [seq_len, head_dim]
        v = torch.stack(values, dim=0)
        scores = (k @ query[b].float()) * scale
        probs = torch.softmax(scores, dim=0)
        out[b] = probs @ v
    return out


@cuda_required
def test_paged_attention_decode_matches_reference():
    torch.manual_seed(20261229)
    device = "cuda"
    batch = 2
    block_size = 16
    head_dim = 64
    num_blocks = 16
    # 两条不等长序列，共需 ceil(10/16)+ceil(45/16) = 1 + 3 = 4 个物理块
    seq_lens = torch.tensor([10, 45], dtype=torch.int32, device=device)
    max_blocks_per_seq = (int(seq_lens.max().item()) + block_size - 1) // block_size

    # 物理块表“打乱”：故意不使用连续块，验证逻辑位置 → 物理块的映射正确
    perm = torch.randperm(num_blocks, device=device, dtype=torch.int32)
    block_tables = perm[: batch * max_blocks_per_seq].reshape(batch, max_blocks_per_seq)

    query = torch.randn(batch, head_dim, device=device, dtype=torch.float32)
    k_cache = torch.randn(num_blocks, block_size, head_dim, device=device, dtype=torch.float32)
    v_cache = torch.randn(num_blocks, block_size, head_dim, device=device, dtype=torch.float32)

    triton_out = paged_attention_decode(query, k_cache, v_cache, block_tables, seq_lens, block_size)
    ref_out = reference_paged_attention(query, k_cache, v_cache, block_tables, seq_lens, block_size)

    max_abs_diff = (triton_out - ref_out).abs().max().item()
    assert max_abs_diff < 1e-3, f"max abs diff too large: {max_abs_diff}"


@cuda_required
def test_paged_attention_single_token_equals_v():
    """seq_len = 1 时 softmax 权重恒为 1，输出应等于该位置（物理块 3，偏移 2）的 V 向量。"""
    device = "cuda"
    block_size = 8
    head_dim = 32
    num_blocks = 5
    query = torch.randn(1, head_dim, device=device)
    k_cache = torch.randn(num_blocks, block_size, head_dim, device=device)
    v_cache = torch.randn(num_blocks, block_size, head_dim, device=device)
    block_tables = torch.tensor([[3]], dtype=torch.int32, device=device)
    seq_lens = torch.tensor([1], dtype=torch.int32, device=device)

    out = paged_attention_decode(query, k_cache, v_cache, block_tables, seq_lens, block_size)
    expected = v_cache[3, 0].float()
    assert (out[0] - expected).abs().max().item() < 1e-4