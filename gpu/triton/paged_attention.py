"""Triton 版 Paged Attention decode（单头、batch 维并行）。

与仓库其他语言的版本公式一致：
    score(pos) = dot(q, k[pos]) / sqrt(head_dim)
    out = sum_pos softmax(score)_pos * v[pos]

Triton 的核心心智模型：
  - 你写的是“一个 program（≈ 一个 CUDA block）如何处理一块数据”；
  - 通过 program_id 区分不同的 program（这里 program_id(0) 就是 batch 下标）；
  - 不需要手动写 __syncthreads 和共享内存，tl.load / tl.store / tl.sum 由编译器映射到硬件。
"""

import math

import torch
import triton
import triton.language as tl


@triton.jit
def paged_attention_decode_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    out_ptr,
    block_table_ptr,
    seq_lens_ptr,
    stride_q_b,
    stride_q_d,
    stride_k_b,
    stride_k_s,
    stride_k_d,
    stride_v_b,
    stride_v_s,
    stride_v_d,
    stride_o_b,
    stride_o_d,
    stride_bt_b,
    stride_bt_s,
    sm_scale,
    block_size: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)  # 当前处理 batch 中的第 pid 条序列
    seq_len = tl.load(seq_lens_ptr + pid)

    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < HEAD_DIM
    q = tl.load(q_ptr + pid * stride_q_b + offs_d * stride_q_d, mask=mask_d, other=0.0)
    q = q.to(tl.float32)

    # online softmax 状态：running max / running sum / 未归一化输出
    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros([BLOCK_D], dtype=tl.float32)

    for pos in tl.range(0, seq_len):
        logical_block = pos // block_size
        block_offset = pos % block_size
        phys_block = tl.load(block_table_ptr + pid * stride_bt_b + logical_block * stride_bt_s)

        k_ptrs = k_cache_ptr + phys_block * stride_k_b + block_offset * stride_k_s + offs_d * stride_k_d
        k = tl.load(k_ptrs, mask=mask_d, other=0.0).to(tl.float32)
        score = tl.sum(q * k, axis=0) * sm_scale

        m_new = tl.maximum(m_i, score)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(score - m_new)
        l_i = l_i * alpha + p

        v_ptrs = v_cache_ptr + phys_block * stride_v_b + block_offset * stride_v_s + offs_d * stride_v_d
        v = tl.load(v_ptrs, mask=mask_d, other=0.0).to(tl.float32)
        acc = acc * alpha + p * v
        m_i = m_new

    out = acc / l_i
    tl.store(out_ptr + pid * stride_o_b + offs_d * stride_o_d, out, mask=mask_d)


def paged_attention_decode(query, k_cache, v_cache, block_tables, seq_lens, block_size):
    """启动 Triton paged attention decode kernel。

    参数：
        query:        [batch, head_dim] float 张量（CUDA）
        k_cache:      [num_blocks, block_size, head_dim] float 张量（CUDA）
        v_cache:      [num_blocks, block_size, head_dim] float 张量（CUDA）
        block_tables: [batch, max_blocks_per_seq] int32 张量（CUDA），逻辑块 → 物理块
        seq_lens:     [batch] int32 张量（CUDA），每条序列的有效 token 数
        block_size:   int，每个物理块能放的 token 数

    返回：
        out: [batch, head_dim] float32 张量（CUDA）
    """
    assert query.is_cuda, "query must be a CUDA tensor"
    assert query.dim() == 2, "query must be [batch, head_dim]"
    assert k_cache.dim() == 3 and v_cache.dim() == 3
    assert k_cache.shape[1] == block_size and k_cache.shape[2] == query.shape[1]
    assert block_tables.dim() == 2 and block_tables.shape[0] == query.shape[0]
    assert seq_lens.dim() == 1 and seq_lens.shape[0] == query.shape[0]

    query = query.contiguous()
    k_cache = k_cache.contiguous()
    v_cache = v_cache.contiguous()
    block_tables = block_tables.contiguous().to(torch.int32)
    seq_lens = seq_lens.contiguous().to(torch.int32)

    batch, head_dim = query.shape
    out = torch.empty((batch, head_dim), device=query.device, dtype=torch.float32)

    BLOCK_D = triton.next_power_of_2(head_dim)
    grid = (batch,)
    paged_attention_decode_kernel[grid](
        query,
        k_cache,
        v_cache,
        out,
        block_tables,
        seq_lens,
        query.stride(0),
        query.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        out.stride(0),
        out.stride(1),
        block_tables.stride(0),
        block_tables.stride(1),
        1.0 / math.sqrt(head_dim),
        block_size=block_size,
        HEAD_DIM=head_dim,
        BLOCK_D=BLOCK_D,
    )
    return out