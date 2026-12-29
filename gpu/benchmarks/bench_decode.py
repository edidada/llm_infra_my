"""decode 基准脚本：用 Triton paged attention kernel 做单步 decode，统计延迟与吞吐。

用法示例（GPU 机器上）：
    python gpu/benchmarks/bench_decode.py --batch 4 --seq-len 4096 --head-dim 128
    python gpu/benchmarks/bench_decode.py --batch 1 --seq-len 8192 --iters 50

指标说明：
    avg_latency_ms  —— 单个 decode 步骤（batch 条序列各生成 1 个 token）的平均耗时
    tokens_per_sec  —— 每秒完成的 decode token 数 = batch * iters / 总耗时(秒)
"""

import argparse
import os
import sys

import torch

# 仓库里 gpu/ 不是安装好的 Python 包，这里手动把 gpu/triton 加进 sys.path
REPO_GPU_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_GPU_DIR, "triton"))

from paged_attention import paged_attention_decode  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description="Triton paged attention decode benchmark")
    parser.add_argument("--batch", type=int, default=4, help="并发序列数（batch size）")
    parser.add_argument("--seq-len", type=int, default=4096, help="每条序列的 KV 长度（token 数）")
    parser.add_argument("--head-dim", type=int, default=128, help="注意力头维度")
    parser.add_argument("--block-size", type=int, default=16, help="每个 KV 物理块容纳的 token 数")
    parser.add_argument("--warmup", type=int, default=5, help="预热迭代次数（不计时）")
    parser.add_argument("--iters", type=int, default=20, help="计时迭代次数")
    return parser.parse_args()


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        print("CUDA is not available; this benchmark requires an NVIDIA GPU.")
        sys.exit(2)

    device = "cuda"
    torch.manual_seed(0)
    blocks_per_seq = (args.seq_len + args.block_size - 1) // args.block_size
    num_blocks = args.batch * blocks_per_seq
    head_dim = args.head_dim

    query = torch.randn(args.batch, head_dim, device=device, dtype=torch.float32)
    k_cache = torch.randn(num_blocks, args.block_size, head_dim, device=device, dtype=torch.float32)
    v_cache = torch.randn(num_blocks, args.block_size, head_dim, device=device, dtype=torch.float32)
    block_tables = torch.arange(num_blocks, device=device, dtype=torch.int32).reshape(
        args.batch, blocks_per_seq
    )
    seq_lens = torch.full((args.batch,), args.seq_len, device=device, dtype=torch.int32)

    print(
        f"device={torch.cuda.get_device_name(0)} batch={args.batch} seq_len={args.seq_len} "
        f"head_dim={head_dim} block_size={args.block_size} warmup={args.warmup} iters={args.iters}"
    )

    for _ in range(args.warmup):
        paged_attention_decode(query, k_cache, v_cache, block_tables, seq_lens, args.block_size)
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(args.iters):
        paged_attention_decode(query, k_cache, v_cache, block_tables, seq_lens, args.block_size)
    end.record()
    torch.cuda.synchronize()

    elapsed_ms = start.elapsed_time(end)
    avg_latency_ms = elapsed_ms / args.iters
    tokens_per_sec = args.batch * args.iters / (elapsed_ms / 1000.0)

    print(f"total_time_ms={elapsed_ms:.3f}")
    print(f"avg_latency_ms={avg_latency_ms:.4f}")
    print(f"tokens_per_sec={tokens_per_sec:.1f}")


if __name__ == "__main__":
    main()