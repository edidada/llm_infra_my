# GPU 实验代码（CUDA + Triton）

> ⚠️ **重要**：本目录下的代码**不参与任何 GitHub Actions CPU 工作流**，也未在 CI 中编译/运行。
> 它们是给有 NVIDIA GPU 的机器（如 AutoDL RTX PRO 6000）手动实测用的教学代码，请按本 README 在 GPU 机器上验证。

## 目录结构

| 路径 | 内容 | 运行方式 |
| --- | --- | --- |
| `cuda/` | 三个经典 CUDA kernel：向量加、行 softmax、Paged Attention decode（在线 softmax） + 主机端测试 | `make ARCH=sm_XX run` |
| `triton/` | Triton 版 Paged Attention decode kernel + pytest 测试 | `pytest gpu/triton -q` |
| `benchmarks/bench_decode.py` | 用 Triton kernel 做 decode 基准测试（batch / seq_len / head_dim 可调），`torch.cuda.Event` 计时 | `python gpu/benchmarks/bench_decode.py` |
| `requirements-gpu.txt` | GPU 环境依赖（版本均经 freshpin 固定） | `pip install -r gpu/requirements-gpu.txt` |

## 0. 环境检查

```bash
nvidia-smi
nvcc --version
nvidia-smi --query-gpu=compute_cap --format=csv,noheader   # 例如输出 12.0
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## 1. CUDA 部分（`gpu/cuda`）

```bash
cd gpu/cuda
# 把 compute cap 的小数点去掉：12.0 → sm_120，8.0 → sm_80，9.0 → sm_90
make ARCH=sm_120 run
```

- 编译产物 `test_kernels` 会依次测试 `vector_add`、`row_softmax`、`paged_attention_decode`，与 CPU 参考实现比较 `max_abs_err < 1e-4`，全部通过打印 `ALL TESTS PASSED` 且退出码为 0。
- 每个 kernel 的讲解见对应 `.cu` 文件顶部注释；`paged_attention.cu` 与仓库 C++/Python 版本使用同一套公式（缩放点积 `1/sqrt(head_dim)` + 在线 softmax）。

## 2. Triton 部分（`gpu/triton`）

```bash
pip install -r gpu/requirements-gpu.txt
pytest gpu/triton -q
```

- `test_paged_attention.py` 在无 CUDA 时会自动 `pytest.skip`，不会报错。
- 测试用 batch=2、不等长序列、打乱的物理块表，对比 Triton kernel 与 PyTorch 参考实现 `max abs diff < 1e-3`。

## 3. 基准脚本（`gpu/benchmarks`）

```bash
python gpu/benchmarks/bench_decode.py --batch 4 --seq-len 4096 --head-dim 128
```

输出平均单步延迟（ms）与吞吐（tokens/s，即每秒完成的 decode token 数）。

## 4. 常见问题

| 现象 | 处理 |
| --- | --- |
| `nvcc fatal: Unsupported gpu architecture` | 减小 `ARCH`，或升级 CUDA Toolkit 到支持该显卡的版本 |
| `CUDA error: no kernel image is available` | `ARCH` 与显卡算力不匹配，用 `nvidia-smi --query-gpu=compute_cap --format=csv,noheader` 重新确认 |
| Triton 报 `out of resource: shared memory` | 减小 `seq_len` 或换用更小的 `head_dim`，或改用 PyTorch 参考实现定位 |
| 显存不足 | 减小 `--batch` / `--seq-len` |

> GPU 机器多为按需租用，测试完成后直接释放实例即可；本目录代码不依赖仓库其他模块。