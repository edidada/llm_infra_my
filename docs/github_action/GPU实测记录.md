# GPU 代码实测记录

> 本文件归档 `gpu/` 下 CUDA / Triton 代码在真实 NVIDIA GPU 上的手动实测结果（不在 GitHub Actions CPU CI 中运行）。

## 2026-12-29 · Google Colab · Tesla T4（免费档）

- **执行方式**：WSL 中 `colab run --gpu T4 --timeout 600 -s llm-infra-gpu gpu/colab/run_colab_oneshot.py`（一次性会话：新建 GPU VM → 执行 → **自动 stop 释放 VM**）
- **代码版本**：分支 `edidada/colab-gpu-test` @ `d74d315`
- **环境**：Tesla T4（compute_cap 7.5 → `ARCH=sm_75`，15360 MiB，driver 580.82.07）；CUDA 13.0（V13.0.88）；Python 3.13.18；torch 2.14.1+cu130；triton 3.8.0
- **会话清理**：`[colab] Session terminated.`，`colab sessions` 无残留，`colab usage` Usage rate 0.00/hr

### 结果总览

| 步骤 | 结论 | 关键输出 |
| --- | --- | --- |
| CUDA 编译 | ✅ PASS | `nvcc -O2 -std=c++17 -arch=sm_75 -o test_kernels ...` |
| CUDA 主机端测试 | ✅ PASS | `[PASS] vector_add max_abs_err=0`；`[PASS] row_softmax max_abs_err=3.72529e-09`；`[PASS] paged_attention_decode max_abs_err=2.68221e-07`；`ALL TESTS PASSED` |
| Triton 正确性测试 | ✅ PASS | `2 passed in 5.90s`（随机块表对比 PyTorch 参考 `max abs diff < 1e-3`；`seq_len=1` 输出等于 V） |
| decode 基准 | ✅ PASS | batch=4, seq_len=4096, head_dim=128, block_size=16, warmup=5, iters=20：`total_time_ms=125.458`，`avg_latency_ms=6.2729`，`tokens_per_sec=637.7`（T4 单头单序列教学 kernel，非性能结论） |

### 备注

- 本次验证直接使用了 Colab 预装的 torch 2.14.1 / triton 3.8.0（未安装 `gpu/requirements-gpu.txt` 中固定的 torch 2.16.0 / triton 3.9.0，避免重装破坏 Colab 环境）；`tl.range(0, seq_len)` 循环在 triton 3.8.0 下工作正常。
- 同轮 Kaggle 尝试：`kaggle kernels push` 提交私有 T4 Kernel（`enable_gpu: true`、`enable_internet: true`、元数据 `nvidiaTeslaT4`）正常，但免费 T4 队列长时间 `QUEUED`（>40 分钟，手机验证后重提仍排队）；同账号 CPU/联网探针 Kernel 25 秒内 `COMPLETE`，确认阻塞仅在 Kaggle GPU 排队。诊断用 Kernel（含测试 Kernel）均已删除，未消耗 GPU 配额。
- Colab 一键脚本与 Notebook 位于 `gpu/colab/`（`run_gpu_tests.sh`、`gpu_test_colab.ipynb`、`run_colab_oneshot.py`、`README.md`）。