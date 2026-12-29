# Colab GPU 验证（分支 `edidada/colab-gpu-test`）

## 方式一：直接打开 Notebook（推荐）

1. 在浏览器打开：
   `https://colab.research.google.com/github/edidada/llm_infra_my/blob/edidada/colab-gpu-test/gpu/colab/gpu_test_colab.ipynb`
2. 菜单 **代码执行程序 → 更改运行时类型 → 硬件加速器选 GPU**（免费 T4 即可；Pro 可选 L4 / A100）并保存。
3. 依次运行代码格（典型 T4 环境 1~2 分钟跑完）。

## 方式二：WSL `colab` CLI 一次性运行（跑完自动 stop，推荐自动化）

```bash
# WSL 中，在仓库根目录（先 checkout edidada/colab-gpu-test）
colab run --gpu T4 --timeout 600 -s llm-infra-gpu gpu/colab/run_colab_oneshot.py
```

- `colab run` = 新建 T4 VM → 执行 `run_colab_oneshot.py`（克隆本分支并运行 `run_gpu_tests.sh`，逐行流式打印输出）→ **无论成功失败都会自动 `colab stop` 释放 VM**，不留计费会话。
- 跑完可确认：`colab sessions`（应显示 No active sessions）与 `colab usage`（Usage rate 0.00/hr）。
- 实测结论归档在 [`docs/github_action/GPU实测记录.md`](../../docs/github_action/GPU实测记录.md)（2026-12-29 T4 全部通过）。

## 方式三：纯命令行（或自建 Colab 控制脚本）

```bash
!git clone -q --branch edidada/colab-gpu-test https://github.com/edidada/llm_infra_my.git /content/llm_infra_my
%cd /content/llm_infra_my
!bash gpu/colab/run_gpu_tests.sh
```

脚本会依次执行：

| 步骤 | 命令 | 通过标准 |
| --- | --- | --- |
| 环境检查 | `nvidia-smi` / `nvcc --version` / torch、triton 版本 | 能打印 GPU 信息即可 |
| CUDA 编译 + 测试 | `make -C gpu/cuda ARCH=sm_XX clean all && (cd gpu/cuda && ./test_kernels)` | 三个 `[PASS]` + `ALL TESTS PASSED` |
| Triton 正确性 | `python -m pytest gpu/triton -q` | `2 passed` |
| decode 基准 | `python gpu/benchmarks/bench_decode.py` | 输出 `avg_latency_ms` / `tokens_per_sec` |

`ARCH` 由脚本通过 `nvidia-smi --query-gpu=compute_cap` 自动换算（T4 → `sm_75`，L4 → `sm_89`，A100 → `sm_80`），无需手填。

## 参数覆盖

```bash
%env BENCH_BATCH=8
%env BENCH_SEQ_LEN=8192
%env BENCH_HEAD_DIM=128
!bash gpu/colab/run_gpu_tests.sh
```

其他可用环境变量：`REPO_DIR`、`BRANCH`、`REPORT_PATH`（默认 `/content/gpu_test_report_colab.md`）。

## 注意事项

- **依赖策略**：脚本只在 `triton` / `pytest` 缺失时才 `pip install`，不会重装 Colab 预装的 torch；**不要**直接 `pip install -r gpu/requirements-gpu.txt`。
- **本分支改了什么**：`gpu/triton/paged_attention.py` 的主循环由 `range(0, seq_len)` 改为 `tl.range(0, seq_len)`（新版 Triton 对动态上界循环更稳妥）；新增 `gpu/colab/` 一键脚本与 Notebook。
- **验证后留痕**：把生成的 `/content/gpu_test_report_colab.md` 内容贴回 issue/文档，或直接发回对话整理进 `gpu/README.md`。