# Kaggle GPU 验证（分支 `edidada/kaggle-gpu-test`）

## 方式一：导入 Notebook（推荐）

1. Kaggle → **Code → New Notebook**，然后 **File → Import Notebook → GitHub URL**，粘贴：
   `https://github.com/edidada/llm_infra_my/blob/edidada/kaggle-gpu-test/gpu/kaggle/gpu_test_kaggle.ipynb`
   （也可以直接下载该 `.ipynb` 后在本地上传。）
2. 右侧 **Settings**：
   - **Accelerator**：`GPU T4 x2`（推荐；不要选 P100，算力 sm_60，Triton 支持差）；
   - **Internet**：打开（`git clone` 及缺失依赖补装需要）。
3. 依次运行代码格（典型 T4 环境 1~2 分钟跑完）。

## 方式二：纯命令行（Notebook 中手动执行）

```bash
!git clone -q --branch edidada/kaggle-gpu-test https://github.com/edidada/llm_infra_my.git /kaggle/working/llm_infra_my
%cd /kaggle/working/llm_infra_my
!bash gpu/kaggle/run_gpu_tests.sh
```

脚本会依次执行：

| 步骤 | 命令 | 通过标准 |
| --- | --- | --- |
| 联网检查 + 环境 | `curl -I https://github.com`、`nvidia-smi`、`nvcc --version`、torch / triton 版本 | 能打印 GPU 信息即可 |
| CUDA 编译 + 测试 | `make -C gpu/cuda ARCH=sm_XX clean all && (cd gpu/cuda && ./test_kernels)` | 三个 `[PASS]` + `ALL TESTS PASSED` |
| Triton 正确性 | `python -m pytest gpu/triton -q` | `2 passed` |
| decode 基准 | `python gpu/benchmarks/bench_decode.py` | 输出 `avg_latency_ms` / `tokens_per_sec` |

`ARCH` 由脚本通过 `nvidia-smi --query-gpu=compute_cap` 自动换算（T4 → `sm_75`），无需手填。

## 与 Colab 分支的差异

| 项目 | Colab（`edidada/colab-gpu-test`） | Kaggle（`edidada/kaggle-gpu-test`，本分支） |
| --- | --- | --- |
| 默认仓库目录 | `/content/llm_infra_my` | `/kaggle/working/llm_infra_my` |
| 报告路径 | `/content/gpu_test_report_colab.md` | `/kaggle/working/gpu_test_report_kaggle.md` |
| 联网 | 默认可用 | 必须在 Settings 手动打开 Internet |
| 脚本额外检查 | 无 | 先 `curl -I https://github.com` 检测联网，失败给出明确指引 |
| 加速器 | T4 / L4 / A100 | T4 x2（不推荐 P100） |

## 参数覆盖

```bash
%env BENCH_BATCH=8
%env BENCH_SEQ_LEN=8192
%env BENCH_HEAD_DIM=128
!bash gpu/kaggle/run_gpu_tests.sh
```

其他可用环境变量：`REPO_DIR`、`BRANCH`、`REPORT_PATH`。

## 注意事项

- **依赖策略**：脚本只在 `triton` / `pytest` 缺失时才 `pip install`，不会重装 Kaggle 预装的 torch；**不要**直接 `pip install -r gpu/requirements-gpu.txt`。
- **本分支改了什么**：`gpu/triton/paged_attention.py` 的主循环由 `range(0, seq_len)` 改为 `tl.range(0, seq_len)`；新增 `gpu/kaggle/` 一键脚本与 Notebook。
- **验证后留痕**：把生成的 `/kaggle/working/gpu_test_report_kaggle.md` 内容发回对话，可整理进 `gpu/README.md` 与 `docs/github_action/`。