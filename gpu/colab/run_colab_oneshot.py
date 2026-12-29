#!/usr/bin/env python3
"""Colab 一次性 GPU 验证脚本（配合 `colab run --gpu T4 gpu/colab/run_colab_oneshot.py`）。

`colab run` 的语义 = 新建 GPU VM + 在 VM 上执行本脚本 + 结束后自动 stop 释放 VM（无论成功失败都会清理）。
本脚本在 VM 上做的事：
  1) 打印 GPU 信息；
  2) 克隆分支 edidada/colab-gpu-test 到 /content/llm_infra_my；
  3) 执行 gpu/colab/run_gpu_tests.sh（CUDA 编译+测试 / Triton pytest / decode 基准）；
  4) 打印 /content/gpu_test_report_colab.md 全文，并把脚本退出码原样返回给 colab run。
"""

import os
import subprocess
import sys

REPO_URL = "https://github.com/edidada/llm_infra_my.git"
BRANCH = "edidada/colab-gpu-test"
REPO_DIR = "/content/llm_infra_my"
REPORT = "/content/gpu_test_report_colab.md"


def run(cmd: str) -> int:
    """在 VM 上执行 shell 命令，并逐行 print 到 stdout。

    注意：不能直接 subprocess.run 继承 stdout —— Colab 内核只把 Python 进程自身的
    stdout（iopub）回传给 CLI，子进程继承的 fd 不会出现在 `colab run` 输出里，
    还会导致 30s 无输出被判定超时。因此这里用 PIPE 逐行读取并 print(flush=True)。
    """
    print(f"\n$ {cmd}", flush=True)
    proc = subprocess.Popen(
        ["bash", "-c", cmd],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    print(f"[exit {rc}]", flush=True)
    return rc


def main() -> int:
    run("nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv,noheader || true")

    if not os.path.isdir(os.path.join(REPO_DIR, ".git")):
        rc = run(f"git clone -q --branch {BRANCH} {REPO_URL} {REPO_DIR}")
        if rc != 0:
            print(f"[colab-run] git clone 失败 (rc={rc})", flush=True)
            return 2

    rc = run(f"cd {REPO_DIR} && bash gpu/colab/run_gpu_tests.sh")

    if os.path.isfile(REPORT):
        print("\n===== gpu_test_report_colab.md =====", flush=True)
        with open(REPORT, encoding="utf-8") as f:
            print(f.read(), flush=True)
    else:
        print("[colab-run] 未生成报告文件", flush=True)

    return rc


if __name__ == "__main__":
    sys.exit(main())