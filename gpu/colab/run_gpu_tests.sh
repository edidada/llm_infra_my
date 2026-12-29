#!/usr/bin/env bash
# Colab GPU 一键验证脚本（分支 edidada/colab-gpu-test）
#
# 依次执行：
#   1) 环境检查（GPU / nvcc / torch / triton）
#   2) CUDA 三个 kernel：编译 + 主机端测试（与 CPU 参考对比，ALL TESTS PASSED）
#   3) Triton Paged Attention decode：pytest 正确性测试
#   4) decode 基准脚本：输出平均延迟与 tokens/s
#
# 用法（在 Colab 代码格中）：
#   !bash gpu/colab/run_gpu_tests.sh
# 可通过环境变量覆盖：REPO_DIR / BRANCH / REPORT_PATH / BENCH_BATCH / BENCH_SEQ_LEN / BENCH_HEAD_DIM

set -uo pipefail

REPO_URL="${REPO_URL:-https://github.com/edidada/llm_infra_my.git}"
BRANCH="${BRANCH:-edidada/colab-gpu-test}"
REPO_DIR="${REPO_DIR:-/content/llm_infra_my}"
REPORT_PATH="${REPORT_PATH:-/content/gpu_test_report_colab.md}"
BENCH_BATCH="${BENCH_BATCH:-4}"
BENCH_SEQ_LEN="${BENCH_SEQ_LEN:-4096}"
BENCH_HEAD_DIM="${BENCH_HEAD_DIM:-128}"

FAILED=0
mkdir -p "$(dirname "$REPORT_PATH")" 2>/dev/null || true
: > "$REPORT_PATH"

log() { echo "$@" | tee -a "$REPORT_PATH"; }

run_step() {
  local name="$1"
  shift
  log ""
  log "## $name"
  log '```text'
  "$@" 2>&1 | tee -a "$REPORT_PATH"
  local rc=${PIPESTATUS[0]}
  log '```'
  if [ "$rc" -ne 0 ]; then
    log "结果: **FAIL** (exit $rc)"
    FAILED=1
  else
    log "结果: **PASS**"
  fi
  return 0
}

log "# GPU 验证报告（Colab，分支 $BRANCH）"
log "- 时间(UTC): $(date -u +%Y-%m-%dT%H:%M:%SZ)"

# ---------- 0) GPU 是否存在 ----------
if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi >/dev/null 2>&1; then
  log "未检测到 NVIDIA GPU。请在 Colab 菜单：代码执行程序 → 更改运行时类型 → 硬件加速器选 GPU（免费 T4 即可）。"
  exit 2
fi

# ---------- 1) 准备仓库 ----------
if [ ! -d "$REPO_DIR/.git" ]; then
  if ! git clone -q --branch "$BRANCH" "$REPO_URL" "$REPO_DIR"; then
    log "git clone 失败：请确认当前分支 $BRANCH 已推送到 $REPO_URL"
    exit 2
  fi
fi
cd "$REPO_DIR" || exit 2

GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
COMPUTE_CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d ' ')
ARCH="sm_${COMPUTE_CAP//./}"
log "- CPU 上无法编译，本脚本运行在 Colab GPU 运行时"
log "- GPU: ${GPU_NAME}（compute_cap=${COMPUTE_CAP} → ARCH=${ARCH}）"
log "- 仓库: ${REPO_DIR} @ $(git rev-parse --short HEAD)（$(git branch --show-current)）"

# ---------- 2) 依赖检查（缺失才装，尽量不动 Colab 预装环境） ----------
if ! python -c "import triton" >/dev/null 2>&1; then
  run_step "安装 Triton（Colab 预装缺失时的兜底）" python -m pip install -q triton
fi
if ! python -c "import pytest" >/dev/null 2>&1; then
  run_step "安装 pytest" python -m pip install -q pytest
fi

run_step "环境信息（nvidia-smi / nvcc / torch / triton）" bash -c '
  nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv
  nvcc --version | tail -2
  python -c "import torch, triton, sys; print(\"python\", sys.version.split()[0], \"| torch\", torch.__version__, \"cuda\", torch.version.cuda, \"| triton\", triton.__version__, \"| cuda_available\", torch.cuda.is_available())"
'

# ---------- 3) CUDA 三个 kernel ----------
run_step "CUDA 编译（make ARCH=$ARCH）" make -C gpu/cuda ARCH="$ARCH" clean all
run_step "CUDA 主机端测试（./test_kernels）" bash -c 'cd gpu/cuda && ./test_kernels'

# ---------- 4) Triton 正确性测试 ----------
run_step "Triton pytest（gpu/triton）" python -m pytest gpu/triton -q

# ---------- 5) decode 基准 ----------
run_step "decode 基准（batch=$BENCH_BATCH seq_len=$BENCH_SEQ_LEN head_dim=$BENCH_HEAD_DIM）" \
  python gpu/benchmarks/bench_decode.py --batch "$BENCH_BATCH" --seq-len "$BENCH_SEQ_LEN" --head-dim "$BENCH_HEAD_DIM"

log ""
if [ "$FAILED" -eq 0 ]; then
  log "# 总结论：全部通过 ✅"
else
  log "# 总结论：存在失败 ❌（查看上面标记 FAIL 的步骤）"
fi
log "报告已保存到：$REPORT_PATH"
exit "$FAILED"