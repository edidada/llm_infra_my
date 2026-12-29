#!/usr/bin/env bash
# Kaggle GPU 一键验证脚本（分支 edidada/kaggle-gpu-test）
#
# Kaggle 与 Colab 的差异：
#   - 工作目录在 /kaggle/working 下（默认克隆到 /kaggle/working/llm_infra_my）
#   - 默认禁止联网：需要右侧 Settings → Internet 打开，才能 git clone / pip install
#   - 预装 torch，但 triton / pytest 可能需要补装（本脚本仅在缺失时安装）
#   - 加速器推荐 T4 x2（compute cap 7.5 → ARCH=sm_75）；P100 为 sm_60，Triton 支持较弱不推荐
#
# 用法（在 Kaggle Notebook 代码格中）：
#   !bash gpu/kaggle/run_gpu_tests.sh
# 可通过环境变量覆盖：REPO_DIR / BRANCH / REPORT_PATH / BENCH_BATCH / BENCH_SEQ_LEN / BENCH_HEAD_DIM

set -uo pipefail

REPO_URL="${REPO_URL:-https://github.com/edidada/llm_infra_my.git}"
BRANCH="${BRANCH:-edidada/kaggle-gpu-test}"
REPO_DIR="${REPO_DIR:-/kaggle/working/llm_infra_my}"
REPORT_PATH="${REPORT_PATH:-/kaggle/working/gpu_test_report_kaggle.md}"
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

log "# GPU 验证报告（Kaggle，分支 $BRANCH）"
log "- 时间(UTC): $(date -u +%Y-%m-%dT%H:%M:%SZ)"

# ---------- 0) GPU 是否存在 ----------
if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi >/dev/null 2>&1; then
  log "未检测到 NVIDIA GPU。请在 Kaggle 右侧 Settings → Accelerator 选择 GPU（推荐 T4 x2），保存后重新运行。"
  exit 2
fi

# ---------- 1) 准备仓库（Kaggle 需先开启 Internet） ----------
if [ ! -d "$REPO_DIR/.git" ]; then
  if ! curl -sSf --max-time 15 -I https://github.com >/dev/null 2>&1; then
    log "无法访问 github.com：Kaggle 右侧 Settings → Internet 打开联网后重试；"
    log "若无法联网，可修改 gpu/kaggle/run_gpu_tests.sh 的 REPO_DIR 指向手动上传解压后的仓库目录，并跳过本段 clone。"
    exit 2
  fi
  if ! git clone -q --branch "$BRANCH" "$REPO_URL" "$REPO_DIR"; then
    log "git clone 失败：请确认分支 $BRANCH 已推送到 $REPO_URL"
    exit 2
  fi
fi
cd "$REPO_DIR" || exit 2

GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
COMPUTE_CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d ' ')
ARCH="sm_${COMPUTE_CAP//./}"
log "- GPU: ${GPU_NAME}（compute_cap=${COMPUTE_CAP} → ARCH=${ARCH}）"
log "- 仓库: ${REPO_DIR} @ $(git rev-parse --short HEAD)（$(git branch --show-current)）"

# ---------- 2) 依赖（缺失才装，尽量不动 Kaggle 预装环境） ----------
if ! python -c "import triton" >/dev/null 2>&1; then
  run_step "安装 Triton（Kaggle 镜像缺失时的兜底）" python -m pip install -q triton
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