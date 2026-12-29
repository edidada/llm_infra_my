#!/usr/bin/env bash
# 用 Kaggle CLI 把 gpu/kaggle/gpu_test_kaggle.ipynb 提交成 GPU Kernel（T4 x2 + 联网），
# 轮询直到运行结束，并把 /kaggle/working 的输出（含 gpu_test_report_kaggle.md）下载回来。
#
# 前置（见 D:\develops\git\github\kaggle_scripts\README.md）：
#   1) WSL 已安装 kaggle CLI（pipx install kaggle），默认路径 ~/.local/bin/kaggle
#   2) 凭据已放到 ~/.kaggle/kaggle.json（权限 600），或设置环境变量 KAGGLE_USERNAME / KAGGLE_KEY
#
# 用法（在 WSL 中）：
#   bash gpu/kaggle/run_on_kaggle_cli.sh
# 可选环境变量：KAGGLE_BIN / KERNEL_SLUG / POLL_INTERVAL / WORK_DIR

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KAGGLE_BIN="${KAGGLE_BIN:-$HOME/.local/bin/kaggle}"
KERNEL_SLUG="${KERNEL_SLUG:-llm-infra-gpu-test}"
POLL_INTERVAL="${POLL_INTERVAL:-15}"
MAX_WAIT_SECONDS="${MAX_WAIT_SECONDS:-3600}"
WORK_DIR="${WORK_DIR:-/tmp/llm_infra_kaggle_push}"
NOTEBOOK_SRC="$SCRIPT_DIR/gpu_test_kaggle.ipynb"

die() { echo "[kaggle-cli] ERROR: $*" >&2; exit 1; }
info() { echo "[kaggle-cli] $*"; }

# ---------- 0) 前置检查 ----------
[ -x "$KAGGLE_BIN" ] || die "未找到 kaggle CLI：$KAGGLE_BIN（在 WSL 执行 pipx install kaggle 后重试）"
[ -f "$NOTEBOOK_SRC" ] || die "未找到 Notebook：$NOTEBOOK_SRC"

USERNAME="${KAGGLE_USERNAME:-}"
if [ -z "$USERNAME" ]; then
  # 新版 Kaggle CLI 2.x 支持 ~/.kaggle/access_token（KGAT_ 令牌），`config view` 会显示当前用户名
  USERNAME="$("$KAGGLE_BIN" config view 2>/dev/null | sed -n 's/^- username: //p' | head -1)"
fi
if [ -z "$USERNAME" ]; then
  CRED="${KAGGLE_CONFIG_DIR:-$HOME/.kaggle}/kaggle.json"
  [ -f "$CRED" ] || die "无法获取 Kaggle 用户名：请配置 ~/.kaggle/access_token 或 ~/.kaggle/kaggle.json（见 kaggle_scripts/README.md），或设置 KAGGLE_USERNAME。"
  USERNAME="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["username"])' "$CRED")"
fi
[ -n "$USERNAME" ] || die "无法从凭据中取得 Kaggle 用户名（请检查 KAGGLE_USERNAME 或 kaggle.json）"

KERNEL_ID="${USERNAME}/${KERNEL_SLUG}"
info "目标 Kernel：${KERNEL_ID}（accelerator=NvidiaTeslaT4，internet=on，private）"

# ---------- 1) 组装待上传目录 ----------
rm -rf "$WORK_DIR"
mkdir -p "$WORK_DIR/output"
cp "$NOTEBOOK_SRC" "$WORK_DIR/gpu_test_kaggle.ipynb"

cat > "$WORK_DIR/kernel-metadata.json" <<EOF
{
  "id": "${KERNEL_ID}",
  "title": "${KERNEL_SLUG}",
  "code_file": "gpu_test_kaggle.ipynb",
  "language": "python",
  "kernel_type": "notebook",
  "is_private": true,
  "enable_gpu": true,
  "enable_internet": true,
  "dataset_sources": [],
  "competition_sources": [],
  "kernel_sources": [],
  "model_sources": []
}
EOF

# ---------- 2) 提交 ----------
info "提交 kernels push ..."
PUSH_OUT="$("$KAGGLE_BIN" kernels push -p "$WORK_DIR" 2>&1)"
PUSH_RC=$?
echo "$PUSH_OUT"
[ "$PUSH_RC" -eq 0 ] || die "kernels push 失败（见上方输出；常见原因：凭据无效、slug 冲突）"

# ---------- 3) 轮询状态 ----------
info "轮询状态（每 ${POLL_INTERVAL}s，最长 ${MAX_WAIT_SECONDS}s）..."
START_TS=$(date +%s)
LAST_STATE=""
FINAL_STATE=""
while :; do
  STATUS_OUT="$("$KAGGLE_BIN" kernels status "$KERNEL_ID" 2>&1 || true)"
  # 只认形如 KernelWorkerStatus.XXX 的状态枚举；网络抖动/SSL 错误不当作终态，继续重试
  STATE="$(echo "$STATUS_OUT" | grep -oE 'KernelWorkerStatus\.[A-Z_]+' | head -1 || true)"
  if [ -n "$STATE" ] && [ "$STATE" != "$LAST_STATE" ]; then
    info "status: $STATE"
    LAST_STATE="$STATE"
  fi
  case "$STATE" in
    KernelWorkerStatus.COMPLETE)
      FINAL_STATE="COMPLETE"
      break
      ;;
    KernelWorkerStatus.ERROR|KernelWorkerStatus.CANCEL*|KernelWorkerStatus.FAIL*)
      FINAL_STATE="$STATE"
      break
      ;;
    KernelWorkerStatus.QUEUED|KernelWorkerStatus.RUNNING|KernelWorkerStatus.PENDING|KernelWorkerStatus.NEW_SCRIPT|KernelWorkerStatus.BUILDING)
      ;;
    *)
      info "查询出现临时错误，稍后重试：$(echo "$STATUS_OUT" | tail -1)"
      ;;
  esac
  NOW_TS=$(date +%s)
  if [ "$STATE" = "KernelWorkerStatus.QUEUED" ] && [ $((NOW_TS - START_TS)) -gt 0 ] && [ $(((NOW_TS - START_TS) % 300)) -lt "$POLL_INTERVAL" ]; then
    info "仍在排队（已等待 $((NOW_TS - START_TS))s）：免费 GPU 队列较长时可能需要 10~20 分钟；"
    info "若长时间无进展，请确认 Kaggle 账号已完成手机验证（GPU/Internet 需要），或打开 https://www.kaggle.com/code/${KERNEL_ID} 查看"
  fi
  if [ $((NOW_TS - START_TS)) -ge "$MAX_WAIT_SECONDS" ]; then
    die "等待超时（${MAX_WAIT_SECONDS}s），最后状态：${STATE:-未知}"
  fi
  sleep "$POLL_INTERVAL"
done
info "最终状态：$FINAL_STATE"

# ---------- 4) 下载输出 ----------
info "下载 /kaggle/working 输出到 $WORK_DIR/output ..."
"$KAGGLE_BIN" kernels output "$KERNEL_ID" -p "$WORK_DIR/output" -o 2>&1 | tail -20 || true

REPORT="$WORK_DIR/output/gpu_test_report_kaggle.md"
echo
if [ -f "$REPORT" ]; then
  info "===== gpu_test_report_kaggle.md ====="
  cat "$REPORT"
  echo
  if grep -q "全部通过" "$REPORT"; then
    info "结论：全部通过 ✅"
    exit 0
  fi
  info "结论：存在失败步骤 ❌（见上方报告）"
  exit 1
fi

info "未下载到 gpu_test_report_kaggle.md，输出目录内容："
ls -la "$WORK_DIR/output" || true
info "可查看内核日志：$KAGGLE_BIN kernels status $KERNEL_ID  或网页 https://www.kaggle.com/code/${KERNEL_ID}"
exit 1