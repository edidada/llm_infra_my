# CI 运行记录

> 记录数据均来自 WSL 中 `GH_TOKEN=$(gh auth token --user edidada) gh run view <id> -R edidada/llm_infra_my --log` 的真实输出；本机 Windows 不做任何编译。
> 归档日期：2026-12-29（UTC+8）。

## 总览（最终状态）

| workflow | 最新 run id | 结论 | 关键日志摘要 |
| --- | --- | --- | --- |
| `ci-python.yml` | 52449327139 | ✅ success | `59 passed in 0.16s`；demo：`vocab_size=300 sample='hello llm infra' tokens=2 roundtrip_ok=True`，3 条 prompt 各输出 6 token（`你好，推理` 发生 `preemptions=1`），metrics 输出 TTFT/TPOT/吞吐/`cache_hit_rate=0.0`；simulate 4 步完成，`KV 空闲块=4/4` |
| `ci-cpp.yml` | 52449793049 | ✅ success | CMake Release 构建通过；CTest `100% tests passed out of 1`（自定义 `test_main` 汇总 block_allocator / radix_tree / ring_buffer / paged_attention 全部用例） |
| `ci-go.yml` | 52450573393 | ✅ success | `go vet ./...` 通过；`go test ./...`：`ok github.com/edidada/llm_infra_my/go/internal/gateway 0.005s`、`ok github.com/edidada/llm_infra_my/go/internal/limiter 0.002s`；`go build ./cmd/gateway` 通过 |
| `ci-rust.yml` | 52450190912 | ✅ success | 工具链 `1.100.1` 安装成功；`running 14 tests` → `test result: ok. 14 passed; 0 failed`；`cargo build` 通过 |
| `ci-deploy.yml` | 52450955480 | ✅ success | `docker-demo`：`docker build -f deploy/docker/Dockerfile` 成功，`docker run --rm llm-infra-demo:ci` 输出 demo（同 Python 主线），追加 `simulate` 参数输出 4 步调度模拟；`k8s-validate`：kubeconform `Summary: 5 resources found in 5 files - Valid: 5, Invalid: 0, Errors: 0, Skipped: 0` |

## 逐次记录

### ci-python

| commit | run id | 结论 | 说明 |
| --- | --- | --- | --- |
| 逐功能提交（tokenizer / kv_cache / radix_cache / scheduler / sampler / metrics / engine） | 52448668774、52448805848、52448888857、52449043845、52449112934 | 迭代过程中的运行（最终以最后一次为准） | 每个功能点推送都会触发一次；未逐条保留全部日志摘要，仅记录 run id 便于追溯 |
| `0f100d4` feat(python): 迷你推理引擎 MiniEngine 与 CLI demo/simulate | 52449327139 | ✅ success | `59 passed in 0.16s`；demo 与 simulate 输出正常（见总览） |

### ci-cpp

| commit | run id | 结论 | 说明 |
| --- | --- | --- | --- |
| 块分配器 + 骨架 | 52449510943 | ✅ success | CMake 配置/构建/CTest 通过 |
| Radix 树 + 环形队列 | 52449683912 | ✅ success | CTest 通过 |
| `6e807aa` CPU 版 Paged Attention | 52449793049 | ✅ success | `100% tests passed out of 1` |

### ci-go

| commit | run id | 结论 | 说明 |
| --- | --- | --- | --- |
| `9b9c60e` 令牌桶 + 推理网关 + CI | 52450009993 | ✅ success | `go vet` / `go test` / `go build ./cmd/gateway` 全部通过 |
| 网关支持 `GATEWAY_*` 环境变量默认值（供容器/K8s 注入） | 52450573393 | ✅ success | gateway `ok ... 0.005s`、limiter `ok ... 0.002s` |

### ci-rust

| commit | run id | 结论 | 说明 |
| --- | --- | --- | --- |
| `e789813` 令牌桶限流器 | （随下一次推送合并触发） | — | 仅推送一次最终 commit `c4998a3` |
| `c4998a3` 延迟直方图 + ci-rust 工作流 | 52450190912 | ✅ success | 工具链 `1.100.1`；`14 passed; 0 failed`（rate_limiter 6 + histogram 8）；`cargo build` 通过 |

### ci-deploy

| commit | run id | 结论 | 失败原因 / 修复 |
| --- | --- | --- | --- |
| `00cba00` 部署产物首次提交 | 52450573473 | ❌ failure（`docker-demo` ✅，`k8s-dry-run` ❌） | `kubectl apply --dry-run=client` 拉取 OpenAPI schema 失败：`Get "http://localhost:8080/openapi/v2": connection refused`（无集群） |
| `56c88ea` 尝试加 `--validate=false` | 52450758468 | ❌ failure（`docker-demo` ✅，`k8s-dry-run` ❌） | 新版 kubectl 即使 `--validate=false --dry-run=client` 仍需向 API Server 做 RESTMapper 发现：`unable to recognize "deploy/k8s/*.yaml" ... connection refused` |
| `883dd0d` 改用 kubeconform 离线 schema 校验 | 52450955480 | ✅ success | `docker-demo` 构建+运行 demo/simulate 通过；`k8s-validate` 使用 `go install github.com/yannh/kubeconform/cmd/kubeconform@v0.8.0`（freshpin `github:yannh/kubeconform` → v0.8.0），`Valid: 5, Invalid: 0, Errors: 0, Skipped: 0` |

## 备注

- GPU 代码（`gpu/cuda`、`gpu/triton`、`gpu/benchmarks`）**不在任何 CPU workflow 的触发路径内**，未在 CI 编译/运行，需按 `gpu/README.md` 在 NVIDIA GPU 机器上实测。
- 相关文档已同步更新：`docs/详细设计.md`（版本表新增 `docker:golang`、`github:yannh/kubeconform`，§7.5 改为 kubeconform 说明）、`docs/部署计划.md`（§5.1 校验命令）。