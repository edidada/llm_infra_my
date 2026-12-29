# Kubernetes 部署清单（教学示例）

> 这些清单仅包含最基础的"能跑起来"的配置，生产环境请按需补充镜像仓库、Ingress、NetworkPolicy、Secret 等。

## 文件说明

| 文件 | 用途 |
| --- | --- |
| `namespace.yaml` | 创建独立命名空间 `llm-infra` |
| `gateway-deployment.yaml` | 网关 Deployment：2 副本、容器端口 8080、`/healthz` 存活/就绪探针、资源限额、`GATEWAY_BACKENDS` 等环境变量 |
| `gateway-service.yaml` | ClusterIP Service：集群内 80 端口 → 容器 8080 |
| `gateway-hpa.yaml` | `autoscaling/v2` HPA：CPU 平均利用率 70% 时在 1~5 副本间扩缩容（需要 metrics-server） |
| `kueue-job.yaml` | Kueue 队列化 Job 示例，用 `kueue.x-k8s.io/queue-name` 标签交给队列调度（需要集群已安装 Kueue） |

## 清单校验（不连接集群，CI 自动执行）

```bash
# 方式一（CI 使用，无需集群）：kubeconform 按 OpenAPI schema 严格校验
go install github.com/yannh/kubeconform/cmd/kubeconform@v0.8.0
kubeconform -strict -summary -output text deploy/k8s/

# 方式二（本机已有可访问集群时）：kubectl 客户端干跑
kubectl apply --dry-run=client -f deploy/k8s/
```

> 注意：没有集群时 `kubectl apply --dry-run=client` 仍会连接 API Server 做资源类型发现，报 `connection refused`，因此 CI 改用 kubeconform。

## 实际部署

```bash
# 1) 构建并推送网关镜像（替换为你的镜像仓库）
docker build -f deploy/docker/gateway.Dockerfile -t <registry>/llm-infra-gateway:0.1.0 .
docker push <registry>/llm-infra-gateway:0.1.0
# 若使用 kind / minikube，可直接把本地构建的镜像加载进集群：
# kind load docker-image llm-infra-gateway:0.1.0
# minikube image load llm-infra-gateway:0.1.0

# 2) 按实际环境修改 deploy/k8s/gateway-deployment.yaml 中的 image 和 GATEWAY_BACKENDS
kubectl apply -f deploy/k8s/namespace.yaml
kubectl apply -f deploy/k8s/gateway-deployment.yaml
kubectl apply -f deploy/k8s/gateway-service.yaml
kubectl apply -f deploy/k8s/gateway-hpa.yaml
# 可选：
kubectl apply -f deploy/k8s/kueue-job.yaml

# 3) 验证
kubectl -n llm-infra get pods,svc,hpa
kubectl -n llm-infra port-forward svc/llm-infra-gateway 8080:80
curl http://127.0.0.1:8080/healthz
curl http://127.0.0.1:8080/metrics
```

## 删除 / 回滚

```bash
kubectl -n llm-infra rollout undo deployment/llm-infra-gateway   # 回滚到上一版本
kubectl delete -f deploy/k8s/                                    # 删除本目录全部资源
```

## 前提条件

- `kubectl` 已配置可访问目标集群（实际部署时）；仅做 `--dry-run=client` 校验无需集群。
- 集群能拉取 `gateway-deployment.yaml` 中指定的镜像（本地镜像需 `kind load` / `minikube image load`）。
- HPA 需要集群安装 [metrics-server](https://github.com/kubernetes-sigs/metrics-server)。
- Kueue Job 需要集群安装 Kueue 并存在 `user-queue` 队列。