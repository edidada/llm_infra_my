# 可选示例：把 Go 推理网关打包成镜像（多阶段构建）。
# 基础镜像版本由 freshpin resolve docker:golang 解析（golang:1.27）。
# 说明：该 Dockerfile 仅作示例，ci-deploy.yml 只构建/运行 Python 演示镜像。

FROM golang:1.27 AS build
WORKDIR /src/go
COPY go/ ./
RUN CGO_ENABLED=0 go build -trimpath -o /out/gateway ./cmd/gateway

FROM golang:1.27
WORKDIR /app
COPY --from=build /out/gateway /app/gateway
EXPOSE 8080
# 后端地址通过环境变量 GATEWAY_BACKENDS 注入（逗号分隔），也可用命令行 -backends 覆盖
ENTRYPOINT ["/app/gateway"]