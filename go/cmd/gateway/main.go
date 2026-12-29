// 推理网关命令行入口。
//
// 用法示例：
//
//	go run ./cmd/gateway -listen :8080 -backends http://127.0.0.1:9001,http://127.0.0.1:9002
//
// 也支持用环境变量提供默认值（命令行参数优先级更高，容器 / K8s 部署常用）：
//
//	GATEWAY_LISTEN（默认 :8080）、GATEWAY_BACKENDS（逗号分隔）、
//	GATEWAY_CAPACITY（默认 100）、GATEWAY_RPS（默认 50）
package main

import (
	"flag"
	"log"
	"net/http"
	"os"
	"strconv"
	"strings"

	"github.com/edidada/llm_infra_my/go/internal/gateway"
)

func envString(key, fallback string) string {
	if v, ok := os.LookupEnv(key); ok && v != "" {
		return v
	}
	return fallback
}

func envFloat(key string, fallback float64) float64 {
	raw, ok := os.LookupEnv(key)
	if !ok || raw == "" {
		return fallback
	}
	v, err := strconv.ParseFloat(raw, 64)
	if err != nil {
		log.Fatalf("环境变量 %s=%q 不是合法数字: %v", key, raw, err)
	}
	return v
}

func main() {
	listen := flag.String("listen", envString("GATEWAY_LISTEN", ":8080"), "监听地址，例如 :8080")
	backendsCSV := flag.String("backends", envString("GATEWAY_BACKENDS", ""), "逗号分隔的后端基础地址，例如 http://127.0.0.1:9001,http://127.0.0.1:9002")
	capacity := flag.Float64("capacity", envFloat("GATEWAY_CAPACITY", 100), "令牌桶容量（突发上限）")
	rps := flag.Float64("rps", envFloat("GATEWAY_RPS", 50), "令牌桶每秒补充的令牌数")
	flag.Parse()

	backends := make([]string, 0)
	for _, item := range strings.Split(*backendsCSV, ",") {
		if trimmed := strings.TrimSpace(item); trimmed != "" {
			backends = append(backends, trimmed)
		}
	}

	srv, err := gateway.NewServer(gateway.Config{
		Backends:        backends,
		Capacity:        *capacity,
		RefillPerSecond: *rps,
	})
	if err != nil {
		log.Fatalf("创建网关失败（请用 -backends 指定至少一个后端）: %v", err)
	}

	log.Printf("llm-infra gateway 监听 %s，后端=%v，限流 capacity=%.0f rps=%.1f",
		*listen, backends, *capacity, *rps)
	if err := http.ListenAndServe(*listen, srv.Handler()); err != nil {
		log.Fatalf("网关退出: %v", err)
	}
}