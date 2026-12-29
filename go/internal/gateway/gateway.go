// Package gateway 实现一个最小可用的 LLM 推理网关（控制面）。
//
// 推理平台里，网关位于客户端与推理引擎之间，负责：
//   - 健康检查：GET /healthz
//   - 可观测：GET /metrics 暴露 Prometheus 文本格式指标
//   - 限流：令牌桶，超限返回 429
//   - 负载均衡：轮询（round-robin）把请求转发到多个后端
//   - 请求转发：POST /v1/completions → 后端 <backend>/v1/completions
//
// 仅使用 Go 标准库，不依赖第三方框架。
package gateway

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/edidada/llm_infra_my/go/internal/limiter"
)

// Config 是网关配置。
type Config struct {
	// Backends 为后端基础地址列表，如 http://127.0.0.1:9001（末尾的 / 会被去掉）。
	Backends []string
	// Capacity 为令牌桶容量（突发上限），0 时默认 100。
	Capacity float64
	// RefillPerSecond 为每秒补充令牌数，0 时默认 50。
	RefillPerSecond float64
	// Now 返回当前时间（秒），nil 时使用系统时钟；测试可注入固定时钟。
	Now func() float64
	// Client 为转发用的 HTTP 客户端，nil 时使用带 30s 超时的默认客户端。
	Client *http.Client
}

// Server 持有路由、限流器与指标状态。
type Server struct {
	backends []string
	limiter  *limiter.TokenBucket
	now      func() float64
	client   *http.Client

	mu              sync.Mutex
	next            uint64 // 轮询下标
	requests        uint64
	inflight        int64
	durationSum     float64
	durationCount   uint64
	rateLimited     uint64
	errors          uint64
	backendRequests map[string]uint64

	mux *http.ServeMux
}

// NewServer 校验配置并创建网关；Backends 为空或含空字符串时返回 error。
func NewServer(cfg Config) (*Server, error) {
	if len(cfg.Backends) == 0 {
		return nil, errors.New("gateway: at least one backend is required")
	}
	backends := make([]string, 0, len(cfg.Backends))
	for _, raw := range cfg.Backends {
		trimmed := strings.TrimRight(strings.TrimSpace(raw), "/")
		if trimmed == "" {
			return nil, errors.New("gateway: backend URL must not be empty")
		}
		backends = append(backends, trimmed)
	}
	capacity := cfg.Capacity
	if capacity == 0 {
		capacity = 100
	}
	refill := cfg.RefillPerSecond
	if refill == 0 {
		refill = 50
	}
	now := cfg.Now
	if now == nil {
		now = func() float64 { return float64(time.Now().UnixNano()) / 1e9 }
	}
	client := cfg.Client
	if client == nil {
		client = &http.Client{Timeout: 30 * time.Second}
	}

	s := &Server{
		backends:        backends,
		limiter:         limiter.NewTokenBucket(capacity, refill),
		now:             now,
		client:          client,
		backendRequests: make(map[string]uint64, len(backends)),
	}
	for _, backend := range backends {
		s.backendRequests[backend] = 0
	}
	mux := http.NewServeMux()
	mux.HandleFunc("/healthz", s.handleHealthz)
	mux.HandleFunc("/metrics", s.handleMetrics)
	mux.HandleFunc("/v1/completions", s.handleCompletions)
	s.mux = mux
	return s, nil
}

// Handler 返回挂好路由的 HTTP Handler。
func (s *Server) Handler() http.Handler {
	return s.mux
}

func writeJSON(w http.ResponseWriter, status int, payload any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(payload)
}

func (s *Server) handleHealthz(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		writeJSON(w, http.StatusMethodNotAllowed, map[string]string{"error": "method not allowed"})
		return
	}
	writeJSON(w, http.StatusOK, map[string]string{"status": "ok"})
}

func (s *Server) handleMetrics(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		writeJSON(w, http.StatusMethodNotAllowed, map[string]string{"error": "method not allowed"})
		return
	}
	// 先在锁内拷贝一份快照，再在锁外拼文本，减少锁持有时间
	s.mu.Lock()
	requests := s.requests
	inflight := s.inflight
	durationSum := s.durationSum
	durationCount := s.durationCount
	rateLimited := s.rateLimited
	errorCount := s.errors
	backendCounts := make(map[string]uint64, len(s.backendRequests))
	for backend, count := range s.backendRequests {
		backendCounts[backend] = count
	}
	s.mu.Unlock()

	keys := make([]string, 0, len(backendCounts))
	for backend := range backendCounts {
		keys = append(keys, backend)
	}
	sort.Strings(keys) // 保证每次输出顺序稳定，便于对比与测试

	var sb strings.Builder
	sb.WriteString("# HELP llm_infra_gateway_requests_total Total requests received by the gateway.\n")
	sb.WriteString("# TYPE llm_infra_gateway_requests_total counter\n")
	fmt.Fprintf(&sb, "llm_infra_gateway_requests_total %d\n", requests)

	sb.WriteString("# HELP llm_infra_gateway_inflight_requests Current in-flight requests.\n")
	sb.WriteString("# TYPE llm_infra_gateway_inflight_requests gauge\n")
	fmt.Fprintf(&sb, "llm_infra_gateway_inflight_requests %d\n", inflight)

	sb.WriteString("# HELP llm_infra_gateway_request_duration_seconds Request duration in seconds.\n")
	sb.WriteString("# TYPE llm_infra_gateway_request_duration_seconds summary\n")
	fmt.Fprintf(&sb, "llm_infra_gateway_request_duration_seconds_sum %.6f\n", durationSum)
	fmt.Fprintf(&sb, "llm_infra_gateway_request_duration_seconds_count %d\n", durationCount)

	sb.WriteString("# HELP llm_infra_gateway_rate_limited_total Requests rejected by rate limiter.\n")
	sb.WriteString("# TYPE llm_infra_gateway_rate_limited_total counter\n")
	fmt.Fprintf(&sb, "llm_infra_gateway_rate_limited_total %d\n", rateLimited)

	sb.WriteString("# HELP llm_infra_gateway_errors_total Requests failed inside the gateway.\n")
	sb.WriteString("# TYPE llm_infra_gateway_errors_total counter\n")
	fmt.Fprintf(&sb, "llm_infra_gateway_errors_total %d\n", errorCount)

	sb.WriteString("# HELP llm_infra_gateway_backend_requests_total Requests routed to each backend.\n")
	sb.WriteString("# TYPE llm_infra_gateway_backend_requests_total counter\n")
	for _, backend := range keys {
		fmt.Fprintf(&sb, "llm_infra_gateway_backend_requests_total{backend=%q} %d\n",
			backend, backendCounts[backend])
	}

	w.Header().Set("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
	_, _ = io.WriteString(w, sb.String())
}

func (s *Server) handleCompletions(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		w.Header().Set("Allow", http.MethodPost)
		writeJSON(w, http.StatusMethodNotAllowed, map[string]string{"error": "method not allowed"})
		return
	}

	s.mu.Lock()
	s.requests++
	s.mu.Unlock()

	// 1) 限流
	if !s.limiter.Allow(s.now()) {
		s.mu.Lock()
		s.rateLimited++
		s.mu.Unlock()
		writeJSON(w, http.StatusTooManyRequests, map[string]string{"error": "rate limit exceeded"})
		return
	}

	// 2) 读请求体
	body, err := io.ReadAll(r.Body)
	if err != nil {
		s.mu.Lock()
		s.errors++
		s.mu.Unlock()
		writeJSON(w, http.StatusBadRequest, map[string]string{"error": "failed to read request body"})
		return
	}
	_ = r.Body.Close()

	// 3) 轮询选后端并更新指标
	s.mu.Lock()
	backend := s.backends[s.next%uint64(len(s.backends))]
	s.next++
	s.backendRequests[backend]++
	s.inflight++
	s.mu.Unlock()

	start := time.Now()
	defer func() {
		s.mu.Lock()
		s.inflight--
		s.durationSum += time.Since(start).Seconds()
		s.durationCount++
		s.mu.Unlock()
	}()

	// 4) 转发到后端并透传状态码与响应体
	target := backend + "/v1/completions"
	upstreamReq, err := http.NewRequestWithContext(r.Context(), http.MethodPost, target, bytes.NewReader(body))
	if err != nil {
		s.mu.Lock()
		s.errors++
		s.mu.Unlock()
		writeJSON(w, http.StatusBadGateway, map[string]string{"error": "failed to build upstream request"})
		return
	}
	if contentType := r.Header.Get("Content-Type"); contentType != "" {
		upstreamReq.Header.Set("Content-Type", contentType)
	}
	resp, err := s.client.Do(upstreamReq)
	if err != nil {
		s.mu.Lock()
		s.errors++
		s.mu.Unlock()
		writeJSON(w, http.StatusBadGateway, map[string]string{"error": "upstream request failed"})
		return
	}
	defer func() { _ = resp.Body.Close() }()

	if contentType := resp.Header.Get("Content-Type"); contentType != "" {
		w.Header().Set("Content-Type", contentType)
	}
	w.WriteHeader(resp.StatusCode)
	_, _ = io.Copy(w, resp.Body)
}