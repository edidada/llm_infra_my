package gateway

import (
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
)

type fakeBackend struct {
	name   string
	mu     sync.Mutex
	calls  int
	paths  []string
	server *httptest.Server
}

func newFakeBackend(t *testing.T, name string) *fakeBackend {
	t.Helper()
	fb := &fakeBackend{name: name}
	fb.server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		fb.mu.Lock()
		fb.calls++
		fb.paths = append(fb.paths, r.Method+" "+r.URL.Path)
		fb.mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprintf(w, `{"backend":%q,"echo":%q}`, fb.name, string(body))
	}))
	t.Cleanup(fb.server.Close)
	return fb
}

func (fb *fakeBackend) callCount() int {
	fb.mu.Lock()
	defer fb.mu.Unlock()
	return fb.calls
}

func doRequest(h http.Handler, method, path, body string) *httptest.ResponseRecorder {
	var reader io.Reader
	if body != "" {
		reader = strings.NewReader(body)
	}
	req := httptest.NewRequest(method, path, reader)
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	return rec
}

func newTestServer(t *testing.T, cfg Config) *Server {
	t.Helper()
	srv, err := NewServer(cfg)
	if err != nil {
		t.Fatalf("NewServer failed: %v", err)
	}
	return srv
}

func TestNewServerRejectsEmptyBackends(t *testing.T) {
	if _, err := NewServer(Config{}); err == nil {
		t.Fatal("expected error when Backends is empty")
	}
	if _, err := NewServer(Config{Backends: []string{"   "}}); err == nil {
		t.Fatal("expected error when backend URL is blank")
	}
}

func TestHealthzAndMetrics(t *testing.T) {
	backend := newFakeBackend(t, "b1")
	srv := newTestServer(t, Config{
		Backends:        []string{backend.server.URL},
		Capacity:        5,
		RefillPerSecond: 1,
		Now:             func() float64 { return 0 },
	})

	rec := doRequest(srv.Handler(), http.MethodGet, "/healthz", "")
	if rec.Code != http.StatusOK {
		t.Fatalf("healthz status = %d, want 200", rec.Code)
	}
	if !strings.Contains(rec.Body.String(), `"status":"ok"`) {
		t.Fatalf("healthz body = %q, want status ok", rec.Body.String())
	}

	rec = doRequest(srv.Handler(), http.MethodGet, "/metrics", "")
	if rec.Code != http.StatusOK {
		t.Fatalf("metrics status = %d, want 200", rec.Code)
	}
	if ct := rec.Header().Get("Content-Type"); !strings.HasPrefix(ct, "text/plain") {
		t.Fatalf("metrics content-type = %q, want text/plain", ct)
	}
	body := rec.Body.String()
	for _, want := range []string{
		"llm_infra_gateway_requests_total 0",
		"llm_infra_gateway_inflight_requests 0",
		"llm_infra_gateway_request_duration_seconds_count 0",
		"llm_infra_gateway_rate_limited_total 0",
		"llm_infra_gateway_errors_total 0",
		fmt.Sprintf(`llm_infra_gateway_backend_requests_total{backend=%q} 0`, backend.server.URL),
	} {
		if !strings.Contains(body, want) {
			t.Fatalf("metrics missing %q; got:\n%s", want, body)
		}
	}
}

func TestRoundRobinForwarding(t *testing.T) {
	b1 := newFakeBackend(t, "b1")
	b2 := newFakeBackend(t, "b2")
	srv := newTestServer(t, Config{
		Backends:        []string{b1.server.URL, b2.server.URL},
		Capacity:        10,
		RefillPerSecond: 1,
		Now:             func() float64 { return 0 },
	})
	payload := `{"prompt":"hi"}`

	rec1 := doRequest(srv.Handler(), http.MethodPost, "/v1/completions", payload)
	rec2 := doRequest(srv.Handler(), http.MethodPost, "/v1/completions", payload)
	rec3 := doRequest(srv.Handler(), http.MethodPost, "/v1/completions", payload)

	for i, rec := range []*httptest.ResponseRecorder{rec1, rec2, rec3} {
		if rec.Code != http.StatusOK {
			t.Fatalf("request %d status = %d, want 200", i+1, rec.Code)
		}
	}
	if !strings.Contains(rec1.Body.String(), `"backend":"b1"`) {
		t.Fatalf("1st request should hit b1, got %s", rec1.Body.String())
	}
	if !strings.Contains(rec2.Body.String(), `"backend":"b2"`) {
		t.Fatalf("2nd request should hit b2, got %s", rec2.Body.String())
	}
	if !strings.Contains(rec3.Body.String(), `"backend":"b1"`) {
		t.Fatalf("3rd request should hit b1 again, got %s", rec3.Body.String())
	}
	if !strings.Contains(rec1.Body.String(), "prompt") {
		t.Fatalf("backend should receive request body, got %s", rec1.Body.String())
	}
	if b1.callCount() != 2 || b2.callCount() != 1 {
		t.Fatalf("backend call counts: b1=%d b2=%d, want 2 and 1", b1.callCount(), b2.callCount())
	}
	if b1.paths[0] != "POST /v1/completions" {
		t.Fatalf("forwarded request line = %q, want POST /v1/completions", b1.paths[0])
	}

	metrics := doRequest(srv.Handler(), http.MethodGet, "/metrics", "").Body.String()
	if !strings.Contains(metrics, `llm_infra_gateway_backend_requests_total{backend="`+b1.server.URL+`"} 2`) {
		t.Fatalf("metrics should count 2 requests on b1:\n%s", metrics)
	}
	if !strings.Contains(metrics, "llm_infra_gateway_requests_total 3") {
		t.Fatalf("metrics should count 3 total requests:\n%s", metrics)
	}
}

func TestRateLimitReturns429(t *testing.T) {
	backend := newFakeBackend(t, "b1")
	srv := newTestServer(t, Config{
		Backends:        []string{backend.server.URL},
		Capacity:        1,
		RefillPerSecond: 0.001,
		Now:             func() float64 { return 0 },
	})
	payload := `{"prompt":"hi"}`

	if rec := doRequest(srv.Handler(), http.MethodPost, "/v1/completions", payload); rec.Code != http.StatusOK {
		t.Fatalf("first request status = %d, want 200", rec.Code)
	}
	rec := doRequest(srv.Handler(), http.MethodPost, "/v1/completions", payload)
	if rec.Code != http.StatusTooManyRequests {
		t.Fatalf("second request status = %d, want 429", rec.Code)
	}
	if !strings.Contains(rec.Body.String(), "rate limit exceeded") {
		t.Fatalf("429 body = %s, want rate limit message", rec.Body.String())
	}
	if rec := doRequest(srv.Handler(), http.MethodPost, "/v1/completions", payload); rec.Code != http.StatusTooManyRequests {
		t.Fatalf("third request status = %d, want 429", rec.Code)
	}
	if backend.callCount() != 1 {
		t.Fatalf("rate-limited requests must not reach backend, calls=%d", backend.callCount())
	}
	metrics := doRequest(srv.Handler(), http.MethodGet, "/metrics", "").Body.String()
	if !strings.Contains(metrics, "llm_infra_gateway_rate_limited_total 2") {
		t.Fatalf("metrics should report 2 rate-limited requests:\n%s", metrics)
	}
}

func TestUpstreamFailureReturns502(t *testing.T) {
	dead := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {}))
	dead.Close()
	srv := newTestServer(t, Config{
		Backends:        []string{dead.URL},
		Capacity:        5,
		RefillPerSecond: 1,
		Now:             func() float64 { return 0 },
	})
	rec := doRequest(srv.Handler(), http.MethodPost, "/v1/completions", `{"prompt":"hi"}`)
	if rec.Code != http.StatusBadGateway {
		t.Fatalf("dead backend status = %d, want 502", rec.Code)
	}
	metrics := doRequest(srv.Handler(), http.MethodGet, "/metrics", "").Body.String()
	if !strings.Contains(metrics, "llm_infra_gateway_errors_total 1") {
		t.Fatalf("metrics should report 1 error:\n%s", metrics)
	}
}

func TestMethodNotAllowed(t *testing.T) {
	backend := newFakeBackend(t, "b1")
	srv := newTestServer(t, Config{
		Backends:        []string{backend.server.URL},
		Capacity:        5,
		RefillPerSecond: 1,
		Now:             func() float64 { return 0 },
	})
	rec := doRequest(srv.Handler(), http.MethodGet, "/v1/completions", "")
	if rec.Code != http.StatusMethodNotAllowed {
		t.Fatalf("GET /v1/completions status = %d, want 405", rec.Code)
	}
	if rec.Header().Get("Allow") != http.MethodPost {
		t.Fatalf("Allow header = %q, want POST", rec.Header().Get("Allow"))
	}
	rec = doRequest(srv.Handler(), http.MethodPost, "/healthz", "")
	if rec.Code != http.StatusMethodNotAllowed {
		t.Fatalf("POST /healthz status = %d, want 405", rec.Code)
	}
}