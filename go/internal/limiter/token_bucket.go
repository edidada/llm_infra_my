// Package limiter 提供令牌桶限流器（标准库实现）。
//
// 为什么推理网关要限流？
//
//	推理后端的 GPU/CPU 资源有限，突然涌入大量请求会排队雪崩、TTFT 飙升。
//	令牌桶允许“短时突发（容量 burst）”，同时用固定速率控制长期平均流量。
package limiter

// TokenBucket 是容量固定的令牌桶。
//   - 每次 Allow 先按经过的时间补充令牌（最多补到 capacity）；
//   - 令牌数 >= 1 时扣掉 1 个并放行，否则拒绝；
//   - 时间由调用方以“秒”为单位传入，方便单元测试注入时钟，不依赖系统时间。
type TokenBucket struct {
	capacity        float64
	refillPerSecond float64
	tokens          float64
	last            float64
	initialized     bool
}

// NewTokenBucket 创建令牌桶：capacity 为桶容量（突发上限），refillPerSecond 为每秒补充令牌数。
// 非法参数直接 panic（配置错误应在启动阶段暴露）。
func NewTokenBucket(capacity, refillPerSecond float64) *TokenBucket {
	if capacity < 1 {
		panic("limiter: capacity must be >= 1")
	}
	if refillPerSecond <= 0 {
		panic("limiter: refillPerSecond must be > 0")
	}
	return &TokenBucket{
		capacity:        capacity,
		refillPerSecond: refillPerSecond,
		tokens:          capacity,
	}
}

// refill 按时间差补充令牌，返回补充后的令牌数。
func (b *TokenBucket) refill(now float64) float64 {
	if !b.initialized {
		b.last = now
		b.initialized = true
		return b.tokens
	}
	if now > b.last {
		elapsed := now - b.last
		b.tokens += elapsed * b.refillPerSecond
		if b.tokens > b.capacity {
			b.tokens = b.capacity
		}
		b.last = now
	}
	// 时间倒退（now <= last）时不补充也不回退 last，防止时钟回拨导致令牌凭空增加
	return b.tokens
}

// Allow 判断 now 时刻是否放行一个请求；放行时扣掉 1 个令牌。
func (b *TokenBucket) Allow(now float64) bool {
	if b.refill(now) >= 1.0 {
		b.tokens -= 1.0
		return true
	}
	return false
}

// Tokens 返回 now 时刻桶中剩余的令牌数（会先触发补充）。
func (b *TokenBucket) Tokens(now float64) float64 {
	return b.refill(now)
}