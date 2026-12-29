//! 令牌桶限流器（Rust 版）。
//!
//! 推理网关常用令牌桶做入口限流：短时允许突发（桶容量），长期按固定速率放行。
//! 与 Go 版 `internal/limiter.TokenBucket` 语义一致，便于跨语言对照学习。

/// 固定容量的令牌桶。
///
/// 时间由调用方以“秒”（`f64`）传入，不依赖系统时钟，方便测试注入。
#[derive(Debug, Clone)]
pub struct TokenBucket {
    capacity: f64,
    refill_per_second: f64,
    tokens: f64,
    last_time: Option<f64>,
}

impl TokenBucket {
    /// 创建令牌桶。`capacity < 1.0` 或 `refill_per_second <= 0.0` 时 panic（配置错误应在启动阶段暴露）。
    pub fn new(capacity: f64, refill_per_second: f64) -> Self {
        assert!(capacity >= 1.0, "capacity must be >= 1");
        assert!(refill_per_second > 0.0, "refill_per_second must be > 0");
        Self {
            capacity,
            refill_per_second,
            tokens: capacity,
            last_time: None,
        }
    }

    /// 按时间差补充令牌（封顶 `capacity`），返回补充后的令牌数。
    fn refill(&mut self, now_secs: f64) -> f64 {
        match self.last_time {
            None => {
                // 首次调用：只记录起始时间，不补充
                self.last_time = Some(now_secs);
            }
            Some(last) => {
                if now_secs > last {
                    let elapsed = now_secs - last;
                    self.tokens =
                        (self.tokens + elapsed * self.refill_per_second).min(self.capacity);
                    self.last_time = Some(now_secs);
                }
                // 时间倒退（now <= last）：不补充、不回退 last，避免时钟回拨凭空产生令牌
            }
        }
        self.tokens
    }

    /// 尝试在 `now_secs` 时刻消耗 1 个令牌；成功返回 true。
    pub fn try_acquire(&mut self, now_secs: f64) -> bool {
        if self.refill(now_secs) >= 1.0 {
            self.tokens -= 1.0;
            true
        } else {
            false
        }
    }

    /// 返回 `now_secs` 时刻桶中剩余的令牌数（会先触发补充）。
    pub fn available(&mut self, now_secs: f64) -> f64 {
        self.refill(now_secs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allows_within_capacity() {
        let mut bucket = TokenBucket::new(3.0, 1.0);
        assert!(bucket.try_acquire(100.0));
        assert!(bucket.try_acquire(100.0));
        assert!(bucket.try_acquire(100.0));
        assert!(!bucket.try_acquire(100.0));
    }

    #[test]
    fn refills_over_time_with_fractional_tokens() {
        let mut bucket = TokenBucket::new(2.0, 2.0);
        assert!(bucket.try_acquire(0.0));
        assert!(bucket.try_acquire(0.0));
        assert!(!bucket.try_acquire(0.4)); // 0.4s * 2 = 0.8 个令牌，不足 1
        assert!((bucket.available(0.4) - 0.8).abs() < 1e-9);
        assert!(bucket.try_acquire(0.5)); // 再补 0.2，累计 1.0 → 放行
        assert!(!bucket.try_acquire(0.5));
    }

    #[test]
    fn caps_at_capacity() {
        let mut bucket = TokenBucket::new(2.0, 100.0);
        assert!(bucket.try_acquire(0.0));
        assert!((bucket.available(10.0) - 2.0).abs() < 1e-9);
        assert!(bucket.try_acquire(10.0));
        assert!(bucket.try_acquire(10.0));
        assert!(!bucket.try_acquire(10.0));
    }

    #[test]
    fn backwards_clock_does_not_refill() {
        let mut bucket = TokenBucket::new(2.0, 1.0);
        assert!(bucket.try_acquire(10.0));
        assert!(bucket.try_acquire(5.0)); // 回拨：不补充，仍剩 1 个
        assert!(!bucket.try_acquire(5.0));
        assert!(!bucket.try_acquire(10.5)); // 距 last=10.0 只过 0.5s → 0.5 个
    }

    #[test]
    #[should_panic]
    fn rejects_capacity_below_one() {
        let _ = TokenBucket::new(0.5, 1.0);
    }

    #[test]
    #[should_panic]
    fn rejects_non_positive_refill() {
        let _ = TokenBucket::new(1.0, 0.0);
    }
}