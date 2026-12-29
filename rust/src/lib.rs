//! LLM Infra Rust 基础组件（教学版，零第三方依赖）。
//!
//! - [`rate_limiter::TokenBucket`]：令牌桶限流器（与 Go 版 `internal/limiter` 语义一致）
//! - [`histogram::LatencyHistogram`]：Prometheus 风格延迟直方图（分桶 + 分位数估计）
//!
//! 设计约定：时间戳由调用方传入（不读系统时钟），因此单元测试完全确定、可复现。

pub mod histogram;
pub mod rate_limiter;