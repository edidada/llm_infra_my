//! 延迟直方图（Prometheus 风格分桶 + 分位数估计）。
//!
//! 为什么需要直方图？
//!   监控 TTFT / TPOT 时不保存每一个请求的延迟，而是预先定义一组桶边界（bounds），
//!   每来一个观测值就给它所在的桶计数 +1。分位数用“最近秩法”在桶上做近似估计。
//!
//! 约定：
//! - `bounds` 必须非空且严格递增；
//! - 观测值落入第一个满足 `value <= bound` 的桶，超过所有边界的进入最后的 +Inf 桶；
//! - `quantile(q)` 返回目标桶的上界；+Inf 桶用直方图中最大观测值代替。

/// Prometheus 风格的分桶延迟直方图。
#[derive(Debug, Clone)]
pub struct LatencyHistogram {
    bounds: Vec<f64>,
    bucket_counts: Vec<u64>, // 长度 = bounds.len() + 1，最后一个是 +Inf 桶
    count: u64,
    sum: f64,
    max_observed: f64,
}

impl LatencyHistogram {
    /// `bounds` 为空、包含 NaN 或不是严格递增时 panic。
    pub fn new(bounds: Vec<f64>) -> Self {
        assert!(!bounds.is_empty(), "bounds must not be empty");
        for i in 0..bounds.len() {
            assert!(!bounds[i].is_nan(), "bounds must not contain NaN");
            if i > 0 {
                assert!(
                    bounds[i] > bounds[i - 1],
                    "bounds must be strictly increasing"
                );
            }
        }
        let bucket_counts = vec![0u64; bounds.len() + 1];
        Self {
            bounds,
            bucket_counts,
            count: 0,
            sum: 0.0,
            max_observed: f64::NEG_INFINITY,
        }
    }

    /// 记录一次观测值。
    pub fn observe(&mut self, value: f64) {
        let idx = self.bucket_index(value);
        self.bucket_counts[idx] += 1;
        self.count += 1;
        self.sum += value;
        if value > self.max_observed {
            self.max_observed = value;
        }
    }

    fn bucket_index(&self, value: f64) -> usize {
        for (i, &bound) in self.bounds.iter().enumerate() {
            if value <= bound {
                return i;
            }
        }
        self.bounds.len()
    }

    /// 观测总数。
    pub fn count(&self) -> u64 {
        self.count
    }

    /// 观测值总和。
    pub fn sum(&self) -> f64 {
        self.sum
    }

    /// 各桶计数（长度 = bounds.len() + 1，最后一个为 +Inf 桶）。
    pub fn bucket_counts(&self) -> &[u64] {
        &self.bucket_counts
    }

    /// 估计 q 分位数（`0.0 <= q <= 1.0`，超出范围 panic）。
    ///
    /// 采用最近秩法：`rank = ceil(q * count)`（至少为 1），累加桶计数找到第一个包含该秩的桶，
    /// 返回该桶的上界；若落在 +Inf 桶则返回最大观测值；空直方图返回 None。
    pub fn quantile(&self, q: f64) -> Option<f64> {
        assert!((0.0..=1.0).contains(&q), "q must be within [0, 1]");
        if self.count == 0 {
            return None;
        }
        let rank = (q * self.count as f64).ceil() as u64;
        let target = rank.max(1);
        let mut cumulative = 0u64;
        for (i, &bucket) in self.bucket_counts.iter().enumerate() {
            cumulative += bucket;
            if cumulative >= target {
                return Some(if i < self.bounds.len() {
                    self.bounds[i]
                } else {
                    self.max_observed
                });
            }
        }
        Some(self.max_observed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_histogram() -> LatencyHistogram {
        // counts: [2, 1, 1, 1] → 观测值 0.05, 0.1, 0.4, 0.9, 2.0
        let mut hist = LatencyHistogram::new(vec![0.1, 0.5, 1.0]);
        for value in [0.05, 0.1, 0.4, 0.9, 2.0] {
            hist.observe(value);
        }
        hist
    }

    #[test]
    fn bucket_counts_and_totals() {
        let hist = sample_histogram();
        assert_eq!(hist.bucket_counts(), &[2, 1, 1, 1]);
        assert_eq!(hist.count(), 5);
        assert!((hist.sum() - 3.45).abs() < 1e-9);
    }

    #[test]
    fn quantile_estimates_bucket_bounds() {
        let hist = sample_histogram();
        assert_eq!(hist.quantile(0.0), Some(0.1));
        // q=0.5: rank=ceil(2.5)=3 → 落在第二个桶（上界 0.5）
        assert_eq!(hist.quantile(0.5), Some(0.5));
        // q=0.8: rank=ceil(4.0)=4 → 落在第三个桶（上界 1.0）
        assert_eq!(hist.quantile(0.8), Some(1.0));
        // q=1.0: rank=5 → 落在 +Inf 桶，用最大观测值 2.0
        assert_eq!(hist.quantile(1.0), Some(2.0));
    }

    #[test]
    fn inf_bucket_uses_max_observed() {
        let mut hist = LatencyHistogram::new(vec![1.0]);
        hist.observe(2.0);
        hist.observe(5.0);
        assert_eq!(hist.bucket_counts(), &[0, 2]);
        assert_eq!(hist.quantile(1.0), Some(5.0));
    }

    #[test]
    fn empty_histogram_returns_none() {
        let hist = LatencyHistogram::new(vec![0.5, 1.0]);
        assert_eq!(hist.count(), 0);
        assert_eq!(hist.sum(), 0.0);
        assert_eq!(hist.bucket_counts(), &[0, 0, 0]);
        assert_eq!(hist.quantile(0.5), None);
    }

    #[test]
    #[should_panic]
    fn rejects_empty_bounds() {
        let _ = LatencyHistogram::new(vec![]);
    }

    #[test]
    #[should_panic]
    fn rejects_non_increasing_bounds() {
        let _ = LatencyHistogram::new(vec![0.5, 0.5]);
    }

    #[test]
    #[should_panic]
    fn rejects_nan_bounds() {
        let _ = LatencyHistogram::new(vec![f64::NAN]);
    }

    #[test]
    #[should_panic]
    fn rejects_out_of_range_quantile() {
        let hist = sample_histogram();
        let _ = hist.quantile(1.5);
    }
}