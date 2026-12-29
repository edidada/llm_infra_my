package limiter

import "testing"

func TestTokenBucketAllowsWithinCapacity(t *testing.T) {
	b := NewTokenBucket(3, 1)
	now := 100.0
	for i := 0; i < 3; i++ {
		if !b.Allow(now) {
			t.Fatalf("request %d should be allowed within capacity", i+1)
		}
	}
	if b.Allow(now) {
		t.Fatal("4th request should be rejected when bucket is empty")
	}
}

func TestTokenBucketRefillAndFractionalAccumulation(t *testing.T) {
	b := NewTokenBucket(2, 2) // 每秒补 2 个令牌
	if !b.Allow(0.0) || !b.Allow(0.0) {
		t.Fatal("two initial allows expected")
	}
	// 0.4 秒补 0.8 个 < 1：拒绝，但 0.8 个保留在桶里
	if b.Allow(0.4) {
		t.Fatal("0.8 tokens should not allow a request")
	}
	// 再过 0.1 秒累计 1.0 个：恰好放行
	if !b.Allow(0.5) {
		t.Fatal("1.0 token should allow a request")
	}
	if b.Allow(0.5) {
		t.Fatal("bucket should be empty again")
	}
}

func TestTokenBucketCapsAtCapacity(t *testing.T) {
	b := NewTokenBucket(2, 100)
	if !b.Allow(0.0) {
		t.Fatal("first allow expected")
	}
	// 过了很久，最多只能补到 capacity=2
	if got := b.Tokens(10.0); got != 2.0 {
		t.Fatalf("tokens capped at capacity: got %v want 2", got)
	}
	if !b.Allow(10.0) || !b.Allow(10.0) {
		t.Fatal("two allows should consume the refilled capacity")
	}
	if b.Allow(10.0) {
		t.Fatal("bucket should be empty after consuming capacity")
	}
}

func TestTokenBucketClockGoingBackwardsDoesNotRefill(t *testing.T) {
	b := NewTokenBucket(2, 1)
	if !b.Allow(10.0) {
		t.Fatal("first allow expected")
	}
	// 时钟回拨到 5.0：不补充，只剩 1 个令牌
	if !b.Allow(5.0) {
		t.Fatal("remaining token should still be usable on a backwards clock")
	}
	if b.Allow(5.0) {
		t.Fatal("bucket is empty; backwards clock must not create tokens")
	}
	// 距离 last=10.0 过了 0.5 秒 → 0.5 个令牌，仍不足 1
	if b.Allow(10.5) {
		t.Fatal("0.5 tokens should not allow a request")
	}
}

func TestNewTokenBucketRejectsInvalidConfig(t *testing.T) {
	cases := []struct {
		name     string
		capacity float64
		refill   float64
	}{
		{"capacity zero", 0, 1},
		{"capacity below one", 0.5, 1},
		{"refill zero", 1, 0},
		{"refill negative", 1, -1},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			defer func() {
				if r := recover(); r == nil {
					t.Fatalf("expected panic for capacity=%v refill=%v", tc.capacity, tc.refill)
				}
			}()
			NewTokenBucket(tc.capacity, tc.refill)
		})
	}
}