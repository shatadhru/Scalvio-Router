use axum::body::Body;
use axum::extract::{ConnectInfo, State};
use axum::http::{header, Request, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use axum::Json;
use dashmap::DashMap;
use serde_json::json;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

const MILLI_SCALE: u64 = 1_000;
const TOKENS_MASK: u64 = 0x00FF_FFFF;
const MAX_BURST_TOKENS: u64 = TOKENS_MASK / MILLI_SCALE;

struct TokenBucket {
    /// Packed `(elapsed_ms << 24) | tokens_milli`.
    state: AtomicU64,
    rps: u64,
    burst_milli: u64,
}

impl TokenBucket {
    fn new(now_ms: u64, rps: u64, burst: u64) -> Self {
        let clamped_burst = burst.clamp(1, MAX_BURST_TOKENS);
        let burst_milli = clamped_burst * MILLI_SCALE;
        let initial = ((now_ms & 0xFF_FFFF_FFFF) << 24) | (burst_milli & TOKENS_MASK);
        Self {
            state: AtomicU64::new(initial),
            rps: rps.max(1),
            burst_milli,
        }
    }

    fn try_acquire(&self, now_ms: u64) -> Result<(), u64> {
        loop {
            let packed = self.state.load(Ordering::Acquire);
            let last_ms = packed >> 24;
            let tokens_milli = packed & TOKENS_MASK;

            let delta_ms = now_ms.saturating_sub(last_ms);
            // 1 token/sec == 1 milli-token/ms
            let refill_milli = delta_ms.saturating_mul(self.rps);
            let available_milli = tokens_milli.saturating_add(refill_milli).min(self.burst_milli);

            if available_milli < MILLI_SCALE {
                let missing_milli = MILLI_SCALE - available_milli;
                let wait_ms = missing_milli.div_ceil(self.rps);
                let retry_after_secs = wait_ms.div_ceil(1000).max(1);
                return Err(retry_after_secs);
            }

            let remaining_milli = available_milli - MILLI_SCALE;
            let new_last_ms = if delta_ms > 0 { now_ms } else { last_ms };
            let next_packed =
                ((new_last_ms & 0xFF_FFFF_FFFF) << 24) | (remaining_milli & TOKENS_MASK);

            if self
                .state
                .compare_exchange_weak(packed, next_packed, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return Ok(());
            }
        }
    }
}

pub struct RateLimiter {
    buckets: DashMap<String, Arc<TokenBucket>>,
    rps: u64,
    burst: u64,
    start: Instant,
}

impl RateLimiter {
    pub fn new(rps: u64, burst: u64) -> Self {
        Self {
            buckets: DashMap::new(),
            rps: rps.max(1),
            burst: burst.max(1),
            start: Instant::now(),
        }
    }

    pub fn check(&self, key: &str) -> Result<(), u64> {
        let now_ms = self.start.elapsed().as_millis() as u64;
        if let Some(bucket) = self.buckets.get(key) {
            return bucket.try_acquire(now_ms);
        }
        let bucket = self
            .buckets
            .entry(key.to_string())
            .or_insert_with(|| Arc::new(TokenBucket::new(now_ms, self.rps, self.burst)))
            .clone();
        bucket.try_acquire(now_ms)
    }
}

pub async fn rate_limit_middleware(
    State(limiter): State<Arc<RateLimiter>>,
    req: Request<Body>,
    next: Next,
) -> Response {
    let path = req.uri().path();
    if path == "/health" || path == "/" || path == "/dashboard" || path.starts_with("/api/admin/") {
        return next.run(req).await;
    }

    let client_key = extract_client_key(&req);
    match limiter.check(&client_key) {
        Ok(()) => next.run(req).await,
        Err(retry_after) => (
            StatusCode::TOO_MANY_REQUESTS,
            [(header::RETRY_AFTER, retry_after.to_string())],
            Json(json!({
                "error": {
                    "message": "Rate limit exceeded; please retry shortly",
                    "type": "kilorouter_error",
                    "code": "rate_limit_exceeded"
                }
            })),
        )
            .into_response(),
    }
}

fn extract_client_key(req: &Request<Body>) -> String {
    if let Some(xff) = req
        .headers()
        .get("x-forwarded-for")
        .and_then(|v| v.to_str().ok())
    {
        if let Some(first) = xff.split(',').next().map(str::trim).filter(|s| !s.is_empty()) {
            return first.to_string();
        }
    }
    if let Some(ConnectInfo(addr)) = req.extensions().get::<ConnectInfo<SocketAddr>>() {
        return addr.ip().to_string();
    }
    "local".to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_bucket_enforces_burst_and_refills() {
        let bucket = TokenBucket::new(0, 10, 3);
        assert!(bucket.try_acquire(0).is_ok());
        assert!(bucket.try_acquire(0).is_ok());
        assert!(bucket.try_acquire(0).is_ok());
        // 4th immediate request fails
        assert!(bucket.try_acquire(0).is_err());

        // After 100ms at 10 rps -> +1 token
        assert!(bucket.try_acquire(100).is_ok());
        assert!(bucket.try_acquire(100).is_err());
    }

    #[test]
    fn rate_limiter_isolates_clients() {
        let limiter = RateLimiter::new(1, 2);
        assert!(limiter.check("10.0.0.1").is_ok());
        assert!(limiter.check("10.0.0.1").is_ok());
        assert!(limiter.check("10.0.0.1").is_err());
        // Different client still has full burst
        assert!(limiter.check("10.0.0.2").is_ok());
    }
}
