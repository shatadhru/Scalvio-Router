use deadpool_redis::redis::AsyncCommands;
use deadpool_redis::{Config as RedisConfig, Pool as RedisPool, Runtime};
use moka::future::Cache;
use serde_json::{Map, Value};
use std::collections::BTreeMap;
use std::time::Duration;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheLayer {
    L1,
    L2,
}

impl CacheLayer {
    pub fn header_value(self) -> &'static str {
        match self {
            Self::L1 => "HIT-L1",
            Self::L2 => "HIT-L2",
        }
    }
}

#[derive(Clone)]
pub struct ResponseCache {
    l1: Cache<String, Vec<u8>>,
    l2: Option<RedisPool>,
    ttl_secs: u64,
}

impl ResponseCache {
    pub async fn new(redis_url: Option<&str>, ttl_secs: u64, max_entries: u64) -> Self {
        let l1 = Cache::builder()
            .max_capacity(max_entries)
            .time_to_live(Duration::from_secs(ttl_secs))
            .build();

        let l2 = match redis_url {
            Some(url) if !url.trim().is_empty() => {
                let cfg = RedisConfig::from_url(url);
                match cfg.create_pool(Some(Runtime::Tokio1)) {
                    Ok(pool) => {
                        let ping_res = tokio::time::timeout(Duration::from_millis(800), async {
                            let mut conn = pool.get().await.map_err(|e| e.to_string())?;
                            deadpool_redis::redis::cmd("PING")
                                .query_async::<String>(&mut conn)
                                .await
                                .map_err(|e| e.to_string())
                        })
                        .await;

                        match ping_res {
                            Ok(Ok(_)) => {
                                tracing::info!(redis_url = %url, "L2 Redis cache connected");
                                Some(pool)
                            }
                            Ok(Err(err)) => {
                                tracing::warn!(
                                    error = %err,
                                    "L2 Redis unreachable; falling back to L1 moka cache only"
                                );
                                None
                            }
                            Err(_) => {
                                tracing::warn!(
                                    "L2 Redis ping timed out; falling back to L1 moka cache only"
                                );
                                None
                            }
                        }
                    }
                    Err(err) => {
                        tracing::warn!(
                            error = %err,
                            "failed to create L2 Redis pool; falling back to L1 moka cache only"
                        );
                        None
                    }
                }
            }
            _ => None,
        };

        Self { l1, l2, ttl_secs }
    }

    pub fn l2_enabled(&self) -> bool {
        self.l2.is_some()
    }

    pub fn l1_entry_count(&self) -> u64 {
        self.l1.entry_count()
    }

    pub async fn flush(&self) -> (u64, bool) {
        self.l1.run_pending_tasks().await;
        let prev_count = self.l1.entry_count();
        self.l1.invalidate_all();
        self.l1.run_pending_tasks().await;

        let mut l2_flushed = false;
        if let Some(pool) = &self.l2 {
            let res = tokio::time::timeout(Duration::from_millis(2000), async {
                let mut conn = pool.get().await.ok()?;
                let mut cursor: u64 = 0;
                loop {
                    let (next_cursor, keys): (u64, Vec<String>) =
                        deadpool_redis::redis::cmd("SCAN")
                            .arg(cursor)
                            .arg("MATCH")
                            .arg("kilorouter:v1:*")
                            .arg("COUNT")
                            .arg(200)
                            .query_async(&mut conn)
                            .await
                            .ok()?;
                    if !keys.is_empty() {
                        let _: Result<(), _> = conn.del(keys).await;
                    }
                    cursor = next_cursor;
                    if cursor == 0 {
                        break;
                    }
                }
                Some(true)
            })
            .await;
            if let Ok(Some(true)) = res {
                l2_flushed = true;
            }
        }

        (prev_count, l2_flushed)
    }

    pub async fn get(&self, key: &str) -> Option<(Vec<u8>, CacheLayer)> {
        if let Some(bytes) = self.l1.get(key).await {
            return Some((bytes, CacheLayer::L1));
        }

        if let Some(pool) = &self.l2 {
            let res = tokio::time::timeout(Duration::from_millis(250), async {
                let mut conn = pool.get().await.ok()?;
                let data: Option<Vec<u8>> = conn.get(key).await.ok()?;
                data
            })
            .await;

            if let Ok(Some(bytes)) = res {
                self.l1.insert(key.to_string(), bytes.clone()).await;
                return Some((bytes, CacheLayer::L2));
            }
        }

        None
    }

    pub async fn set(&self, key: &str, value: Vec<u8>) {
        self.l1.insert(key.to_string(), value.clone()).await;

        if let Some(pool) = &self.l2 {
            let ttl = self.ttl_secs;
            let key_owned = key.to_string();
            let _ = tokio::time::timeout(Duration::from_millis(250), async move {
                if let Ok(mut conn) = pool.get().await {
                    let _: Result<(), _> = conn.set_ex(&key_owned, value, ttl).await;
                }
            })
            .await;
        }
    }
}

/// Returns `Some(cache_key)` for deterministic, non-streaming requests.
pub fn compute_cache_key(payload: &Value) -> Option<String> {
    let obj = payload.as_object()?;
    if obj.get("stream").and_then(Value::as_bool).unwrap_or(false) {
        return None;
    }
    if obj.get("n").and_then(Value::as_u64).unwrap_or(1) != 1 {
        return None;
    }
    let temp = obj.get("temperature").and_then(Value::as_f64).unwrap_or(0.0);
    if !(0.0..=0.2).contains(&temp) {
        return None;
    }

    let model = obj.get("model").cloned().unwrap_or(Value::Null);
    let messages = obj.get("messages").cloned().unwrap_or(Value::Null);
    let tools = obj.get("tools").cloned().unwrap_or(Value::Null);
    let tool_choice = obj.get("tool_choice").cloned().unwrap_or(Value::Null);
    let response_format = obj.get("response_format").cloned().unwrap_or(Value::Null);
    let max_tokens = obj.get("max_tokens").cloned().unwrap_or(Value::Null);
    let temperature = obj.get("temperature").cloned().unwrap_or(Value::Null);
    let top_p = obj.get("top_p").cloned().unwrap_or(Value::Null);
    let seed = obj.get("seed").cloned().unwrap_or(Value::Null);
    let stop = obj.get("stop").cloned().unwrap_or(Value::Null);
    let parallel_tool_calls = obj.get("parallel_tool_calls").cloned().unwrap_or(Value::Null);

    let mut canonical_root = BTreeMap::new();
    canonical_root.insert("model", canonicalize_value(&model));
    canonical_root.insert("messages", canonicalize_value(&messages));
    canonical_root.insert("tools", canonicalize_value(&tools));
    canonical_root.insert("tool_choice", canonicalize_value(&tool_choice));
    canonical_root.insert("response_format", canonicalize_value(&response_format));
    canonical_root.insert("max_tokens", canonicalize_value(&max_tokens));
    canonical_root.insert("temperature", canonicalize_value(&temperature));
    canonical_root.insert("top_p", canonicalize_value(&top_p));
    canonical_root.insert("seed", canonicalize_value(&seed));
    canonical_root.insert("stop", canonicalize_value(&stop));
    canonical_root.insert("parallel_tool_calls", canonicalize_value(&parallel_tool_calls));

    let serialized = serde_json::to_vec(&canonical_root).ok()?;
    let hash = blake3::hash(&serialized);
    Some(format!("kilorouter:v1:{}", hash.to_hex()))
}

fn canonicalize_value(val: &Value) -> Value {
    match val {
        Value::Object(map) => {
            let sorted: BTreeMap<&String, Value> = map
                .iter()
                .map(|(k, v)| (k, canonicalize_value(v)))
                .collect();
            let mut out = Map::new();
            for (k, v) in sorted {
                out.insert(k.clone(), v);
            }
            Value::Object(out)
        }
        Value::Array(arr) => Value::Array(arr.iter().map(canonicalize_value).collect()),
        other => other.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn cache_key_is_canonical_and_skips_streaming_or_high_temp() {
        let a = json!({
            "model": "kilorouter-auto",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {"name": "read_file", "parameters": {"b": 2, "a": 1}}}]
        });
        let b = json!({
            "tools": [{"function": {"parameters": {"a": 1, "b": 2}, "name": "read_file"}, "type": "function"}],
            "messages": [{"content": "hi", "role": "user"}],
            "model": "kilorouter-auto"
        });
        assert_eq!(compute_cache_key(&a), compute_cache_key(&b));

        let c = json!({
            "model": "kilorouter-fast",
            "messages": [{"role": "user", "content": "hi"}]
        });
        assert_ne!(compute_cache_key(&a), compute_cache_key(&c));

        let with_stop = json!({
            "model": "kilorouter-fast",
            "messages": [{"role": "user", "content": "hi"}],
            "stop": ["END"]
        });
        assert_ne!(compute_cache_key(&c), compute_cache_key(&with_stop));

        let streaming = json!({
            "model": "kilorouter-auto",
            "stream": true,
            "messages": [{"role": "user", "content": "hi"}]
        });
        assert!(compute_cache_key(&streaming).is_none());

        let creative = json!({
            "model": "kilorouter-auto",
            "temperature": 0.7,
            "messages": [{"role": "user", "content": "hi"}]
        });
        assert!(compute_cache_key(&creative).is_none());
    }

    #[tokio::test]
    async fn l1_cache_works_and_falls_back_when_redis_unreachable() {
        let cache = ResponseCache::new(Some("redis://127.0.0.1:59999"), 60, 100).await;
        assert!(!cache.l2_enabled());

        assert!(cache.get("missing").await.is_none());
        cache.set("k1", b"hello".to_vec()).await;
        let (val, layer) = cache.get("k1").await.unwrap();
        assert_eq!(val, b"hello");
        assert_eq!(layer, CacheLayer::L1);
    }
}
