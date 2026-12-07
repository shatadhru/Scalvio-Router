use crate::cache::{compute_cache_key, ResponseCache};
use crate::config::Config;
use crate::custom_keys::{
    load_custom_keys, save_custom_keys, validate_and_build_record, AddCustomKeyRequest,
    CustomKeyRecord,
};
use crate::planner;
use crate::planner::gemini::DagTask;
use crate::providers;
use crate::providers::pool::{now_epoch_ms, AcquiredKey, ProviderPool, Tier, DEFAULT_COOLDOWN_MS};
use crate::ratelimit::RateLimiter;
use crate::redact::SecretRedactor;
use crate::skills::{self, Skill};
use crate::synthesizer;
use crate::synthesizer::sse::{stream_with_heartbeat, DEFAULT_HEARTBEAT_INTERVAL};
use crate::synthesizer::SynthesizedOutput;
use crate::verifier::{self, MAX_RETRIES};
use axum::body::Body;
use axum::extract::{Path as AxumPath, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use futures_util::Stream;
use futures_util::TryStreamExt;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::task::{Context, Poll};
use tokio::sync::OwnedSemaphorePermit;
use tokio::task::JoinSet;

const MAX_ATTEMPTS_TIER1: usize = 4;
const MAX_ATTEMPTS_TIER2: usize = 6;
const MAX_ATTEMPTS_TIER3: usize = 2;
const MAX_COOLDOWN_MS: u64 = 300_000;

pub struct AppState {
    pub config: Arc<Config>,
    pub redactor: Arc<std::sync::RwLock<Arc<SecretRedactor>>>,
    pub client: Arc<reqwest::Client>,
    pub pool: Arc<ProviderPool>,
    pub cache: Arc<ResponseCache>,
    pub rate_limiter: Arc<RateLimiter>,
    pub custom_keys: Arc<tokio::sync::Mutex<Vec<CustomKeyRecord>>>,
    pub next_custom_seq: AtomicUsize,
}

impl AppState {
    pub async fn new(config: Config, client: reqwest::Client) -> Arc<Self> {
        let loaded_custom = load_custom_keys(&config.data_dir);
        let pool = ProviderPool::from_config(&config);
        for rec in &loaded_custom {
            if let Err(err) = pool.add_custom_key(rec, &config) {
                tracing::warn!(id = %rec.id, error = %err, "failed to load custom key from disk");
            }
        }

        let redactor = build_redactor(&config, &loaded_custom);
        let cache = ResponseCache::new(
            config.redis_url.as_deref(),
            config.cache_ttl_secs,
            config.cache_max_entries,
        )
        .await;
        let rate_limiter = RateLimiter::new(config.rate_limit_rps, config.rate_limit_burst);

        let initial_seq = loaded_custom.len() + 1;
        Arc::new(Self {
            config: Arc::new(config),
            redactor: Arc::new(std::sync::RwLock::new(Arc::new(redactor))),
            client: Arc::new(client),
            pool: Arc::new(pool),
            cache: Arc::new(cache),
            rate_limiter: Arc::new(rate_limiter),
            custom_keys: Arc::new(tokio::sync::Mutex::new(loaded_custom)),
            next_custom_seq: AtomicUsize::new(initial_seq),
        })
    }

    pub fn current_redactor(&self) -> Arc<SecretRedactor> {
        self.redactor.read().unwrap().clone()
    }

    pub fn refresh_redactor(&self, custom: &[CustomKeyRecord]) {
        let next = Arc::new(build_redactor(&self.config, custom));
        *self.redactor.write().unwrap() = next;
    }
}

fn build_redactor(config: &Config, custom: &[CustomKeyRecord]) -> SecretRedactor {
    let secrets = config
        .all_secrets
        .iter()
        .map(String::as_str)
        .chain(custom.iter().map(|r| r.api_key.as_str()));
    SecretRedactor::new(secrets)
}

pub fn router(state: Arc<AppState>) -> Router {
    let limiter = state.rate_limiter.clone();
    Router::new()
        .route("/", get(dashboard_handler))
        .route("/dashboard", get(dashboard_handler))
        .route("/health", get(health_handler))
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/api/admin/auth-status", get(admin_auth_status))
        .route("/api/admin/overview", get(admin_overview))
        .route("/api/admin/keys", get(admin_list_keys).post(admin_add_key))
        .route("/api/admin/keys/test-all", post(admin_test_all_keys))
        .route("/api/admin/keys/{id}", delete(admin_delete_key))
        .route("/api/admin/keys/{id}/test", post(admin_test_key))
        .route("/api/admin/cache/flush", post(admin_cache_flush))
        .layer(axum::middleware::from_fn_with_state(
            limiter,
            crate::ratelimit::rate_limit_middleware,
        ))
        .with_state(state)
}

async fn dashboard_handler() -> Html<&'static str> {
    Html(include_str!("ui/dashboard.html"))
}

fn is_admin_authorized(state: &AppState, headers: &HeaderMap) -> bool {
    let Some(ref expected) = state.config.admin_token else {
        return true;
    };

    if let Some(auth) = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
    {
        if let Some(bearer) = auth.strip_prefix("Bearer ") {
            if bearer.trim() == expected {
                return true;
            }
        }
    }

    if let Some(tok) = headers.get("x-admin-token").and_then(|v| v.to_str().ok()) {
        if tok.trim() == expected {
            return true;
        }
    }

    false
}

fn unauthorized_admin_response() -> Response {
    (
        StatusCode::UNAUTHORIZED,
        Json(json!({
            "error": "Unauthorized: valid KILOROUTER_ADMIN_TOKEN required",
            "auth_required": true
        })),
    )
        .into_response()
}

async fn admin_auth_status(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> impl IntoResponse {
    let auth_required = state.config.admin_token.is_some();
    let authenticated = is_admin_authorized(&state, &headers);
    Json(json!({
        "auth_required": auth_required,
        "authenticated": authenticated
    }))
}

async fn admin_overview(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Response {
    if !is_admin_authorized(&state, &headers) {
        return unauthorized_admin_response();
    }

    let (t1, t2, t3) = state.pool.tier_counts();
    let planner = state.pool.planner_count();
    let snapshots = state.pool.snapshot_all();
    let total_keys = snapshots.len();
    let healthy = snapshots.iter().filter(|k| k.health_state == "healthy").count();
    let cooldown = snapshots.iter().filter(|k| k.health_state == "cooldown").count();
    let circuit_open = snapshots
        .iter()
        .filter(|k| k.health_state == "circuit_open")
        .count();
    let half_open = snapshots.iter().filter(|k| k.health_state == "half_open").count();
    let custom_keys_count = snapshots.iter().filter(|k| k.source == "custom").count();

    Json(json!({
        "service": "kilorouter",
        "auth_mode": if state.config.admin_token.is_some() { "protected" } else { "local_unprotected" },
        "tiers": {
            "tier1": t1,
            "tier2": t2,
            "tier3": t3,
            "planner": planner
        },
        "health_summary": {
            "total_keys": total_keys,
            "healthy": healthy,
            "cooldown": cooldown,
            "circuit_open": circuit_open,
            "half_open": half_open
        },
        "cache": {
            "l1_enabled": true,
            "l1_entry_count": state.cache.l1_entry_count(),
            "l2_redis_enabled": state.cache.l2_enabled(),
            "ttl_secs": state.config.cache_ttl_secs,
            "max_entries": state.config.cache_max_entries
        },
        "rate_limit": {
            "rps": state.config.rate_limit_rps,
            "burst": state.config.rate_limit_burst
        },
        "skills": [
            {"name": "impeccable", "description": "UI/UX hierarchy, typography, contrast, and anti-slop polish"},
            {"name": "modern-web-guidance", "description": "Native HTML/CSS/DOM APIs, Grid, <dialog>, CWV"},
            {"name": "superpower", "description": "Read-before-edit, root-cause debug, verify-first"},
            {"name": "gstack", "description": "Edge cases, concurrency, security validation"}
        ],
        "redactor_patterns": state.current_redactor().pattern_count(),
        "custom_keys_count": custom_keys_count
    }))
    .into_response()
}

async fn admin_list_keys(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Response {
    if !is_admin_authorized(&state, &headers) {
        return unauthorized_admin_response();
    }
    let keys = state.pool.snapshot_all();
    Json(json!({ "keys": keys })).into_response()
}

async fn admin_add_key(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<AddCustomKeyRequest>,
) -> Response {
    if !is_admin_authorized(&state, &headers) {
        return unauthorized_admin_response();
    }

    let mut guard = state.custom_keys.lock().await;
    let seq = state.next_custom_seq.fetch_add(1, Ordering::Relaxed);
    let record = match validate_and_build_record(req, now_epoch_ms(), seq) {
        Ok(r) => r,
        Err(msg) => {
            return (StatusCode::BAD_REQUEST, Json(json!({ "error": msg }))).into_response();
        }
    };

    let snapshot = match state.pool.add_custom_key(&record, &state.config) {
        Ok(s) => s,
        Err(msg) => {
            return (StatusCode::BAD_REQUEST, Json(json!({ "error": msg }))).into_response();
        }
    };

    guard.push(record);
    if let Err(err) = save_custom_keys(&state.config.data_dir, &guard) {
        let _ = state.pool.remove_custom_key(&snapshot.id);
        guard.pop();
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": err })),
        )
            .into_response();
    }
    state.refresh_redactor(&guard);

    (StatusCode::CREATED, Json(snapshot)).into_response()
}

async fn admin_delete_key(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> Response {
    if !is_admin_authorized(&state, &headers) {
        return unauthorized_admin_response();
    }

    match state.pool.remove_custom_key(&id) {
        Ok(true) => {
            let mut guard = state.custom_keys.lock().await;
            guard.retain(|k| k.id != id);
            if let Err(err) = save_custom_keys(&state.config.data_dir, &guard) {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({ "error": err })),
                )
                    .into_response();
            }
            state.refresh_redactor(&guard);
            Json(json!({ "deleted": true, "id": id })).into_response()
        }
        Ok(false) => (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": format!("Key '{id}' not found") })),
        )
            .into_response(),
        Err(msg) => (StatusCode::FORBIDDEN, Json(json!({ "error": msg }))).into_response(),
    }
}

async fn admin_test_key(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> Response {
    if !is_admin_authorized(&state, &headers) {
        return unauthorized_admin_response();
    }

    let redactor = state.current_redactor();
    if let Some(planner) = state.pool.get_planner_by_id(&id) {
        let res = providers::probe_planner_entry(1, &planner, &state.client, &redactor).await;
        return Json(res).into_response();
    }
    if let Some(entry) = state.pool.get_entry_by_id(&id) {
        let res = providers::probe_pool_entry(1, &entry, &state.client, &redactor).await;
        return Json(res).into_response();
    }

    (
        StatusCode::NOT_FOUND,
        Json(json!({ "error": format!("Key '{id}' not found") })),
    )
        .into_response()
}

async fn admin_test_all_keys(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Response {
    if !is_admin_authorized(&state, &headers) {
        return unauthorized_admin_response();
    }

    let redactor = state.current_redactor();
    let results = providers::probe_all_pool(&state.pool, &state.client, redactor).await;
    let total = results.len();
    let passed = results.iter().filter(|r| r.ok).count();
    let failed = total.saturating_sub(passed);
    Json(json!({
        "total": total,
        "passed": passed,
        "failed": failed,
        "results": results
    }))
    .into_response()
}

async fn admin_cache_flush(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Response {
    if !is_admin_authorized(&state, &headers) {
        return unauthorized_admin_response();
    }
    let (l1_evicted, l2_flushed) = state.cache.flush().await;
    Json(json!({
        "ok": true,
        "l1_evicted": l1_evicted,
        "l2_flushed": l2_flushed
    }))
    .into_response()
}

async fn health_handler(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let (t1, t2, t3) = state.pool.tier_counts();
    Json(json!({
        "status": "ok",
        "service": "kilorouter",
        "keys_loaded": state.pool.total_pool_keys() + state.pool.planner_count(),
        "pool_keys": state.pool.total_pool_keys(),
        "tiers": {
            "tier1": t1,
            "tier2": t2,
            "tier3": t3
        },
        "l2_redis_enabled": state.cache.l2_enabled(),
        "redactor_patterns": state.current_redactor().pattern_count()
    }))
}

async fn list_models() -> impl IntoResponse {
    let supported_params = json!([
        "tools",
        "tool_choice",
        "parallel_tool_calls",
        "stream",
        "stream_options",
        "temperature",
        "top_p",
        "max_tokens",
        "stop"
    ]);
    let capabilities = json!({
        "tools": true,
        "function_calling": true,
        "streaming": true
    });

    Json(json!({
        "object": "list",
        "data": [
            {
                "id": "kilorouter-auto",
                "object": "model",
                "created": 1735689600u64,
                "owned_by": "kilorouter",
                "context_length": 131072,
                "max_tokens": 8192,
                "supports_tools": true,
                "supported_parameters": supported_params,
                "capabilities": capabilities
            },
            {
                "id": "kilorouter-fast",
                "object": "model",
                "created": 1735689600u64,
                "owned_by": "kilorouter",
                "context_length": 131072,
                "max_tokens": 8192,
                "supports_tools": true,
                "supported_parameters": supported_params,
                "capabilities": capabilities
            },
            {
                "id": "kilorouter-pro",
                "object": "model",
                "created": 1735689600u64,
                "owned_by": "kilorouter",
                "context_length": 131072,
                "max_tokens": 16384,
                "supports_tools": true,
                "supported_parameters": supported_params,
                "capabilities": capabilities
            }
        ]
    }))
}

async fn chat_completions(
    State(state): State<Arc<AppState>>,
    Json(mut payload): Json<Value>,
) -> Response {
    let Some(obj) = payload.as_object() else {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "Request body must be a JSON object",
        );
    };

    let requested_model = obj
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("kilorouter-auto")
        .to_string();
    let is_stream = obj.get("stream").and_then(Value::as_bool).unwrap_or(false);

    log_tools_schema(obj, &requested_model, is_stream);

    // Scrub any accidentally included .env secrets from outbound payloads.
    state.current_redactor().redact_json(&mut payload);

    // Stage 1: L1/L2 cache-aside lookup for deterministic non-streaming requests.
    let cache_key = compute_cache_key(&payload);
    if let Some(ref key) = cache_key {
        if let Some((cached_bytes, layer)) = state.cache.get(key).await {
            tracing::info!(
                model = %requested_model,
                cache = layer.header_value(),
                "cache hit"
            );
            let mut headers = HeaderMap::new();
            headers.insert(
                header::CONTENT_TYPE,
                HeaderValue::from_static("application/json"),
            );
            headers.insert(
                "x-kilorouter-cache",
                HeaderValue::from_static(layer.header_value()),
            );
            headers.insert("x-kilorouter-route", HeaderValue::from_static("cache"));
            headers.insert("x-kilorouter-skills", HeaderValue::from_static("none"));
            headers.insert("x-kilorouter-provider", HeaderValue::from_static("cache"));
            return (StatusCode::OK, headers, cached_bytes).into_response();
        }
    }

    // Stage 2: Fast-Path Classifier vs Gemini DAG Planner.
    if let Some(reason) = planner::should_use_fast_path(&payload, state.pool.planner_count() > 0)
    {
        let selected_skills = skills::select_skills_for_payload(&payload);
        skills::inject_skills_into_payload(&mut payload, &selected_skills);
        let skills_header = format_skills_header(&selected_skills);
        tracing::info!(
            model = %requested_model,
            reason = reason,
            stream = is_stream,
            skills = %skills_header,
            "stage 2 fast-path -> routing directly to stage 3"
        );
        return execute_direct_stage3(
            state,
            requested_model,
            is_stream,
            payload,
            cache_key,
            skills_header,
        )
        .await;
    }

    tracing::info!(
        model = %requested_model,
        stream = is_stream,
        "stage 2 complex task -> invoking Gemini DAG planner & stages 3-5"
    );

    let request_id = format!("chatcmpl-kilo-{}", now_epoch_ms());
    if is_stream {
        let state_clone = state.clone();
        let model_clone = requested_model.clone();
        let req_id_clone = request_id.clone();
        let stream = stream_with_heartbeat(
            req_id_clone,
            model_clone,
            DEFAULT_HEARTBEAT_INTERVAL,
            async move { execute_dag_pipeline(&state_clone, &requested_model, &payload).await },
        );
        let body = Body::from_stream(stream);
        let mut headers = HeaderMap::new();
        headers.insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("text/event-stream; charset=utf-8"),
        );
        headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
        headers.insert(header::CONNECTION, HeaderValue::from_static("keep-alive"));
        headers.insert("x-accel-buffering", HeaderValue::from_static("no"));
        headers.insert("x-kilorouter-mode", HeaderValue::from_static("dag-pipeline"));
        headers.insert("x-kilorouter-route", HeaderValue::from_static("dag-pipeline"));
        headers.insert("x-kilorouter-provider", HeaderValue::from_static("dag-workers"));
        headers.insert("x-kilorouter-skills", HeaderValue::from_static("planner-selected"));
        headers.insert("x-kilorouter-cache", HeaderValue::from_static("BYPASS"));
        return (StatusCode::OK, headers, body).into_response();
    }

    match execute_dag_pipeline(&state, &requested_model, &payload).await {
        Ok(synth) => {
            let body_val =
                synthesizer::build_non_stream_response(&request_id, &requested_model, &synth);
            let bytes = serde_json::to_vec(&body_val).unwrap_or_default();
            let mut headers = HeaderMap::new();
            headers.insert(
                header::CONTENT_TYPE,
                HeaderValue::from_static("application/json"),
            );
            headers.insert("x-kilorouter-mode", HeaderValue::from_static("dag-pipeline"));
            headers.insert("x-kilorouter-route", HeaderValue::from_static("dag-pipeline"));
            headers.insert("x-kilorouter-provider", HeaderValue::from_static("dag-workers"));
            headers.insert("x-kilorouter-skills", HeaderValue::from_static("planner-selected"));
            if let Some(ref key) = cache_key {
                state.cache.set(key, bytes.clone()).await;
                headers.insert("x-kilorouter-cache", HeaderValue::from_static("MISS"));
            } else {
                headers.insert("x-kilorouter-cache", HeaderValue::from_static("BYPASS"));
            }
            (StatusCode::OK, headers, bytes).into_response()
        }
        Err(err_msg) => openai_error(StatusCode::BAD_GATEWAY, "pipeline_error", &err_msg),
    }
}

fn format_skills_header(selected: &[Skill]) -> String {
    if selected.is_empty() {
        "none".to_string()
    } else {
        selected
            .iter()
            .map(|s| s.as_str())
            .collect::<Vec<_>>()
            .join(",")
    }
}

async fn execute_direct_stage3(
    state: Arc<AppState>,
    requested_model: String,
    is_stream: bool,
    payload: Value,
    cache_key: Option<String>,
    skills_header: String,
) -> Response {
    match dispatch_stage3_pool(&state, &requested_model, &payload).await {
        Ok((resp, mut acquired)) => {
            let key_id = acquired.entry.id.clone();
            let provider_name = acquired.entry.provider.as_str();
            let permits = acquired.take_permits();
            tracing::info!(
                provider = provider_name,
                key_id = %key_id,
                model = %requested_model,
                stream = is_stream,
                "upstream completion succeeded"
            );
            forward_and_maybe_cache(
                resp,
                is_stream,
                &key_id,
                &skills_header,
                cache_key.as_deref(),
                &state.cache,
                permits,
            )
            .await
        }
        Err(err_resp) => err_resp,
    }
}

enum PoolDispatchErr {
    BadRequest(String),
    UpstreamFailed(Option<u16>),
}

async fn dispatch_stage3_raw(
    state: &AppState,
    requested_model: &str,
    payload: &Value,
) -> Result<(reqwest::Response, AcquiredKey), PoolDispatchErr> {
    let tiers = [
        (Tier::Tier1, MAX_ATTEMPTS_TIER1),
        (Tier::Tier2, MAX_ATTEMPTS_TIER2),
        (Tier::Tier3, MAX_ATTEMPTS_TIER3),
    ];

    let mut tried_ids: Vec<String> = Vec::new();
    let mut last_error_status: Option<u16> = None;
    let mut last_bad_request: Option<String> = None;
    let mut use_minimal_payload = false;
    let has_non_empty_messages = payload
        .get("messages")
        .and_then(Value::as_array)
        .is_some_and(|m| !m.is_empty());

    for (tier, max_attempts) in tiers {
        for _ in 0..max_attempts {
            let Some(mut acquired) = state.pool.acquire_next_in_tier(tier, &tried_ids) else {
                break;
            };
            let key_id = acquired.entry.id.clone();
            let provider_name = acquired.entry.provider.as_str();
            tried_ids.push(key_id.clone());

            let mut upstream_payload = payload.clone();
            if let Some(map) = upstream_payload.as_object_mut() {
                let mapped_model = acquired
                    .entry
                    .model_override
                    .clone()
                    .unwrap_or_else(|| acquired.entry.provider.map_model(requested_model));
                map.insert("model".to_string(), Value::String(mapped_model));
                if use_minimal_payload {
                    strip_to_minimal_core_payload(map);
                } else {
                    sanitize_upstream_payload(map);
                }
            }

            let redactor = state.current_redactor();
            match dispatch_upstream(
                &state.client,
                &acquired.entry.chat_url,
                &acquired.entry.api_key,
                &upstream_payload,
            )
            .await
            {
                Ok(resp) if resp.status().is_success() => {
                    acquired.record_success();
                    return Ok((resp, acquired));
                }
                Ok(resp) => {
                    let status = resp.status();
                    if status == reqwest::StatusCode::BAD_REQUEST {
                        acquired.release_neutral();
                        let body_preview = read_error_preview(resp, &redactor).await;
                        if !has_non_empty_messages {
                            tracing::warn!(
                                provider = provider_name,
                                key_id = %key_id,
                                status = %status,
                                detail = %body_preview,
                                "upstream rejected empty-messages request with 400; returning without fallback"
                            );
                            return Err(PoolDispatchErr::BadRequest(body_preview));
                        }
                        use_minimal_payload = true;
                        last_bad_request = Some(body_preview.clone());
                        tracing::warn!(
                            provider = provider_name,
                            key_id = %key_id,
                            status = %status,
                            detail = %body_preview,
                            "upstream rejected request with 400; failing over with minimal core payload"
                        );
                        continue;
                    }
                    if status == reqwest::StatusCode::TOO_MANY_REQUESTS {
                        acquired.record_rate_limit();
                    }
                    last_error_status = Some(status.as_u16());
                    if status == reqwest::StatusCode::PAYLOAD_TOO_LARGE {
                        // Payload exceeded this provider's limit; keep key healthy for smaller requests and fail over.
                        acquired.release_neutral();
                        let body_preview = read_error_preview(resp, &redactor).await;
                        tracing::warn!(
                            provider = provider_name,
                            key_id = %key_id,
                            status = %status,
                            detail = %body_preview,
                            "upstream returned 413 Payload Too Large; failing over to next provider"
                        );
                        continue;
                    }
                    let default_cd = if matches!(
                        status,
                        reqwest::StatusCode::UNAUTHORIZED
                            | reqwest::StatusCode::PAYMENT_REQUIRED
                            | reqwest::StatusCode::FORBIDDEN
                    ) {
                        MAX_COOLDOWN_MS
                    } else {
                        DEFAULT_COOLDOWN_MS
                    };
                    let cooldown_ms = parse_retry_after_ms(resp.headers()).unwrap_or(default_cd);
                    acquired.record_failure(now_epoch_ms(), cooldown_ms);
                    let body_preview = read_error_preview(resp, &redactor).await;
                    tracing::warn!(
                        provider = provider_name,
                        key_id = %key_id,
                        status = %status,
                        cooldown_ms = cooldown_ms,
                        detail = %body_preview,
                        "upstream attempt failed; rotating/failing over"
                    );
                }
                Err(err) => {
                    acquired.record_failure(now_epoch_ms(), DEFAULT_COOLDOWN_MS);
                    tracing::warn!(
                        provider = provider_name,
                        key_id = %key_id,
                        error = %redactor.redact_str(&err.to_string()),
                        "upstream transport error; rotating/failing over"
                    );
                }
            }
        }
    }

    if last_error_status.is_none() {
        if let Some(msg) = last_bad_request {
            return Err(PoolDispatchErr::BadRequest(msg));
        }
    }
    Err(PoolDispatchErr::UpstreamFailed(last_error_status))
}

async fn dispatch_stage3_pool(
    state: &AppState,
    requested_model: &str,
    payload: &Value,
) -> Result<(reqwest::Response, AcquiredKey), Response> {
    match dispatch_stage3_raw(state, requested_model, payload).await {
        Ok(ok) => Ok(ok),
        Err(PoolDispatchErr::BadRequest(msg)) => {
            Err(openai_error(StatusCode::BAD_REQUEST, "invalid_request_error", &msg))
        }
        Err(PoolDispatchErr::UpstreamFailed(Some(status))) => Err(openai_error(
            StatusCode::BAD_GATEWAY,
            "upstream_error",
            &format!("All upstream providers failed (last status {status})"),
        )),
        Err(PoolDispatchErr::UpstreamFailed(None)) => Err(openai_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "no_available_provider",
            "No available upstream provider succeeded for this request",
        )),
    }
}

async fn execute_stage3_json(
    state: &AppState,
    requested_model: &str,
    payload: &Value,
) -> Result<SynthesizedOutput, String> {
    let mut non_stream = payload.clone();
    if let Some(map) = non_stream.as_object_mut() {
        map.insert("stream".to_string(), Value::Bool(false));
        map.remove("stream_options");
    }
    let (resp, _acquired) = dispatch_stage3_raw(state, requested_model, &non_stream)
        .await
        .map_err(|e| match e {
            PoolDispatchErr::BadRequest(msg) => format!("upstream 400: {msg}"),
            PoolDispatchErr::UpstreamFailed(Some(st)) => {
                format!("all upstream providers failed (last status {st})")
            }
            PoolDispatchErr::UpstreamFailed(None) => {
                "no available upstream provider succeeded".to_string()
            }
        })?;
    let body: Value = resp
        .json()
        .await
        .map_err(|e| format!("failed to parse worker JSON: {e}"))?;
    if body.pointer("/choices/0/message").is_none() {
        if let Some(err_val) = body.get("error") {
            let err_str = err_val.to_string();
            let redacted = state.current_redactor().redact_str(&err_str).into_owned();
            return Err(format!("upstream returned error payload: {redacted}"));
        }
    }
    Ok(synthesizer::parse_worker_response(&body))
}

async fn execute_dag_pipeline(
    state: &Arc<AppState>,
    requested_model: &str,
    payload: &Value,
) -> Result<SynthesizedOutput, String> {
    let messages = payload
        .get("messages")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let allowed_tools = synthesizer::extract_allowed_tool_names(payload);
    let tools_summary = if allowed_tools.is_empty() {
        "none".to_string()
    } else {
        allowed_tools.join(", ")
    };

    let user_goal = messages
        .iter()
        .rev()
        .find(|m| m.get("role").and_then(Value::as_str) == Some("user"))
        .and_then(planner::slicer::message_text)
        .map(|s| planner::strip_environment_details(&s))
        .unwrap_or_default();
    let clean_messages: Vec<Value> = messages
        .iter()
        .filter(|m| m.get("role").and_then(Value::as_str) == Some("user"))
        .filter_map(planner::slicer::message_text)
        .map(|s| json!({ "role": "user", "content": planner::strip_environment_details(&s) }))
        .collect();
    let file_hints = planner::slicer::extract_file_mentions(&clean_messages);

    let redactor = state.current_redactor();
    let planner_keys = state.pool.all_planner_keys();
    let plan = match planner::gemini::plan_dag(
        &state.client,
        &planner_keys,
        &redactor,
        &user_goal,
        &file_hints,
        &tools_summary,
    )
    .await
    {
        Ok(p) => p,
        Err(err) => {
            tracing::warn!(error = %err, "Gemini DAG planner failed; falling back to direct Stage 3");
            return execute_stage3_json(state, requested_model, payload).await;
        }
    };

    let selected_skills = skills::parse_skills_list(&plan.skills);
    let tasks = plan.tasks;

    let waves = match planner::topological_waves(&tasks) {
        Ok(w) => w,
        Err(err) => {
            tracing::warn!(error = %err, "invalid DAG topology; falling back to direct Stage 3");
            return execute_stage3_json(state, requested_model, payload).await;
        }
    };

    let mut dep_outputs: HashMap<String, String> = HashMap::new();
    let mut task_results: HashMap<String, SynthesizedOutput> = HashMap::new();
    let mut ordered_ids: Vec<String> = Vec::new();
    let mut all_prechecks_ok = true;

    for (wave_idx, wave) in waves.into_iter().enumerate() {
        tracing::info!(
            wave = wave_idx,
            tasks_in_wave = wave.len(),
            "executing DAG wave concurrently"
        );
        let mut set = JoinSet::new();
        for task in wave {
            let state_c = state.clone();
            let model_c = effective_task_model(requested_model, task.model_tier).to_string();
            let payload_c = payload.clone();
            let msgs_c = messages.clone();
            let dep_c = dep_outputs.clone();
            let allowed_c = allowed_tools.clone();
            let skills_c = selected_skills.clone();
            set.spawn(async move {
                let res = execute_subtask_with_precheck(
                    &state_c,
                    &model_c,
                    &payload_c,
                    &msgs_c,
                    &task,
                    &dep_c,
                    &allowed_c,
                    &skills_c,
                    None,
                )
                .await;
                (task.id, res)
            });
        }

        while let Some(joined) = set.join_next().await {
            let (task_id, res) = joined.map_err(|e| format!("DAG worker join error: {e}"))?;
            let (out, precheck_ok) = res?;
            all_prechecks_ok &= precheck_ok;
            let summary_text = if !out.tool_calls.is_empty() {
                out.tool_calls
                    .iter()
                    .map(|tc| format!("{}({})", tc.name, tc.arguments))
                    .collect::<Vec<_>>()
                    .join("\n")
            } else {
                out.content.clone().unwrap_or_default()
            };
            dep_outputs.insert(task_id.clone(), summary_text);
            ordered_ids.push(task_id.clone());
            task_results.insert(task_id, out);
        }
    }

    // Stage 4: Skip slow AI Critic when deterministic pre-check passes on <=2 subtasks for non-pro models
    let skip_ai_critic = requested_model != "kilorouter-pro" && tasks.len() <= 2 && all_prechecks_ok;
    if skip_ai_critic {
        tracing::info!(
            model = %requested_model,
            tasks = tasks.len(),
            "stage 4: deterministic pre-check passed on simple DAG; skipping AI critic"
        );
    }

    // Stage 4: AI Critic + Bounded Retry (MAX_RETRIES = 2)
    for attempt in 0..if skip_ai_critic { 0 } else { MAX_RETRIES } {
        let snapshot: Vec<(String, SynthesizedOutput)> = ordered_ids
            .iter()
            .filter_map(|id| task_results.get(id).map(|o| (id.clone(), o.clone())))
            .collect();

        let verdict = match tokio::time::timeout(
            std::time::Duration::from_secs(12),
            verifier::critique_dag_outputs(
                &state.client,
                &state.config,
                &redactor,
                &user_goal,
                &tasks,
                &snapshot,
            ),
        )
        .await
        {
            Ok(v) => v,
            Err(_) => {
                tracing::warn!("stage 4 AI critic timed out after 12s; approving gracefully");
                break;
            }
        };

        if verdict.approved || verdict.failed_task_ids.is_empty() {
            break;
        }

        tracing::warn!(
            attempt = attempt + 1,
            failed = ?verdict.failed_task_ids,
            "AI critic rejected subtasks; retrying with feedback"
        );

        let mut retry_set = JoinSet::new();
        for failed_id in &verdict.failed_task_ids {
            if let Some(task) = tasks.iter().find(|t| &t.id == failed_id).cloned() {
                let state_c = state.clone();
                let model_c = effective_task_model(requested_model, task.model_tier).to_string();
                let payload_c = payload.clone();
                let msgs_c = messages.clone();
                let dep_c = dep_outputs.clone();
                let allowed_c = allowed_tools.clone();
                let skills_c = selected_skills.clone();
                let fb = verdict.feedback.clone();
                retry_set.spawn(async move {
                    let res = execute_subtask_with_precheck(
                        &state_c,
                        &model_c,
                        &payload_c,
                        &msgs_c,
                        &task,
                        &dep_c,
                        &allowed_c,
                        &skills_c,
                        Some(&fb),
                    )
                    .await;
                    (task.id, res)
                });
            }
        }

        while let Some(joined) = retry_set.join_next().await {
            if let Ok((tid, Ok((new_out, _)))) = joined {
                task_results.insert(tid, new_out);
            }
        }
    }

    let final_outputs: Vec<SynthesizedOutput> = ordered_ids
        .iter()
        .filter_map(|id| task_results.remove(id))
        .collect();
    Ok(synthesizer::aggregate_dag_outputs(&final_outputs))
}

fn effective_task_model(
    requested_model: &str,
    tier: planner::gemini::ModelTier,
) -> &'static str {
    if requested_model == "kilorouter-fast" {
        "kilorouter-tier-small"
    } else {
        tier.virtual_model()
    }
}

#[allow(clippy::too_many_arguments)]
async fn execute_subtask_with_precheck(
    state: &AppState,
    requested_model: &str,
    base_payload: &Value,
    messages: &[Value],
    task: &DagTask,
    dep_outputs: &HashMap<String, String>,
    allowed_tools: &[String],
    selected_skills: &[Skill],
    critic_feedback: Option<&str>,
) -> Result<(SynthesizedOutput, bool), String> {
    let mut feedback = critic_feedback.map(ToString::to_string);

    for attempt in 0..=MAX_RETRIES {
        let mut sliced_msgs = planner::slicer::slice_context_for_task(messages, task, dep_outputs);
        if let Some(ref fb) = feedback {
            sliced_msgs.push(json!({
                "role": "user",
                "content": format!("Previous attempt failed verification:\n{fb}\nPlease fix and output valid code/tool calls.")
            }));
        }

        let mut worker_payload = base_payload.clone();
        if let Some(map) = worker_payload.as_object_mut() {
            map.insert("messages".to_string(), Value::Array(sliced_msgs));
            map.insert("stream".to_string(), Value::Bool(false));
            map.remove("stream_options");
        }
        skills::inject_skills_into_payload(&mut worker_payload, selected_skills);

        let out = execute_stage3_json(state, requested_model, &worker_payload).await?;
        let precheck = verifier::deterministic_precheck(&out, &task.target_files, allowed_tools);
        if precheck.ok || attempt == MAX_RETRIES {
            return Ok((out, precheck.ok));
        }

        tracing::warn!(
            task_id = %task.id,
            attempt = attempt + 1,
            errors = ?precheck.errors,
            "deterministic pre-check failed; retrying subtask"
        );
        feedback = Some(precheck.errors.join("; "));
    }

    unreachable!("loop always returns on attempt == MAX_RETRIES")
}

fn sanitize_upstream_payload(map: &mut serde_json::Map<String, Value>) {
    map.retain(|k, _| {
        matches!(
            k.as_str(),
            "model"
                | "messages"
                | "temperature"
                | "top_p"
                | "max_tokens"
                | "stream"
                | "stream_options"
                | "stop"
                | "seed"
                | "tools"
                | "tool_choice"
                | "parallel_tool_calls"
                | "response_format"
                | "presence_penalty"
                | "frequency_penalty"
                | "n"
        )
    });

    if map.get("stream").is_some_and(Value::is_null) {
        map.remove("stream");
    }
    let is_stream = map.get("stream").and_then(Value::as_bool).unwrap_or(false);
    if !is_stream || map.get("stream_options").is_some_and(Value::is_null) {
        map.remove("stream_options");
    }

    let has_tools = matches!(map.get("tools"), Some(Value::Array(arr)) if !arr.is_empty());
    if !has_tools {
        if map
            .get("tools")
            .is_some_and(|v| v.is_null() || v.as_array().is_some_and(Vec::is_empty))
        {
            map.remove("tools");
        }
        map.remove("tool_choice");
        map.remove("parallel_tool_calls");
    } else {
        if map.get("tool_choice").is_some_and(Value::is_null) {
            map.remove("tool_choice");
        }
        if map.get("parallel_tool_calls").is_some_and(Value::is_null) {
            map.remove("parallel_tool_calls");
        }
    }

    if let Some(Value::Array(messages)) = map.get_mut("messages") {
        for msg in messages.iter_mut() {
            if let Some(msg_obj) = msg.as_object_mut() {
                msg_obj.retain(|k, _| {
                    matches!(
                        k.as_str(),
                        "role" | "content" | "name" | "tool_calls" | "tool_call_id"
                    )
                });
            }
        }
    }
}

fn strip_to_minimal_core_payload(map: &mut serde_json::Map<String, Value>) {
    map.retain(|k, _| {
        matches!(
            k.as_str(),
            "model" | "messages" | "stream" | "tools" | "tool_choice"
        )
    });
    sanitize_upstream_payload(map);
}

fn log_tools_schema(obj: &serde_json::Map<String, Value>, model: &str, stream: bool) {
    let tool_choice = obj.get("tool_choice").map(|v| v.to_string());
    if let Some(tools) = obj.get("tools").and_then(Value::as_array) {
        let tool_names: Vec<&str> = tools
            .iter()
            .filter_map(|t| {
                t.get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(Value::as_str)
            })
            .collect();
        tracing::info!(
            model = %model,
            stream = stream,
            tools_count = tools.len(),
            tool_names = ?tool_names,
            tool_choice = ?tool_choice,
            "received chat completion with tools schema"
        );
        tracing::debug!(tools_schema = ?tools, "kilo code tools schema");
    } else {
        tracing::info!(
            model = %model,
            stream = stream,
            tools_count = 0,
            tool_choice = ?tool_choice,
            "received chat completion"
        );
    }
}

async fn dispatch_upstream(
    client: &reqwest::Client,
    url: &str,
    api_key: &str,
    payload: &Value,
) -> Result<reqwest::Response, reqwest::Error> {
    client
        .post(url)
        .bearer_auth(api_key)
        .header(reqwest::header::CONTENT_TYPE, "application/json")
        .json(payload)
        .send()
        .await
}

struct PermitStream<S> {
    inner: Pin<Box<S>>,
    _permits: (Option<OwnedSemaphorePermit>, Option<OwnedSemaphorePermit>),
}

impl<S, T, E> Stream for PermitStream<S>
where
    S: Stream<Item = Result<T, E>>,
{
    type Item = Result<T, E>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.inner.as_mut().poll_next(cx)
    }
}

async fn forward_and_maybe_cache(
    resp: reqwest::Response,
    is_stream: bool,
    key_id: &str,
    skills_header: &str,
    cache_key: Option<&str>,
    cache: &ResponseCache,
    permits: (Option<OwnedSemaphorePermit>, Option<OwnedSemaphorePermit>),
) -> Response {
    let status = StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::OK);

    if is_stream {
        let stream = PermitStream {
            inner: Box::pin(resp.bytes_stream().map_err(std::io::Error::other)),
            _permits: permits,
        };
        let body = Body::from_stream(stream);
        let mut headers = HeaderMap::new();
        headers.insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("text/event-stream; charset=utf-8"),
        );
        headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
        headers.insert(header::CONNECTION, HeaderValue::from_static("keep-alive"));
        headers.insert("x-accel-buffering", HeaderValue::from_static("no"));
        headers.insert("x-kilorouter-route", HeaderValue::from_static("fast-path"));
        headers.insert("x-kilorouter-cache", HeaderValue::from_static("BYPASS"));
        if let Ok(val) = HeaderValue::from_str(skills_header) {
            headers.insert("x-kilorouter-skills", val);
        }
        if let Ok(val) = HeaderValue::from_str(key_id) {
            headers.insert("x-kilorouter-provider", val);
        }
        (status, headers, body).into_response()
    } else {
        match resp.bytes().await {
            Ok(bytes) => {
                let mut headers = HeaderMap::new();
                headers.insert(
                    header::CONTENT_TYPE,
                    HeaderValue::from_static("application/json"),
                );
                headers.insert("x-kilorouter-route", HeaderValue::from_static("fast-path"));
                if let Ok(val) = HeaderValue::from_str(skills_header) {
                    headers.insert("x-kilorouter-skills", val);
                }
                if let Ok(val) = HeaderValue::from_str(key_id) {
                    headers.insert("x-kilorouter-provider", val);
                }
                if let Some(key) = cache_key {
                    cache.set(key, bytes.to_vec()).await;
                    headers.insert("x-kilorouter-cache", HeaderValue::from_static("MISS"));
                } else {
                    headers.insert("x-kilorouter-cache", HeaderValue::from_static("BYPASS"));
                }
                (status, headers, bytes).into_response()
            }
            Err(_) => openai_error(
                StatusCode::BAD_GATEWAY,
                "upstream_read_error",
                "Failed to read upstream JSON response",
            ),
        }
    }
}

async fn read_error_preview(resp: reqwest::Response, redactor: &SecretRedactor) -> String {
    match resp.text().await {
        Ok(text) => {
            let redacted = redactor.redact_str(&text);
            let mut preview: String = redacted.chars().take(240).collect();
            if redacted.chars().count() > 240 {
                preview.push_str("...");
            }
            preview
        }
        Err(_) => "<unreadable upstream error body>".to_string(),
    }
}

fn parse_retry_after_ms(headers: &reqwest::header::HeaderMap) -> Option<u64> {
    headers
        .get(reqwest::header::RETRY_AFTER)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<f64>().ok())
        .filter(|secs| secs.is_finite() && *secs >= 0.0)
        .map(|secs| (secs * 1000.0).ceil() as u64)
        .map(|ms| ms.clamp(1000, MAX_COOLDOWN_MS))
}

fn openai_error(status: StatusCode, code: &str, message: &str) -> Response {
    (
        status,
        Json(json!({
            "error": {
                "message": message,
                "type": "kilorouter_error",
                "code": code
            }
        })),
    )
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::extract::State as AxumState;
    use tokio::sync::Mutex;

    #[derive(Default)]
    struct MockServerState {
        groq_status: u16,
        tier2_status: u16,
        groq_calls: Vec<Value>,
        openrouter_calls: Vec<Value>,
        freellm_calls: Vec<Value>,
    }

    async fn mock_groq(
        AxumState(mock): AxumState<Arc<Mutex<MockServerState>>>,
        Json(body): Json<Value>,
    ) -> Response {
        let mut guard = mock.lock().await;
        guard.groq_calls.push(body.clone());
        let status = guard.groq_status;
        let is_stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
        drop(guard);

        if status == 400 {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"error": {"message": "invalid messages"}})),
            )
                .into_response();
        }
        if status == 429 {
            return (
                StatusCode::TOO_MANY_REQUESTS,
                [("retry-after", "5")],
                Json(json!({"error": {"message": "rate limited"}})),
            )
                .into_response();
        }
        if is_stream {
            let sse = "data: {\"id\":\"1\",\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\ndata: [DONE]\n\n";
            return (
                StatusCode::OK,
                [(header::CONTENT_TYPE, "text/event-stream")],
                sse,
            )
                .into_response();
        }
        (
            StatusCode::OK,
            Json(json!({
                "id": "chatcmpl-groq",
                "object": "chat.completion",
                "model": body["model"],
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "from groq"}}]
            })),
        )
            .into_response()
    }

    async fn mock_openrouter(
        AxumState(mock): AxumState<Arc<Mutex<MockServerState>>>,
        Json(body): Json<Value>,
    ) -> Response {
        let mut guard = mock.lock().await;
        guard.openrouter_calls.push(body.clone());
        let status = guard.tier2_status;
        drop(guard);

        if status == 429 {
            return (
                StatusCode::TOO_MANY_REQUESTS,
                [("retry-after", "5")],
                Json(json!({"error": {"message": "tier2 rate limited"}})),
            )
                .into_response();
        }

        (
            StatusCode::OK,
            Json(json!({
                "id": "chatcmpl-or",
                "object": "chat.completion",
                "model": body["model"],
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "from openrouter"}}]
            })),
        )
            .into_response()
    }

    async fn mock_freellm(
        AxumState(mock): AxumState<Arc<Mutex<MockServerState>>>,
        Json(body): Json<Value>,
    ) -> Response {
        let mut guard = mock.lock().await;
        guard.freellm_calls.push(body.clone());
        drop(guard);

        (
            StatusCode::OK,
            Json(json!({
                "id": "chatcmpl-freellm",
                "object": "chat.completion",
                "model": body["model"],
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "from freellm"}}]
            })),
        )
            .into_response()
    }

    async fn spawn_mock_upstreams(
        groq_status: u16,
        tier2_status: u16,
    ) -> (String, Arc<Mutex<MockServerState>>) {
        let mock = Arc::new(Mutex::new(MockServerState {
            groq_status,
            tier2_status,
            ..Default::default()
        }));
        let app = Router::new()
            .route("/groq/chat/completions", post(mock_groq))
            .route("/openrouter/chat/completions", post(mock_openrouter))
            .route("/freellm/chat/completions", post(mock_freellm))
            .with_state(mock.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        (format!("http://{addr}"), mock)
    }

    async fn spawn_kilorouter(base_url: &str, rps: u64, burst: u64) -> String {
        let mut cfg = Config {
            listen_addr: "127.0.0.1:0".to_string(),
            groq_base_url: format!("{base_url}/groq"),
            cloudflare_base_url: format!("{base_url}/cf"),
            electronhub_base_url: format!("{base_url}/eh"),
            openrouter_base_url: format!("{base_url}/openrouter"),
            siliconflow_base_url: format!("{base_url}/sf"),
            zhipu_base_url: format!("{base_url}/zhipu"),
            huggingface_base_url: format!("{base_url}/hf"),
            sealion_base_url: format!("{base_url}/sealion"),
            kilo_base_url: format!("{base_url}/kilo"),
            freellm_base_url: format!("{base_url}/freellm"),
            google_base_url: format!("{base_url}/google"),
            redis_url: None,
            cache_ttl_secs: 60,
            cache_max_entries: 1000,
            rate_limit_rps: rps,
            rate_limit_burst: burst,
            admin_token: None,
            data_dir: std::env::temp_dir().join("kilorouter_unused_test_data"),
            groq_keys: vec!["gsk_test_key_12345".to_string()],
            google_keys: vec![],
            cloudflare_keys: vec![],
            electronhub_keys: vec![],
            openrouter_key: Some("or_test_key_99999".to_string()),
            siliconflow_key: None,
            zhipu_key: None,
            huggingface_key: None,
            sealion_key: None,
            kilo_key: None,
            freellm_api_key: Some("freellm_test_key_67890".to_string()),
            all_secrets: vec![],
        };
        cfg.all_secrets = vec![
            "gsk_test_key_12345".to_string(),
            "or_test_key_99999".to_string(),
            "freellm_test_key_67890".to_string(),
        ];

        let client = reqwest::Client::new();
        let state = AppState::new(cfg, client).await;
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, router(state)).await.unwrap();
        });
        format!("http://{addr}")
    }

    #[tokio::test]
    async fn models_endpoint_exposes_kilo_metadata() {
        let (mock_url, _) = spawn_mock_upstreams(200, 200).await;
        let router_url = spawn_kilorouter(&mock_url, 100, 200).await;
        let resp = reqwest::get(format!("{router_url}/v1/models"))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body: Value = resp.json().await.unwrap();
        let data = body["data"].as_array().unwrap();
        assert_eq!(data.len(), 3);
        for m in data {
            assert!(m["context_length"].as_u64().unwrap() >= 131072);
            assert!(m["max_tokens"].as_u64().unwrap() >= 8192);
            assert_eq!(m["capabilities"]["tools"], true);
        }
    }

    #[tokio::test]
    async fn routes_to_groq_preserves_tools_redacts_and_caches_l1() {
        let (mock_url, mock_state) = spawn_mock_upstreams(200, 200).await;
        let router_url = spawn_kilorouter(&mock_url, 100, 200).await;

        let client = reqwest::Client::new();
        let req_body = json!({
            "model": "kilorouter-auto",
            "messages": [{"role": "user", "content": "my key is gsk_test_key_12345"}],
            "tools": [{"type": "function", "function": {"name": "read_file", "parameters": {}}}],
            "tool_choice": "auto"
        });

        let resp1 = client
            .post(format!("{router_url}/v1/chat/completions"))
            .json(&req_body)
            .send()
            .await
            .unwrap();
        assert_eq!(resp1.status(), StatusCode::OK);
        assert_eq!(resp1.headers().get("x-kilorouter-cache").unwrap(), "MISS");
        let json_resp: Value = resp1.json().await.unwrap();
        assert_eq!(json_resp["choices"][0]["message"]["content"], "from groq");

        // Second identical deterministic request hits L1 cache without calling upstream
        let resp2 = client
            .post(format!("{router_url}/v1/chat/completions"))
            .json(&req_body)
            .send()
            .await
            .unwrap();
        assert_eq!(resp2.status(), StatusCode::OK);
        assert_eq!(resp2.headers().get("x-kilorouter-cache").unwrap(), "HIT-L1");

        let guard = mock_state.lock().await;
        assert_eq!(guard.groq_calls.len(), 1);
        assert_eq!(guard.freellm_calls.len(), 0);
        let sent = &guard.groq_calls[0];
        assert_eq!(sent["messages"][0]["content"], "my key is [REDACTED]");
        assert_eq!(sent["tools"][0]["function"]["name"], "read_file");
        assert_eq!(sent["tool_choice"], "auto");
    }

    #[tokio::test]
    async fn fails_over_tier1_to_tier2_to_tier3_on_429() {
        let (mock_url, mock_state) = spawn_mock_upstreams(429, 429).await;
        let router_url = spawn_kilorouter(&mock_url, 100, 200).await;

        let client = reqwest::Client::new();
        let resp = client
            .post(format!("{router_url}/v1/chat/completions"))
            .json(&json!({
                "model": "kilorouter-fast",
                "messages": [{"role": "user", "content": "hello"}]
            }))
            .send()
            .await
            .unwrap();

        assert_eq!(resp.status(), StatusCode::OK);
        let json_resp: Value = resp.json().await.unwrap();
        assert_eq!(
            json_resp["choices"][0]["message"]["content"],
            "from freellm"
        );

        let guard = mock_state.lock().await;
        assert_eq!(guard.groq_calls.len(), 1);
        assert_eq!(guard.openrouter_calls.len(), 1);
        assert_eq!(guard.freellm_calls.len(), 1);
        assert_eq!(guard.freellm_calls[0]["model"], "auto:fast");
    }

    #[tokio::test]
    async fn fails_over_tier1_to_tier2_when_tier2_healthy() {
        let (mock_url, mock_state) = spawn_mock_upstreams(429, 200).await;
        let router_url = spawn_kilorouter(&mock_url, 100, 200).await;

        let client = reqwest::Client::new();
        let resp = client
            .post(format!("{router_url}/v1/chat/completions"))
            .json(&json!({
                "model": "kilorouter-auto",
                "messages": [{"role": "user", "content": "hello tier2"}]
            }))
            .send()
            .await
            .unwrap();

        assert_eq!(resp.status(), StatusCode::OK);
        let json_resp: Value = resp.json().await.unwrap();
        assert_eq!(
            json_resp["choices"][0]["message"]["content"],
            "from openrouter"
        );

        let guard = mock_state.lock().await;
        assert_eq!(guard.groq_calls.len(), 1);
        assert_eq!(guard.openrouter_calls.len(), 1);
        assert_eq!(guard.freellm_calls.len(), 0);
    }

    #[tokio::test]
    async fn streams_sse_passthrough() {
        let (mock_url, _) = spawn_mock_upstreams(200, 200).await;
        let router_url = spawn_kilorouter(&mock_url, 100, 200).await;

        let client = reqwest::Client::new();
        let resp = client
            .post(format!("{router_url}/v1/chat/completions"))
            .json(&json!({
                "model": "kilorouter-auto",
                "stream": true,
                "messages": [{"role": "user", "content": "ping"}]
            }))
            .send()
            .await
            .unwrap();

        assert_eq!(resp.status(), StatusCode::OK);
        let ct = resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .unwrap()
            .to_str()
            .unwrap();
        assert!(ct.starts_with("text/event-stream"));
        let text = resp.text().await.unwrap();
        assert!(text.contains("data: [DONE]"));
    }

    #[tokio::test]
    async fn bad_request_from_groq_returns_400_without_fallback() {
        let (mock_url, mock_state) = spawn_mock_upstreams(400, 200).await;
        let router_url = spawn_kilorouter(&mock_url, 100, 200).await;

        let client = reqwest::Client::new();
        let resp = client
            .post(format!("{router_url}/v1/chat/completions"))
            .json(&json!({
                "model": "kilorouter-fast",
                "messages": []
            }))
            .send()
            .await
            .unwrap();

        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let guard = mock_state.lock().await;
        assert_eq!(guard.groq_calls.len(), 1);
        assert_eq!(guard.openrouter_calls.len(), 0);
        assert_eq!(guard.freellm_calls.len(), 0);
    }

    #[tokio::test]
    async fn token_bucket_returns_429_when_exhausted() {
        let (mock_url, _) = spawn_mock_upstreams(200, 200).await;
        let router_url = spawn_kilorouter(&mock_url, 1, 2).await;

        let client = reqwest::Client::new();
        let r1 = client.get(format!("{router_url}/v1/models")).send().await.unwrap();
        let r2 = client.get(format!("{router_url}/v1/models")).send().await.unwrap();
        let r3 = client.get(format!("{router_url}/v1/models")).send().await.unwrap();

        assert_eq!(r1.status(), StatusCode::OK);
        assert_eq!(r2.status(), StatusCode::OK);
        assert_eq!(r3.status(), StatusCode::TOO_MANY_REQUESTS);
        assert!(r3.headers().contains_key(reqwest::header::RETRY_AFTER));
    }

    #[derive(Default)]
    struct MockDagServerState {
        planner_calls: usize,
        critic_calls: usize,
        worker_calls: Vec<Value>,
        planner_fail: bool,
        critic_reject_first: bool,
    }

    async fn mock_google_interactions(
        AxumState(mock): AxumState<Arc<Mutex<MockDagServerState>>>,
        headers: HeaderMap,
        Json(body): Json<Value>,
    ) -> Response {
        assert_eq!(
            headers.get("Api-Revision").and_then(|v| v.to_str().ok()),
            Some("2026-05-20")
        );
        let model = body.get("model").and_then(Value::as_str).unwrap_or("");
        let mut guard = mock.lock().await;

        if model == "gemini-3.5-flash-lite" {
            guard.planner_calls += 1;
            if guard.planner_fail {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({"error": "planner down"})),
                )
                    .into_response();
            }
            let dag_json = json!({
                "tasks": [
                    {
                        "id": "t1",
                        "target_files": ["src/a.rs"],
                        "interface_signature": "pub fn a() -> i32",
                        "depends_on": [],
                        "prompt": "Write src/a.rs"
                    },
                    {
                        "id": "t2",
                        "target_files": ["src/b.rs"],
                        "interface_signature": "pub fn b() -> i32",
                        "depends_on": ["t1"],
                        "prompt": "Update src/b.rs"
                    }
                ]
            })
            .to_string();
            return (
                StatusCode::OK,
                Json(json!({
                    "id": "int_plan_1",
                    "status": "completed",
                    "output_text": dag_json
                })),
            )
                .into_response();
        }

        // Critic (gemini-3.8-flash)
        guard.critic_calls += 1;
        let call_num = guard.critic_calls;
        let reject = guard.critic_reject_first && call_num == 1;
        drop(guard);

        let verdict = if reject {
            json!({
                "approved": false,
                "feedback": "Ensure a() returns 42",
                "failed_task_ids": ["t1"]
            })
        } else {
            json!({
                "approved": true,
                "feedback": "Looks good",
                "failed_task_ids": []
            })
        };

        (
            StatusCode::OK,
            Json(json!({
                "id": format!("int_critic_{call_num}"),
                "status": "completed",
                "outputs": [{"type": "text", "text": verdict.to_string()}]
            })),
        )
            .into_response()
    }

    async fn mock_dag_groq(
        AxumState(mock): AxumState<Arc<Mutex<MockDagServerState>>>,
        Json(body): Json<Value>,
    ) -> Response {
        let mut guard = mock.lock().await;
        guard.worker_calls.push(body.clone());
        drop(guard);

        let last_msg = body["messages"]
            .as_array()
            .and_then(|a| a.iter().rev().find(|m| m["content"].as_str().unwrap_or("").contains("Assigned Subtask")))
            .and_then(|m| m["content"].as_str())
            .unwrap_or("");

        if last_msg.contains("Assigned Subtask `t1`") {
            return (
                StatusCode::OK,
                Json(json!({
                    "id": "w1",
                    "object": "chat.completion",
                    "choices": [{
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "tool_calls": [{
                                "id": "call_t1",
                                "type": "function",
                                "function": {
                                    "name": "write_to_file",
                                    "arguments": r#"{"path":"src/a.rs","content":"pub fn a() -> i32 { 42 }"}"#
                                }
                            }]
                        }
                    }],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30}
                })),
            )
                .into_response();
        }

        if last_msg.contains("Assigned Subtask `t2`") {
            return (
                StatusCode::OK,
                Json(json!({
                    "id": "w2",
                    "object": "chat.completion",
                    "choices": [{
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "tool_calls": [{
                                "id": "call_t2",
                                "type": "function",
                                "function": {
                                    "name": "apply_diff",
                                    "arguments": r#"{"path":"src/b.rs","diff":"<<<<<<< SEARCH\n0\n=======\ncrate::a::a()\n>>>>>>> REPLACE"}"#
                                }
                            }]
                        }
                    }],
                    "usage": {"prompt_tokens": 25, "completion_tokens": 15, "total_tokens": 40}
                })),
            )
                .into_response();
        }

        (
            StatusCode::OK,
            Json(json!({
                "id": "w_fallback",
                "object": "chat.completion",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "fallback ok"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
            })),
        )
            .into_response()
    }

    async fn spawn_dag_kilorouter(
        planner_fail: bool,
        critic_reject_first: bool,
    ) -> (String, Arc<Mutex<MockDagServerState>>) {
        let mock = Arc::new(Mutex::new(MockDagServerState {
            planner_fail,
            critic_reject_first,
            ..Default::default()
        }));
        let upstream_app = Router::new()
            .route("/google/interactions", post(mock_google_interactions))
            .route("/groq/chat/completions", post(mock_dag_groq))
            .with_state(mock.clone());
        let u_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let u_addr = u_listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(u_listener, upstream_app).await.unwrap();
        });
        let base_url = format!("http://{u_addr}");

        let cfg = Config {
            listen_addr: "127.0.0.1:0".to_string(),
            groq_base_url: format!("{base_url}/groq"),
            cloudflare_base_url: format!("{base_url}/cf"),
            electronhub_base_url: format!("{base_url}/eh"),
            openrouter_base_url: format!("{base_url}/or"),
            siliconflow_base_url: format!("{base_url}/sf"),
            zhipu_base_url: format!("{base_url}/zhipu"),
            huggingface_base_url: format!("{base_url}/hf"),
            sealion_base_url: format!("{base_url}/sealion"),
            kilo_base_url: format!("{base_url}/kilo"),
            freellm_base_url: format!("{base_url}/freellm"),
            google_base_url: format!("{base_url}/google"),
            redis_url: None,
            cache_ttl_secs: 60,
            cache_max_entries: 1000,
            rate_limit_rps: 100,
            rate_limit_burst: 200,
            admin_token: None,
            data_dir: std::env::temp_dir().join("kilorouter_unused_dag_data"),
            groq_keys: vec!["gsk_dag_test".to_string()],
            google_keys: vec!["goog_dag_test".to_string()],
            cloudflare_keys: vec![],
            electronhub_keys: vec![],
            openrouter_key: None,
            siliconflow_key: None,
            zhipu_key: None,
            huggingface_key: None,
            sealion_key: None,
            kilo_key: None,
            freellm_api_key: None,
            all_secrets: vec!["gsk_dag_test".to_string(), "goog_dag_test".to_string()],
        };
        let state = AppState::new(cfg, reqwest::Client::new()).await;
        let k_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let k_addr = k_listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(k_listener, router(state)).await.unwrap();
        });
        (format!("http://{k_addr}"), mock)
    }

    #[tokio::test]
    async fn dag_pipeline_executes_waves_retries_on_critic_and_streams_tool_calls() {
        let (router_url, mock) = spawn_dag_kilorouter(false, true).await;
        let client = reqwest::Client::new();

        let resp = client
            .post(format!("{router_url}/v1/chat/completions"))
            .json(&json!({
                "model": "kilorouter-pro",
                "stream": true,
                "tools": [
                    {"type": "function", "function": {"name": "write_to_file", "parameters": {}}},
                    {"type": "function", "function": {"name": "apply_diff", "parameters": {}}}
                ],
                "messages": [{
                    "role": "user",
                    "content": "Create src/a.rs and update src/b.rs to call it."
                }]
            }))
            .send()
            .await
            .unwrap();

        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(resp.headers().get("x-kilorouter-mode").unwrap(), "dag-pipeline");
        let sse_body = resp.text().await.unwrap();
        assert!(sse_body.contains(r#""name":"write_to_file""#));
        assert!(sse_body.contains(r#""name":"apply_diff""#));
        assert!(sse_body.contains(r#""finish_reason":"tool_calls""#));
        assert!(sse_body.contains("data: [DONE]"));

        let guard = mock.lock().await;
        assert_eq!(guard.planner_calls, 1);
        // Critic rejected once, then approved on retry -> 2 critic calls
        assert_eq!(guard.critic_calls, 2);
        // t1 + t2 + retried t1 = 3 worker calls
        assert_eq!(guard.worker_calls.len(), 3);
    }

    #[tokio::test]
    async fn dag_pipeline_falls_back_to_stage3_when_planner_fails() {
        let (router_url, mock) = spawn_dag_kilorouter(true, false).await;
        let client = reqwest::Client::new();

        let resp = client
            .post(format!("{router_url}/v1/chat/completions"))
            .json(&json!({
                "model": "kilorouter-pro",
                "stream": false,
                "messages": [{
                    "role": "user",
                    "content": "Update src/a.rs and src/b.rs."
                }]
            }))
            .send()
            .await
            .unwrap();

        assert_eq!(resp.status(), StatusCode::OK);
        let body: Value = resp.json().await.unwrap();
        assert_eq!(body["choices"][0]["message"]["content"], "fallback ok");

        let guard = mock.lock().await;
        assert_eq!(guard.planner_calls, 1);
        assert_eq!(guard.critic_calls, 0);
        assert_eq!(guard.worker_calls.len(), 1);
    }

    #[tokio::test]
    async fn non_streaming_request_strips_stream_options_and_empty_tools() {
        let (mock_url, mock_state) = spawn_mock_upstreams(200, 200).await;
        let router_url = spawn_kilorouter(&mock_url, 100, 200).await;
        let client = reqwest::Client::new();

        // Case 1: explicit stream: false with stream_options + empty tools
        let resp1 = client
            .post(format!("{router_url}/v1/chat/completions"))
            .json(&json!({
                "model": "kilorouter-fast",
                "stream": false,
                "stream_options": {"include_usage": true},
                "tools": [],
                "tool_choice": "auto",
                "parallel_tool_calls": true,
                "messages": [{"role": "user", "content": "hi one"}]
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp1.status(), StatusCode::OK);

        // Case 2: stream omitted with stream_options
        let resp2 = client
            .post(format!("{router_url}/v1/chat/completions"))
            .json(&json!({
                "model": "kilorouter-fast",
                "stream_options": {"include_usage": true},
                "messages": [{"role": "user", "content": "hi two"}]
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp2.status(), StatusCode::OK);

        // Case 3: stream: true preserves stream_options on direct passthrough
        let resp3 = client
            .post(format!("{router_url}/v1/chat/completions"))
            .json(&json!({
                "model": "kilorouter-fast",
                "stream": true,
                "stream_options": {"include_usage": true},
                "messages": [{"role": "user", "content": "hi three"}]
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp3.status(), StatusCode::OK);
        let _ = resp3.text().await.unwrap();

        // Case 4: stream: true with null stream_options, and non-empty tools with null tool_choice/parallel_tool_calls
        let resp4 = client
            .post(format!("{router_url}/v1/chat/completions"))
            .json(&json!({
                "model": "kilorouter-fast",
                "stream": true,
                "stream_options": null,
                "tools": [{"type": "function", "function": {"name": "read_file", "parameters": {}}}],
                "tool_choice": null,
                "parallel_tool_calls": null,
                "messages": [{"role": "user", "content": "hi four"}]
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp4.status(), StatusCode::OK);
        let _ = resp4.text().await.unwrap();

        let guard = mock_state.lock().await;
        assert_eq!(guard.groq_calls.len(), 4);
        assert!(guard.groq_calls[0].get("stream_options").is_none());
        assert!(guard.groq_calls[0].get("tools").is_none());
        assert!(guard.groq_calls[0].get("tool_choice").is_none());
        assert!(guard.groq_calls[0].get("parallel_tool_calls").is_none());
        assert!(guard.groq_calls[1].get("stream_options").is_none());
        assert_eq!(
            guard.groq_calls[2].get("stream_options"),
            Some(&json!({"include_usage": true}))
        );
        assert!(guard.groq_calls[3].get("stream_options").is_none());
        assert!(guard.groq_calls[3].get("tools").is_some());
        assert!(guard.groq_calls[3].get("tool_choice").is_none());
        assert!(guard.groq_calls[3].get("parallel_tool_calls").is_none());
    }

    #[tokio::test]
    async fn downgraded_streaming_dag_requests_strip_stream_options_upstream() {
        // Test both DAG worker subtasks and planner-failure fallback to execute_stage3_json
        let (router_url_dag, mock_dag) = spawn_dag_kilorouter(false, false).await;
        let client = reqwest::Client::new();

        let resp_dag = client
            .post(format!("{router_url_dag}/v1/chat/completions"))
            .json(&json!({
                "model": "kilorouter-pro",
                "stream": true,
                "stream_options": {"include_usage": true},
                "tools": [
                    {"type": "function", "function": {"name": "write_to_file", "parameters": {}}},
                    {"type": "function", "function": {"name": "apply_diff", "parameters": {}}}
                ],
                "messages": [{
                    "role": "user",
                    "content": "Create src/a.rs and update src/b.rs."
                }]
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp_dag.status(), StatusCode::OK);
        let _ = resp_dag.text().await.unwrap();

        {
            let guard = mock_dag.lock().await;
            assert!(!guard.worker_calls.is_empty());
            for call in &guard.worker_calls {
                assert_eq!(call.get("stream"), Some(&Value::Bool(false)));
                assert!(call.get("stream_options").is_none());
            }
        }

        let (router_url_fb, mock_fb) = spawn_dag_kilorouter(true, false).await;
        let resp_fb = client
            .post(format!("{router_url_fb}/v1/chat/completions"))
            .json(&json!({
                "model": "kilorouter-pro",
                "stream": true,
                "stream_options": {"include_usage": true},
                "messages": [{
                    "role": "user",
                    "content": "Update src/a.rs and src/b.rs."
                }]
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp_fb.status(), StatusCode::OK);
        let _ = resp_fb.text().await.unwrap();

        let guard_fb = mock_fb.lock().await;
        assert_eq!(guard_fb.worker_calls.len(), 1);
        assert_eq!(guard_fb.worker_calls[0].get("stream"), Some(&Value::Bool(false)));
        assert!(guard_fb.worker_calls[0].get("stream_options").is_none());
    }

    #[tokio::test]
    async fn strips_reasoning_and_non_standard_fields_from_messages_upstream() {
        let (mock_url, mock_state) = spawn_mock_upstreams(200, 200).await;
        let router_url = spawn_kilorouter(&mock_url, 100, 200).await;
        let client = reqwest::Client::new();

        let tool_calls = json!([{
            "id": "call_123",
            "type": "function",
            "function": {
                "name": "read_file",
                "arguments": "{\"path\":\"src/main.rs\"}"
            }
        }]);

        let resp = client
            .post(format!("{router_url}/v1/chat/completions"))
            .json(&json!({
                "model": "kilorouter-fast",
                "stream": false,
                "messages": [
                    {
                        "role": "system",
                        "content": "You are a coding assistant.",
                        "provider": "kilo"
                    },
                    {
                        "role": "user",
                        "name": "alice",
                        "content": "Inspect src/main.rs",
                        "usage": {"prompt_tokens": 10}
                    },
                    {
                        "role": "assistant",
                        "content": null,
                        "reasoning_content": "I should read src/main.rs first.",
                        "reasoning": "step-by-step reasoning",
                        "reasoning_details": [{"type": "reasoning.text", "text": "hidden"}],
                        "provider": "groq",
                        "usage": {"completion_tokens": 20},
                        "tool_calls": tool_calls
                    },
                    {
                        "role": "tool",
                        "tool_call_id": "call_123",
                        "name": "read_file",
                        "content": "fn main() {}",
                        "reasoning_content": "should also be stripped"
                    }
                ]
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let guard = mock_state.lock().await;
        assert_eq!(guard.groq_calls.len(), 1);
        let msgs = guard.groq_calls[0]
            .get("messages")
            .and_then(Value::as_array)
            .expect("messages array forwarded");
        assert_eq!(msgs.len(), 4);

        // System message: provider stripped, role + content preserved
        assert_eq!(msgs[0].get("role"), Some(&json!("system")));
        assert_eq!(msgs[0].get("content"), Some(&json!("You are a coding assistant.")));
        assert!(msgs[0].get("provider").is_none());

        // User message: usage stripped, role + name + content preserved
        assert_eq!(msgs[1].get("role"), Some(&json!("user")));
        assert_eq!(msgs[1].get("name"), Some(&json!("alice")));
        assert_eq!(msgs[1].get("content"), Some(&json!("Inspect src/main.rs")));
        assert!(msgs[1].get("usage").is_none());

        // Assistant message: reasoning_content, reasoning, reasoning_details, provider, usage stripped; tool_calls + role + content intact
        assert_eq!(msgs[2].get("role"), Some(&json!("assistant")));
        assert_eq!(msgs[2].get("content"), Some(&Value::Null));
        assert_eq!(msgs[2].get("tool_calls"), Some(&tool_calls));
        assert!(msgs[2].get("reasoning_content").is_none());
        assert!(msgs[2].get("reasoning").is_none());
        assert!(msgs[2].get("reasoning_details").is_none());
        assert!(msgs[2].get("provider").is_none());
        assert!(msgs[2].get("usage").is_none());

        // Tool message: reasoning_content stripped, tool_call_id + name + content + role preserved
        assert_eq!(msgs[3].get("role"), Some(&json!("tool")));
        assert_eq!(msgs[3].get("tool_call_id"), Some(&json!("call_123")));
        assert_eq!(msgs[3].get("name"), Some(&json!("read_file")));
        assert_eq!(msgs[3].get("content"), Some(&json!("fn main() {}")));
        assert!(msgs[3].get("reasoning_content").is_none());
    }

    #[tokio::test]
    async fn strips_reasoning_effort_and_non_standard_top_level_params() {
        let (mock_url, mock_state) = spawn_mock_upstreams(200, 200).await;
        let router_url = spawn_kilorouter(&mock_url, 100, 200).await;
        let client = reqwest::Client::new();

        let resp = client
            .post(format!("{router_url}/v1/chat/completions"))
            .json(&json!({
                "model": "kilorouter-fast",
                "messages": [{"role": "user", "content": "create a Next.js project"}],
                "temperature": 0.2,
                "top_p": 0.9,
                "max_tokens": 1024,
                "stream": false,
                "stop": ["DONE"],
                "seed": 42,
                "presence_penalty": 0.1,
                "frequency_penalty": 0.1,
                "n": 1,
                "reasoning_effort": "high",
                "reasoning": {"effort": "high"},
                "include_reasoning": true,
                "verbosity": "high",
                "transforms": ["middle-out"],
                "provider": {"order": ["Groq"]},
                "metadata": {"session": "abc"},
                "store": false,
                "top_k": 40,
                "min_p": 0.05,
                "repetition_penalty": 1.1
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let guard = mock_state.lock().await;
        assert_eq!(guard.groq_calls.len(), 1);
        let sent = &guard.groq_calls[0];

        // Non-standard / unsupported top-level keys must be stripped
        for banned in [
            "reasoning_effort",
            "reasoning",
            "include_reasoning",
            "verbosity",
            "transforms",
            "provider",
            "metadata",
            "store",
            "top_k",
            "min_p",
            "repetition_penalty",
        ] {
            assert!(
                sent.get(banned).is_none(),
                "expected top-level '{banned}' to be stripped, got: {sent}"
            );
        }

        // Standard OpenAI keys must be preserved
        assert_eq!(sent.get("temperature"), Some(&json!(0.2)));
        assert_eq!(sent.get("top_p"), Some(&json!(0.9)));
        assert_eq!(sent.get("max_tokens"), Some(&json!(1024)));
        assert_eq!(sent.get("stop"), Some(&json!(["DONE"])));
        assert_eq!(sent.get("seed"), Some(&json!(42)));
        assert_eq!(sent.get("n"), Some(&json!(1)));
    }

    #[tokio::test]
    async fn bad_request_with_non_empty_messages_fails_over_with_minimal_payload() {
        let (mock_url, mock_state) = spawn_mock_upstreams(400, 200).await;
        let router_url = spawn_kilorouter(&mock_url, 100, 200).await;
        let client = reqwest::Client::new();

        let resp = client
            .post(format!("{router_url}/v1/chat/completions"))
            .json(&json!({
                "model": "kilorouter-fast",
                "messages": [{"role": "user", "content": "hello"}],
                "temperature": 0.5,
                "seed": 123,
                "tools": [{"type": "function", "function": {"name": "read_file", "parameters": {}}}],
                "tool_choice": "auto"
            }))
            .send()
            .await
            .unwrap();

        assert_eq!(resp.status(), StatusCode::OK);
        let body: Value = resp.json().await.unwrap();
        assert_eq!(body["choices"][0]["message"]["content"], "from openrouter");

        let guard = mock_state.lock().await;
        assert_eq!(guard.groq_calls.len(), 1);
        assert_eq!(guard.openrouter_calls.len(), 1);
        let fallback_sent = &guard.openrouter_calls[0];
        assert!(fallback_sent.get("model").is_some());
        assert!(fallback_sent.get("messages").is_some());
        assert!(fallback_sent.get("tools").is_some());
        assert!(fallback_sent.get("tool_choice").is_some());
        // Non-core optional params stripped on minimal retry payload
        assert!(fallback_sent.get("temperature").is_none());
        assert!(fallback_sent.get("seed").is_none());
    }

    #[tokio::test]
    async fn dag_pipeline_skips_ai_critic_for_simple_kilorouter_auto_dag() {
        let (router_url, mock) = spawn_dag_kilorouter(false, true).await;
        let client = reqwest::Client::new();

        let resp = client
            .post(format!("{router_url}/v1/chat/completions"))
            .json(&json!({
                "model": "kilorouter-auto",
                "stream": false,
                "tools": [
                    {"type": "function", "function": {"name": "write_to_file", "parameters": {}}},
                    {"type": "function", "function": {"name": "apply_diff", "parameters": {}}}
                ],
                "messages": [{
                    "role": "user",
                    "content": "Create src/a.rs and update src/b.rs to call it."
                }]
            }))
            .send()
            .await
            .unwrap();

        assert_eq!(resp.status(), StatusCode::OK);
        let guard = mock.lock().await;
        assert_eq!(guard.planner_calls, 1);
        // Deterministic pre-check passed on <= 2 subtasks for kilorouter-auto -> AI Critic skipped
        assert_eq!(guard.critic_calls, 0);
        assert_eq!(guard.worker_calls.len(), 2);
    }

    #[tokio::test]
    async fn fails_over_on_413_401_502_statuses() {
        // Custom upstream returning 413 on groq and 401 on openrouter -> fails over to freellm
        let app = Router::new()
            .route(
                "/groq/chat/completions",
                post(|| async { (StatusCode::PAYLOAD_TOO_LARGE, "too large") }),
            )
            .route(
                "/openrouter/chat/completions",
                post(|| async { (StatusCode::UNAUTHORIZED, "bad key") }),
            )
            .route(
                "/freellm/chat/completions",
                post(|| async {
                    (
                        StatusCode::OK,
                        Json(json!({
                            "id": "chatcmpl-fl",
                            "object": "chat.completion",
                            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok from freellm"}}]
                        })),
                    )
                }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let router_url = spawn_kilorouter(&format!("http://{addr}"), 100, 200).await;
        let resp = reqwest::Client::new()
            .post(format!("{router_url}/v1/chat/completions"))
            .json(&json!({
                "model": "kilorouter-fast",
                "messages": [{"role": "user", "content": "hello"}]
            }))
            .send()
            .await
            .unwrap();

        assert_eq!(resp.status(), StatusCode::OK);
        let body: Value = resp.json().await.unwrap();
        assert_eq!(body["choices"][0]["message"]["content"], "ok from freellm");

        // Also verify 502 Bad Gateway on groq fails over to openrouter
        let app_502 = Router::new()
            .route(
                "/groq/chat/completions",
                post(|| async { (StatusCode::BAD_GATEWAY, "bad gateway") }),
            )
            .route(
                "/openrouter/chat/completions",
                post(|| async {
                    (
                        StatusCode::OK,
                        Json(json!({
                            "id": "chatcmpl-or-502",
                            "object": "chat.completion",
                            "choices": [{"index": 0, "message": {"role": "assistant", "content": "recovered after 502"}}]
                        })),
                    )
                }),
            );
        let listener_502 = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr_502 = listener_502.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener_502, app_502).await.unwrap();
        });

        let router_url_502 = spawn_kilorouter(&format!("http://{addr_502}"), 100, 200).await;
        let resp_502 = reqwest::Client::new()
            .post(format!("{router_url_502}/v1/chat/completions"))
            .json(&json!({
                "model": "kilorouter-fast",
                "messages": [{"role": "user", "content": "hello"}]
            }))
            .send()
            .await
            .unwrap();

        assert_eq!(resp_502.status(), StatusCode::OK);
        let body_502: Value = resp_502.json().await.unwrap();
        assert_eq!(
            body_502["choices"][0]["message"]["content"],
            "recovered after 502"
        );
    }

    #[tokio::test]
    async fn fast_path_injects_only_selected_skills_and_routes_model_tiers() {
        let (mock_url, mock_state) = spawn_mock_upstreams(200, 200).await;
        let router_url = spawn_kilorouter(&mock_url, 100, 200).await;
        let client = reqwest::Client::new();

        // 1. Frontend prompt -> injects modern-web-guidance + impeccable only
        let resp = client
            .post(format!("{router_url}/v1/chat/completions"))
            .json(&json!({
                "model": "kilorouter-auto",
                "messages": [{
                    "role": "user",
                    "content": "Polish the modal dialog layout and contrast in src/Modal.tsx"
                }]
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        // 2. Trivial CLI prompt -> injects zero skills
        let resp2 = client
            .post(format!("{router_url}/v1/chat/completions"))
            .json(&json!({
                "model": "kilorouter-auto",
                "messages": [{
                    "role": "user",
                    "content": "run cargo test"
                }]
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp2.status(), StatusCode::OK);

        let guard = mock_state.lock().await;
        assert_eq!(guard.groq_calls.len(), 2);

        let sys_frontend = guard.groq_calls[0]["messages"][0]["content"]
            .as_str()
            .unwrap();
        assert!(sys_frontend.contains("[Skill: modern-web-guidance]"));
        assert!(sys_frontend.contains("[Skill: impeccable]"));
        assert!(!sys_frontend.contains("[Skill: superpower]"));
        assert!(!sys_frontend.contains("[Skill: gstack]"));

        // Trivial CLI has only the user message (no injected system skill card)
        assert_eq!(guard.groq_calls[1]["messages"].as_array().unwrap().len(), 1);

        // Verify small/medium/heavy tier model mapping
        assert_eq!(
            crate::providers::pool::ProviderKind::Groq.map_model(
                effective_task_model("kilorouter-auto", planner::gemini::ModelTier::Small)
            ),
            "llama-3.1-8b-instant"
        );
        assert_eq!(
            crate::providers::pool::ProviderKind::Groq.map_model(
                effective_task_model("kilorouter-auto", planner::gemini::ModelTier::Medium)
            ),
            "openai/gpt-oss-20b"
        );
        assert_eq!(
            crate::providers::pool::ProviderKind::Groq.map_model(
                effective_task_model("kilorouter-auto", planner::gemini::ModelTier::Heavy)
            ),
            "openai/gpt-oss-120b"
        );
        assert_eq!(
            crate::providers::pool::ProviderKind::Cloudflare.map_model(
                effective_task_model("kilorouter-auto", planner::gemini::ModelTier::Small)
            ),
            "@cf/meta/llama-3.1-8b-instruct"
        );
        assert_eq!(
            crate::providers::pool::ProviderKind::FreeLlmApi.map_model(
                effective_task_model("kilorouter-auto", planner::gemini::ModelTier::Small)
            ),
            "auto:fast"
        );
        assert_eq!(
            crate::providers::pool::ProviderKind::FreeLlmApi.map_model(
                effective_task_model("kilorouter-auto", planner::gemini::ModelTier::Medium)
            ),
            "auto:coding"
        );
    }

    #[tokio::test]
    async fn dashboard_serves_html_on_root_and_dashboard_route() {
        let (_mock_url, _) = spawn_mock_upstreams(200, 200).await;
        let k_url = spawn_kilorouter(&_mock_url, 100, 200).await;
        let client = reqwest::Client::new();

        for path in ["/", "/dashboard"] {
            let resp = client.get(format!("{k_url}{path}")).send().await.unwrap();
            assert_eq!(resp.status(), reqwest::StatusCode::OK);
            let ct = resp
                .headers()
                .get(reqwest::header::CONTENT_TYPE)
                .unwrap()
                .to_str()
                .unwrap();
            assert!(ct.contains("text/html"));
            let html = resp.text().await.unwrap();
            assert!(html.contains("KiloRouter Control Plane"));
            assert!(html.contains("<dialog id=\"add-key-dialog\""));
        }
    }

    #[tokio::test]
    async fn admin_auth_enforces_token_when_configured() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let data_dir = std::env::temp_dir().join(format!("kilorouter_auth_test_{nanos}"));

        let cfg = Config {
            listen_addr: "127.0.0.1:0".to_string(),
            groq_base_url: "http://127.0.0.1:9/groq".to_string(),
            cloudflare_base_url: "http://127.0.0.1:9/cf".to_string(),
            electronhub_base_url: "http://127.0.0.1:9/eh".to_string(),
            openrouter_base_url: "http://127.0.0.1:9/or".to_string(),
            siliconflow_base_url: "http://127.0.0.1:9/sf".to_string(),
            zhipu_base_url: "http://127.0.0.1:9/zhipu".to_string(),
            huggingface_base_url: "http://127.0.0.1:9/hf".to_string(),
            sealion_base_url: "http://127.0.0.1:9/sealion".to_string(),
            kilo_base_url: "http://127.0.0.1:9/kilo".to_string(),
            freellm_base_url: "http://127.0.0.1:9/freellm".to_string(),
            google_base_url: "http://127.0.0.1:9/google".to_string(),
            redis_url: None,
            cache_ttl_secs: 60,
            cache_max_entries: 100,
            rate_limit_rps: 100,
            rate_limit_burst: 200,
            admin_token: Some("super-secret-admin-token".to_string()),
            data_dir: data_dir.clone(),
            groq_keys: vec!["gsk_env_key_12345".to_string()],
            google_keys: vec![],
            cloudflare_keys: vec![],
            electronhub_keys: vec![],
            openrouter_key: None,
            siliconflow_key: None,
            zhipu_key: None,
            huggingface_key: None,
            sealion_key: None,
            kilo_key: None,
            freellm_api_key: None,
            all_secrets: vec![],
        };

        let state = AppState::new(cfg, reqwest::Client::new()).await;
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, router(state)).await;
        });

        let client = reqwest::Client::new();
        let base = format!("http://{addr}");

        // auth-status is readable without token and reports auth_required=true, authenticated=false
        let st = client
            .get(format!("{base}/api/admin/auth-status"))
            .send()
            .await
            .unwrap()
            .json::<Value>()
            .await
            .unwrap();
        assert_eq!(st["auth_required"], true);
        assert_eq!(st["authenticated"], false);

        // Protected endpoints reject missing/wrong token
        let unauth = client
            .get(format!("{base}/api/admin/overview"))
            .send()
            .await
            .unwrap();
        assert_eq!(unauth.status(), reqwest::StatusCode::UNAUTHORIZED);

        // Bearer token succeeds
        let ok_bearer = client
            .get(format!("{base}/api/admin/overview"))
            .bearer_auth("super-secret-admin-token")
            .send()
            .await
            .unwrap();
        assert_eq!(ok_bearer.status(), reqwest::StatusCode::OK);
        let ov = ok_bearer.json::<Value>().await.unwrap();
        assert_eq!(ov["auth_mode"], "protected");

        // x-admin-token header succeeds
        let ok_hdr = client
            .get(format!("{base}/api/admin/keys"))
            .header("x-admin-token", "super-secret-admin-token")
            .send()
            .await
            .unwrap();
        assert_eq!(ok_hdr.status(), reqwest::StatusCode::OK);

        let _ = std::fs::remove_dir_all(&data_dir);
    }

    #[tokio::test]
    async fn admin_keys_add_persist_reload_mask_and_preserve_env_keys() {
        let (mock_url, _) = spawn_mock_upstreams(200, 200).await;
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let data_dir = std::env::temp_dir().join(format!("kilorouter_admin_keys_{nanos}"));

        let make_cfg = || Config {
            listen_addr: "127.0.0.1:0".to_string(),
            groq_base_url: format!("{mock_url}/groq"),
            cloudflare_base_url: format!("{mock_url}/cf"),
            electronhub_base_url: format!("{mock_url}/eh"),
            openrouter_base_url: format!("{mock_url}/openrouter"),
            siliconflow_base_url: format!("{mock_url}/sf"),
            zhipu_base_url: format!("{mock_url}/zhipu"),
            huggingface_base_url: format!("{mock_url}/hf"),
            sealion_base_url: format!("{mock_url}/sealion"),
            kilo_base_url: format!("{mock_url}/kilo"),
            freellm_base_url: format!("{mock_url}/freellm"),
            google_base_url: format!("{mock_url}/google"),
            redis_url: None,
            cache_ttl_secs: 60,
            cache_max_entries: 100,
            rate_limit_rps: 100,
            rate_limit_burst: 200,
            admin_token: None,
            data_dir: data_dir.clone(),
            groq_keys: vec!["gsk_env_preserve_secret_9876".to_string()],
            google_keys: vec!["AIzaEnvPlannerKey123456".to_string()],
            cloudflare_keys: vec![],
            electronhub_keys: vec![],
            openrouter_key: None,
            siliconflow_key: None,
            zhipu_key: None,
            huggingface_key: None,
            sealion_key: None,
            kilo_key: None,
            freellm_api_key: None,
            all_secrets: vec!["gsk_env_preserve_secret_9876".to_string()],
        };

        let state = AppState::new(make_cfg(), reqwest::Client::new()).await;
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, router(state)).await;
        });

        let client = reqwest::Client::new();
        let base = format!("http://{addr}");

        // 1. Add custom OpenAI-compatible provider pointing to mock_groq
        let add_resp = client
            .post(format!("{base}/api/admin/keys"))
            .json(&json!({
                "provider": "custom",
                "api_key": "sk-custom-hotload-secret-4321",
                "tier": "tier1",
                "base_url": format!("{mock_url}/groq"),
                "model": "llama-custom-8b",
                "label": "Mock Custom Provider"
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(add_resp.status(), reqwest::StatusCode::CREATED);
        let created = add_resp.json::<Value>().await.unwrap();
        let custom_id = created["id"].as_str().unwrap().to_string();
        assert_eq!(created["source"], "custom");
        assert_eq!(created["masked_key"], "sk-c...4321");

        // 2. Verify raw secrets are NEVER exposed in GET /api/admin/keys
        let list_text = client
            .get(format!("{base}/api/admin/keys"))
            .send()
            .await
            .unwrap()
            .text()
            .await
            .unwrap();
        assert!(!list_text.contains("gsk_env_preserve_secret_9876"));
        assert!(!list_text.contains("AIzaEnvPlannerKey123456"));
        assert!(!list_text.contains("sk-custom-hotload-secret-4321"));
        assert!(list_text.contains("groq#1"));
        assert!(list_text.contains("google#1"));
        assert!(list_text.contains(&custom_id));

        // 3. Live-test the custom key against mock_groq
        let test_resp = client
            .post(format!("{base}/api/admin/keys/{custom_id}/test"))
            .send()
            .await
            .unwrap();
        assert_eq!(test_resp.status(), reqwest::StatusCode::OK);
        let probe = test_resp.json::<Value>().await.unwrap();
        assert_eq!(probe["ok"], true);
        assert_eq!(probe["status"], 200);

        // 4. Cannot delete .env key (403 Forbidden)
        let del_env = client
            .delete(format!("{base}/api/admin/keys/groq%231"))
            .send()
            .await
            .unwrap();
        assert_eq!(del_env.status(), reqwest::StatusCode::FORBIDDEN);

        // 5. Verify persistence across AppState reload
        let reloaded_state = AppState::new(make_cfg(), reqwest::Client::new()).await;
        assert!(reloaded_state.pool.get_entry_by_id(&custom_id).is_some());
        assert!(reloaded_state.pool.get_entry_by_id("groq#1").is_some());
        assert!(reloaded_state
            .current_redactor()
            .redact_str("sk-custom-hotload-secret-4321")
            .contains("[REDACTED]"));

        // 6. Delete custom key succeeds and updates custom_keys.json
        let del_custom = client
            .delete(format!("{base}/api/admin/keys/{custom_id}"))
            .send()
            .await
            .unwrap();
        assert_eq!(del_custom.status(), reqwest::StatusCode::OK);
        assert!(load_custom_keys(&data_dir).is_empty());

        let _ = std::fs::remove_dir_all(&data_dir);
    }

    #[tokio::test]
    async fn admin_cache_flush_clears_l1_entries() {
        let (mock_url, _) = spawn_mock_upstreams(200, 200).await;
        let k_url = spawn_kilorouter(&mock_url, 100, 200).await;
        let client = reqwest::Client::new();

        // Populate L1 cache via /v1/chat/completions
        let r1 = client
            .post(format!("{k_url}/v1/chat/completions"))
            .json(&json!({
                "model": "kilorouter-auto",
                "messages": [{"role": "user", "content": "cache me"}]
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(r1.status(), reqwest::StatusCode::OK);
        assert_eq!(r1.headers().get("x-kilorouter-cache").unwrap(), "MISS");

        let r2 = client
            .post(format!("{k_url}/v1/chat/completions"))
            .json(&json!({
                "model": "kilorouter-auto",
                "messages": [{"role": "user", "content": "cache me"}]
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(r2.headers().get("x-kilorouter-cache").unwrap(), "HIT-L1");

        // Flush cache via admin API
        let flush = client
            .post(format!("{k_url}/api/admin/cache/flush"))
            .send()
            .await
            .unwrap();
        assert_eq!(flush.status(), reqwest::StatusCode::OK);
        let flush_json = flush.json::<Value>().await.unwrap();
        assert_eq!(flush_json["ok"], true);
        assert!(flush_json["l1_evicted"].as_u64().unwrap() >= 1);

        // Next request is a MISS again
        let r3 = client
            .post(format!("{k_url}/v1/chat/completions"))
            .json(&json!({
                "model": "kilorouter-auto",
                "messages": [{"role": "user", "content": "cache me"}]
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(r3.headers().get("x-kilorouter-cache").unwrap(), "MISS");
    }

    #[tokio::test]
    async fn admin_custom_google_key_drives_dag_planner_and_test_all() {
        let (mock_url, _) = spawn_mock_upstreams(200, 200).await;
        let planner_hits = Arc::new(AtomicUsize::new(0));
        let hits_clone = planner_hits.clone();

        let mock_google = Router::new()
            .route("/models", get(|| async { Json(json!({"models": []})) }))
            .route(
                "/interactions",
                post(move || {
                    let hits = hits_clone.clone();
                    async move {
                        hits.fetch_add(1, Ordering::Relaxed);
                        Json(json!({
                            "outputs": [{
                                "text": serde_json::to_string(&json!({
                                    "skills": [],
                                    "tasks": [{
                                        "id": "t1",
                                        "target_files": ["src/main.rs"],
                                        "interface_signature": "fn main()",
                                        "depends_on": [],
                                        "model_tier": "small",
                                        "prompt": "Implement step 1"
                                    }]
                                })).unwrap()
                            }]
                        }))
                    }
                }),
            );
        let g_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let g_addr = g_listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(g_listener, mock_google).await;
        });

        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let data_dir = std::env::temp_dir().join(format!("kilorouter_google_dag_{nanos}"));

        let cfg = Config {
            listen_addr: "127.0.0.1:0".to_string(),
            groq_base_url: format!("{mock_url}/groq"),
            cloudflare_base_url: format!("{mock_url}/cf"),
            electronhub_base_url: format!("{mock_url}/eh"),
            openrouter_base_url: format!("{mock_url}/openrouter"),
            siliconflow_base_url: format!("{mock_url}/sf"),
            zhipu_base_url: format!("{mock_url}/zhipu"),
            huggingface_base_url: format!("{mock_url}/hf"),
            sealion_base_url: format!("{mock_url}/sealion"),
            kilo_base_url: format!("{mock_url}/kilo"),
            freellm_base_url: format!("{mock_url}/freellm"),
            google_base_url: format!("http://{g_addr}"),
            redis_url: None,
            cache_ttl_secs: 60,
            cache_max_entries: 100,
            rate_limit_rps: 100,
            rate_limit_burst: 200,
            admin_token: None,
            data_dir: data_dir.clone(),
            groq_keys: vec!["gsk_env_12345678".to_string()],
            google_keys: vec![], // No .env Google keys initially
            cloudflare_keys: vec![],
            electronhub_keys: vec![],
            openrouter_key: None,
            siliconflow_key: None,
            zhipu_key: None,
            huggingface_key: None,
            sealion_key: None,
            kilo_key: None,
            freellm_api_key: None,
            all_secrets: vec!["gsk_env_12345678".to_string()],
        };

        let state = AppState::new(cfg, reqwest::Client::new()).await;
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, router(state)).await;
        });

        let client = reqwest::Client::new();
        let base = format!("http://{addr}");

        // Add custom Google planner key from Admin API
        let add = client
            .post(format!("{base}/api/admin/keys"))
            .json(&json!({
                "provider": "google",
                "api_key": "AIzaCustomPlannerSecret9999",
                "label": "Custom Gemini Planner"
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(add.status(), reqwest::StatusCode::CREATED);

        // Trigger test-all and confirm both groq#1 and custom google key are probed
        let test_all = client
            .post(format!("{base}/api/admin/keys/test-all"))
            .send()
            .await
            .unwrap();
        assert_eq!(test_all.status(), reqwest::StatusCode::OK);
        let test_all_json = test_all.json::<Value>().await.unwrap();
        assert_eq!(test_all_json["total"], 2);
        let google_probe = test_all_json["results"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["provider"] == "google")
            .unwrap();
        assert_eq!(google_probe["ok"], true);
        assert_eq!(google_probe["status"], 200);

        // Send a multi-file coding prompt that should trigger the DAG planner using the custom Google key
        let comp = client
            .post(format!("{base}/v1/chat/completions"))
            .json(&json!({
                "model": "kilorouter-pro",
                "messages": [{
                    "role": "user",
                    "content": "Refactor src/routes.rs and src/planner/gemini.rs to extract a helper, add unit tests, and verify everything."
                }]
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(comp.status(), reqwest::StatusCode::OK);
        assert_eq!(
            comp.headers().get("x-kilorouter-route").unwrap(),
            "dag-pipeline"
        );
        assert!(planner_hits.load(Ordering::Relaxed) >= 1);

        let _ = std::fs::remove_dir_all(&data_dir);
    }
}
