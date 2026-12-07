pub mod cloudflare;
pub mod pool;

use crate::config::Config;
use crate::providers::cloudflare::parse_cloudflare_credential;
use crate::providers::pool::{KeyEntry, PlannerKeyEntry, ProviderKind, ProviderPool};
use crate::redact::SecretRedactor;
use serde::Serialize;
use serde_json::json;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::task::JoinSet;

#[derive(Debug, Clone, Serialize)]
pub struct KeyProbeResult {
    pub index: usize,
    pub id: String,
    pub provider: String,
    pub tier: &'static str,
    pub label: String,
    pub status: Option<u16>,
    pub latency_ms: u128,
    pub ok: bool,
    pub detail: String,
}

pub async fn run_check_keys(config: &Config, client: &reqwest::Client) -> (usize, usize) {
    let redactor = Arc::new(SecretRedactor::new(
        config.all_secrets.iter().map(String::as_str),
    ));

    enum ProbeMethod {
        Get,
        Post(serde_json::Value),
    }

    struct ProbeSpec {
        index: usize,
        tier: &'static str,
        label: String,
        url: String,
        auth_header: (&'static str, String),
        method: ProbeMethod,
    }

    let mut specs: Vec<ProbeSpec> = Vec::new();
    let mut idx = 0usize;

    let mut next_idx = || {
        idx += 1;
        idx
    };

    for (i, key) in config.google_keys.iter().enumerate() {
        specs.push(ProbeSpec {
            index: next_idx(),
            tier: "Planner",
            label: format!("google#{}", i + 1),
            url: format!("{}/models", config.google_base_url),
            auth_header: ("x-goog-api-key", key.clone()),
            method: ProbeMethod::Get,
        });
    }

    for (i, key) in config.groq_keys.iter().enumerate() {
        specs.push(ProbeSpec {
            index: next_idx(),
            tier: "Tier1",
            label: format!("groq#{}", i + 1),
            url: format!("{}/models", config.groq_base_url),
            auth_header: ("Authorization", format!("Bearer {key}")),
            method: ProbeMethod::Get,
        });
    }

    for (i, raw) in config.cloudflare_keys.iter().enumerate() {
        if let Some(acct) = parse_cloudflare_credential(i + 1, raw) {
            specs.push(ProbeSpec {
                index: next_idx(),
                tier: "Tier1",
                label: format!("cf#{}({})", acct.slot, acct.account_hint),
                url: acct.chat_completions_url(&config.cloudflare_base_url),
                auth_header: ("Authorization", format!("Bearer {}", acct.api_token)),
                method: ProbeMethod::Post(json!({
                    "model": "@cf/meta/llama-3.1-8b-instruct-fast",
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 1
                })),
            });
        } else {
            specs.push(ProbeSpec {
                index: next_idx(),
                tier: "Tier1",
                label: format!("cf#{}[malformed]", i + 1),
                url: String::new(),
                auth_header: ("Authorization", String::new()),
                method: ProbeMethod::Get,
            });
        }
    }

    for (i, key) in config.electronhub_keys.iter().enumerate() {
        specs.push(ProbeSpec {
            index: next_idx(),
            tier: "Tier1",
            label: format!("electronhub#{}", i + 1),
            url: format!("{}/chat/completions", config.electronhub_base_url),
            auth_header: ("Authorization", format!("Bearer {key}")),
            method: ProbeMethod::Post(json!({
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 1
            })),
        });
    }

    if let Some(key) = &config.openrouter_key {
        specs.push(ProbeSpec {
            index: next_idx(),
            tier: "Tier2",
            label: "openrouter#1".to_string(),
            url: format!("{}/auth/key", config.openrouter_base_url),
            auth_header: ("Authorization", format!("Bearer {key}")),
            method: ProbeMethod::Get,
        });
    }

    if let Some(key) = &config.siliconflow_key {
        specs.push(ProbeSpec {
            index: next_idx(),
            tier: "Tier2",
            label: "siliconflow#1".to_string(),
            url: format!("{}/models", config.siliconflow_base_url),
            auth_header: ("Authorization", format!("Bearer {key}")),
            method: ProbeMethod::Get,
        });
    }

    if let Some(key) = &config.zhipu_key {
        specs.push(ProbeSpec {
            index: next_idx(),
            tier: "Tier2",
            label: "zhipu#1".to_string(),
            url: format!("{}/chat/completions", config.zhipu_base_url),
            auth_header: ("Authorization", format!("Bearer {key}")),
            method: ProbeMethod::Post(json!({
                "model": "glm-4.5-flash",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 1
            })),
        });
    }

    if let Some(key) = &config.huggingface_key {
        specs.push(ProbeSpec {
            index: next_idx(),
            tier: "Tier2",
            label: "huggingface#1".to_string(),
            url: format!("{}/models", config.huggingface_base_url),
            auth_header: ("Authorization", format!("Bearer {key}")),
            method: ProbeMethod::Get,
        });
    }

    if let Some(key) = &config.sealion_key {
        specs.push(ProbeSpec {
            index: next_idx(),
            tier: "Tier2",
            label: "sealion#1".to_string(),
            url: format!("{}/chat/completions", config.sealion_base_url),
            auth_header: ("Authorization", format!("Bearer {key}")),
            method: ProbeMethod::Post(json!({
                "model": "aisingapore/Qwen-SEA-LION-v4-32B-IT",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 1
            })),
        });
    }

    if let Some(key) = &config.kilo_key {
        specs.push(ProbeSpec {
            index: next_idx(),
            tier: "Tier2",
            label: "kilo#1".to_string(),
            url: format!("{}/chat/completions", config.kilo_base_url),
            auth_header: ("Authorization", format!("Bearer {key}")),
            method: ProbeMethod::Post(json!({
                "model": "kilo-auto/free",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 1
            })),
        });
    }

    if let Some(key) = &config.freellm_api_key {
        specs.push(ProbeSpec {
            index: next_idx(),
            tier: "Tier3",
            label: "freellmapi#1".to_string(),
            url: format!("{}/chat/completions", config.freellm_base_url),
            auth_header: ("Authorization", format!("Bearer {key}")),
            method: ProbeMethod::Post(json!({
                "model": "auto:fast",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 1
            })),
        });
    }

    let mut set = JoinSet::new();
    for spec in specs {
        let client = client.clone();
        let redactor = redactor.clone();
        set.spawn(async move {
            if spec.url.is_empty() {
                return KeyProbeResult {
                    index: spec.index,
                    id: spec.label.clone(),
                    provider: spec.label.split('#').next().unwrap_or("unknown").to_string(),
                    tier: spec.tier,
                    label: spec.label,
                    status: None,
                    latency_ms: 0,
                    ok: false,
                    detail: "malformed credential".to_string(),
                };
            }

            let start = Instant::now();
            let req = match spec.method {
                ProbeMethod::Get => client.get(&spec.url),
                ProbeMethod::Post(body) => client
                    .post(&spec.url)
                    .header(reqwest::header::CONTENT_TYPE, "application/json")
                    .json(&body),
            };
            let req = req
                .header(spec.auth_header.0, spec.auth_header.1)
                .timeout(Duration::from_secs(25));

            match req.send().await {
                Ok(resp) => {
                    let status = resp.status();
                    let latency_ms = start.elapsed().as_millis();
                    let ok = status.is_success();
                    let detail = if ok {
                        "OK".to_string()
                    } else {
                        let text = resp.text().await.unwrap_or_default();
                        let redacted = redactor.redact_str(&text);
                        redacted.chars().take(80).collect()
                    };
                    KeyProbeResult {
                        index: spec.index,
                        id: spec.label.clone(),
                        provider: spec.label.split('#').next().unwrap_or("unknown").to_string(),
                        tier: spec.tier,
                        label: spec.label,
                        status: Some(status.as_u16()),
                        latency_ms,
                        ok,
                        detail,
                    }
                }
                Err(err) => KeyProbeResult {
                    index: spec.index,
                    id: spec.label.clone(),
                    provider: spec.label.split('#').next().unwrap_or("unknown").to_string(),
                    tier: spec.tier,
                    label: spec.label,
                    status: None,
                    latency_ms: start.elapsed().as_millis(),
                    ok: false,
                    detail: redactor
                        .redact_str(&err.to_string())
                        .chars()
                        .take(80)
                        .collect(),
                },
            }
        });
    }

    let mut results = Vec::new();
    while let Some(res) = set.join_next().await {
        if let Ok(item) = res {
            results.push(item);
        }
    }
    results.sort_by_key(|r| r.index);

    println!(
        "{:<4} {:<8} {:<24} {:<8} {:<10} RESULT",
        "#", "TIER", "KEY_SLOT", "STATUS", "LATENCY"
    );
    println!("{}", "-".repeat(78));
    let mut passed = 0usize;
    let total = results.len();
    for r in &results {
        if r.ok {
            passed += 1;
        }
        let status_str = r
            .status
            .map(|s| s.to_string())
            .unwrap_or_else(|| "ERR".to_string());
        println!(
            "{:<4} {:<8} {:<24} {:<8} {:<10} {}",
            r.index,
            r.tier,
            r.label,
            status_str,
            format!("{}ms", r.latency_ms),
            if r.ok { "OK" } else { r.detail.as_str() }
        );
    }
    println!("{}", "-".repeat(78));
    println!("Summary: {passed}/{total} keys healthy");

    (passed, total)
}

pub async fn probe_pool_entry(
    index: usize,
    entry: &KeyEntry,
    client: &reqwest::Client,
    redactor: &SecretRedactor,
) -> KeyProbeResult {
    let tier_str = match entry.tier {
        crate::providers::pool::Tier::Tier1 => "tier1",
        crate::providers::pool::Tier::Tier2 => "tier2",
        crate::providers::pool::Tier::Tier3 => "tier3",
    };
    let display_label = entry.label.clone().unwrap_or_else(|| entry.id.clone());

    let (is_get, url) = match entry.provider {
        ProviderKind::Groq | ProviderKind::SiliconFlow | ProviderKind::HuggingFace => {
            if let Some(base) = entry.chat_url.strip_suffix("/chat/completions") {
                (true, format!("{base}/models"))
            } else {
                (false, entry.chat_url.clone())
            }
        }
        ProviderKind::OpenRouter => {
            if let Some(base) = entry.chat_url.strip_suffix("/chat/completions") {
                (true, format!("{base}/auth/key"))
            } else {
                (false, entry.chat_url.clone())
            }
        }
        _ => (false, entry.chat_url.clone()),
    };

    let start = Instant::now();
    let req = if is_get {
        client.get(&url)
    } else {
        let probe_model = entry
            .model_override
            .clone()
            .unwrap_or_else(|| entry.provider.map_model("kilorouter-fast"));
        client
            .post(&url)
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .json(&json!({
                "model": probe_model,
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 1
            }))
    };

    match req
        .bearer_auth(&entry.api_key)
        .timeout(Duration::from_secs(20))
        .send()
        .await
    {
        Ok(resp) => {
            let status = resp.status();
            let latency_ms = start.elapsed().as_millis();
            let ok = status.is_success();
            let detail = if ok {
                "OK".to_string()
            } else {
                let text = resp.text().await.unwrap_or_default();
                redactor.redact_str(&text).chars().take(120).collect()
            };
            KeyProbeResult {
                index,
                id: entry.id.clone(),
                provider: entry.provider.as_str().to_string(),
                tier: tier_str,
                label: display_label,
                status: Some(status.as_u16()),
                latency_ms,
                ok,
                detail,
            }
        }
        Err(err) => KeyProbeResult {
            index,
            id: entry.id.clone(),
            provider: entry.provider.as_str().to_string(),
            tier: tier_str,
            label: display_label,
            status: None,
            latency_ms: start.elapsed().as_millis(),
            ok: false,
            detail: redactor
                .redact_str(&err.to_string())
                .chars()
                .take(120)
                .collect(),
        },
    }
}

pub async fn probe_planner_entry(
    index: usize,
    entry: &PlannerKeyEntry,
    client: &reqwest::Client,
    redactor: &SecretRedactor,
) -> KeyProbeResult {
    let url = format!("{}/models", entry.base_url.trim_end_matches('/'));
    let display_label = entry.label.clone().unwrap_or_else(|| entry.id.clone());
    let start = Instant::now();

    match client
        .get(&url)
        .header("x-goog-api-key", &entry.api_key)
        .timeout(Duration::from_secs(20))
        .send()
        .await
    {
        Ok(resp) => {
            let status = resp.status();
            let latency_ms = start.elapsed().as_millis();
            let ok = status.is_success();
            let detail = if ok {
                "OK".to_string()
            } else {
                let text = resp.text().await.unwrap_or_default();
                redactor.redact_str(&text).chars().take(120).collect()
            };
            KeyProbeResult {
                index,
                id: entry.id.clone(),
                provider: "google".to_string(),
                tier: "planner",
                label: display_label,
                status: Some(status.as_u16()),
                latency_ms,
                ok,
                detail,
            }
        }
        Err(err) => KeyProbeResult {
            index,
            id: entry.id.clone(),
            provider: "google".to_string(),
            tier: "planner",
            label: display_label,
            status: None,
            latency_ms: start.elapsed().as_millis(),
            ok: false,
            detail: redactor
                .redact_str(&err.to_string())
                .chars()
                .take(120)
                .collect(),
        },
    }
}

pub async fn probe_all_pool(
    pool: &ProviderPool,
    client: &reqwest::Client,
    redactor: Arc<SecretRedactor>,
) -> Vec<KeyProbeResult> {
    let (planners, entries) = pool.all_entries_for_probe();
    let mut set = JoinSet::new();
    let mut idx = 0usize;

    for p in planners {
        idx += 1;
        let i = idx;
        let c = client.clone();
        let r = redactor.clone();
        set.spawn(async move { probe_planner_entry(i, &p, &c, &r).await });
    }

    for e in entries {
        idx += 1;
        let i = idx;
        let c = client.clone();
        let r = redactor.clone();
        set.spawn(async move { probe_pool_entry(i, &e, &c, &r).await });
    }

    let mut results = Vec::new();
    while let Some(res) = set.join_next().await {
        if let Ok(item) = res {
            results.push(item);
        }
    }
    results.sort_by_key(|r| r.index);
    results
}
