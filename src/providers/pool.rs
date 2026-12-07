use crate::config::Config;
use crate::custom_keys::{mask_api_key, CustomKeyRecord};
use crate::providers::cloudflare::{map_cloudflare_model, parse_cloudflare_credential};
use dashmap::DashMap;
use serde::Serialize;
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

pub const DEFAULT_COOLDOWN_MS: u64 = 15_000;
pub const CIRCUIT_FAILURE_THRESHOLD: u32 = 3;
pub const CIRCUIT_OPEN_MS: u64 = 30_000;
const PER_KEY_PERMITS: usize = 6;
const TIER1_PROVIDER_PERMITS: usize = 32;
const SINGLE_KEY_PROVIDER_PERMITS: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Tier {
    Tier1 = 0,
    Tier2 = 1,
    Tier3 = 2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ProviderKind {
    Groq,
    Cloudflare,
    ElectronHub,
    OpenRouter,
    SiliconFlow,
    Zhipu,
    HuggingFace,
    SeaLion,
    Kilo,
    FreeLlmApi,
    Custom,
}

impl ProviderKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Groq => "groq",
            Self::Cloudflare => "cloudflare",
            Self::ElectronHub => "electronhub",
            Self::OpenRouter => "openrouter",
            Self::SiliconFlow => "siliconflow",
            Self::Zhipu => "zhipu",
            Self::HuggingFace => "huggingface",
            Self::SeaLion => "sealion",
            Self::Kilo => "kilo",
            Self::FreeLlmApi => "freellmapi",
            Self::Custom => "custom",
        }
    }

    pub fn map_model(&self, requested: &str) -> String {
        match self {
            Self::Groq => match requested {
                "kilorouter-tier-small" => "llama-3.1-8b-instant".to_string(),
                "kilorouter-fast" | "kilorouter-tier-medium" => "openai/gpt-oss-20b".to_string(),
                "kilorouter-tier-heavy" | "kilorouter-auto" | "kilorouter-pro" => {
                    "openai/gpt-oss-120b".to_string()
                }
                other => other.to_string(),
            },
            Self::Cloudflare => map_cloudflare_model(requested),
            Self::ElectronHub => match requested {
                "kilorouter-fast"
                | "kilorouter-tier-small"
                | "kilorouter-tier-medium"
                | "kilorouter-tier-heavy"
                | "kilorouter-auto"
                | "kilorouter-pro" => "gpt-4o-mini".to_string(),
                other => other.to_string(),
            },
            Self::OpenRouter => match requested {
                "kilorouter-fast"
                | "kilorouter-tier-small"
                | "kilorouter-tier-medium"
                | "kilorouter-tier-heavy"
                | "kilorouter-auto"
                | "kilorouter-pro" => "meta-llama/llama-3.3-70b-instruct:free".to_string(),
                other => other.to_string(),
            },
            Self::SiliconFlow => match requested {
                "kilorouter-fast" | "kilorouter-tier-small" | "kilorouter-tier-medium" => {
                    "Qwen/Qwen2.5-7B-Instruct".to_string()
                }
                "kilorouter-tier-heavy" | "kilorouter-auto" | "kilorouter-pro" => {
                    "Qwen/Qwen2.5-72B-Instruct".to_string()
                }
                other => other.to_string(),
            },
            Self::Zhipu => "glm-4.5-flash".to_string(),
            Self::HuggingFace => match requested {
                "kilorouter-fast" | "kilorouter-tier-small" | "kilorouter-tier-medium" => {
                    "Qwen/Qwen2.5-7B-Instruct".to_string()
                }
                "kilorouter-tier-heavy" | "kilorouter-auto" | "kilorouter-pro" => {
                    "Qwen/Qwen2.5-72B-Instruct".to_string()
                }
                other => other.to_string(),
            },
            Self::SeaLion => "aisingapore/Qwen-SEA-LION-v4-32B-IT".to_string(),
            Self::Kilo => match requested {
                "kilorouter-fast"
                | "kilorouter-tier-small"
                | "kilorouter-tier-medium"
                | "kilorouter-tier-heavy"
                | "kilorouter-auto"
                | "kilorouter-pro" => "kilo-auto/free".to_string(),
                other => other.to_string(),
            },
            Self::FreeLlmApi => match requested {
                "kilorouter-fast" | "kilorouter-tier-small" => "auto:fast".to_string(),
                "kilorouter-tier-medium" => "auto:coding".to_string(),
                "kilorouter-tier-heavy" | "kilorouter-auto" | "kilorouter-pro" => "auto".to_string(),
                other => other.to_string(),
            },
            Self::Custom => requested.to_string(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum CircuitState {
    Closed = 0,
    Open = 1,
    HalfOpen = 2,
}

impl CircuitState {
    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Open,
            2 => Self::HalfOpen,
            _ => Self::Closed,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeySource {
    Env,
    Custom,
}

impl KeySource {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Env => "env",
            Self::Custom => "custom",
        }
    }
}

#[derive(Clone)]
pub struct KeyEntry {
    pub id: String,
    pub tier: Tier,
    pub provider: ProviderKind,
    pub chat_url: String,
    pub api_key: String,
    pub masked_key: String,
    pub source: KeySource,
    pub label: Option<String>,
    pub model_override: Option<String>,
    pub bulkhead: Arc<Semaphore>,
}

#[derive(Clone)]
pub struct PlannerKeyEntry {
    pub id: String,
    pub api_key: String,
    pub masked_key: String,
    pub source: KeySource,
    pub label: Option<String>,
    pub base_url: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct KeySnapshot {
    pub id: String,
    pub provider: String,
    pub tier: String,
    pub source: String,
    pub label: Option<String>,
    pub masked_key: String,
    pub chat_url: String,
    pub model_override: Option<String>,
    pub health_state: String,
    pub circuit_state: String,
    pub cooldown_remaining_ms: u64,
    pub total_requests: u64,
    pub total_failures: u64,
    pub rate_limit_hits: u64,
    pub consecutive_failures: u32,
}

impl fmt::Debug for KeyEntry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("KeyEntry")
            .field("id", &self.id)
            .field("tier", &self.tier)
            .field("provider", &self.provider)
            .field("chat_url", &self.chat_url)
            .finish()
    }
}

pub struct KeyHealth {
    cooldown_until_ms: AtomicU64,
    circuit_state: AtomicU8,
    consecutive_failures: AtomicU32,
    open_until_ms: AtomicU64,
    half_open_probe_in_flight: AtomicBool,
    total_requests: AtomicU64,
    total_failures: AtomicU64,
    rate_limit_hits: AtomicU64,
}

impl Default for KeyHealth {
    fn default() -> Self {
        Self {
            cooldown_until_ms: AtomicU64::new(0),
            circuit_state: AtomicU8::new(CircuitState::Closed as u8),
            consecutive_failures: AtomicU32::new(0),
            open_until_ms: AtomicU64::new(0),
            half_open_probe_in_flight: AtomicBool::new(false),
            total_requests: AtomicU64::new(0),
            total_failures: AtomicU64::new(0),
            rate_limit_hits: AtomicU64::new(0),
        }
    }
}

impl KeyHealth {
    pub fn circuit_state(&self) -> CircuitState {
        CircuitState::from_u8(self.circuit_state.load(Ordering::Acquire))
    }

    pub fn try_acquire_slot(&self, now_ms: u64) -> bool {
        if self.cooldown_until_ms.load(Ordering::Acquire) > now_ms {
            return false;
        }

        match self.circuit_state() {
            CircuitState::Closed => true,
            CircuitState::Open => {
                let open_until = self.open_until_ms.load(Ordering::Acquire);
                if now_ms < open_until {
                    return false;
                }
                if self
                    .circuit_state
                    .compare_exchange(
                        CircuitState::Open as u8,
                        CircuitState::HalfOpen as u8,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    )
                    .is_ok()
                {
                    self.half_open_probe_in_flight
                        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                        .is_ok()
                } else {
                    false
                }
            }
            CircuitState::HalfOpen => self
                .half_open_probe_in_flight
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_ok(),
        }
    }

    pub fn record_success(&self) {
        self.total_requests.fetch_add(1, Ordering::Relaxed);
        self.consecutive_failures.store(0, Ordering::Release);
        self.cooldown_until_ms.store(0, Ordering::Release);
        self.open_until_ms.store(0, Ordering::Release);
        self.half_open_probe_in_flight
            .store(false, Ordering::Release);
        self.circuit_state
            .store(CircuitState::Closed as u8, Ordering::Release);
    }

    pub fn record_failure(&self, now_ms: u64, cooldown_ms: u64) {
        self.total_requests.fetch_add(1, Ordering::Relaxed);
        self.total_failures.fetch_add(1, Ordering::Relaxed);

        if cooldown_ms > 0 {
            let until = now_ms.saturating_add(cooldown_ms);
            self.cooldown_until_ms.fetch_max(until, Ordering::AcqRel);
        }

        let was_half_open = self.circuit_state() == CircuitState::HalfOpen;
        let failures = self.consecutive_failures.fetch_add(1, Ordering::AcqRel) + 1;
        if was_half_open || failures >= CIRCUIT_FAILURE_THRESHOLD {
            self.open_until_ms
                .store(now_ms.saturating_add(CIRCUIT_OPEN_MS), Ordering::Release);
            self.circuit_state
                .store(CircuitState::Open as u8, Ordering::Release);
        }

        self.half_open_probe_in_flight
            .store(false, Ordering::Release);
    }

    pub fn record_rate_limit(&self) {
        self.rate_limit_hits.fetch_add(1, Ordering::Relaxed);
    }

    pub fn cooldown_remaining_ms(&self, now_ms: u64) -> u64 {
        self.cooldown_until_ms
            .load(Ordering::Acquire)
            .saturating_sub(now_ms)
    }

    pub fn total_requests(&self) -> u64 {
        self.total_requests.load(Ordering::Relaxed)
    }

    pub fn total_failures(&self) -> u64 {
        self.total_failures.load(Ordering::Relaxed)
    }

    pub fn rate_limit_hits(&self) -> u64 {
        self.rate_limit_hits.load(Ordering::Relaxed)
    }

    pub fn consecutive_failures(&self) -> u32 {
        self.consecutive_failures.load(Ordering::Relaxed)
    }

    pub fn health_label(&self, now_ms: u64) -> &'static str {
        match self.circuit_state() {
            CircuitState::Open => "circuit_open",
            CircuitState::HalfOpen => "half_open",
            CircuitState::Closed => {
                if self.cooldown_remaining_ms(now_ms) > 0 {
                    "cooldown"
                } else {
                    "healthy"
                }
            }
        }
    }

    pub fn release_probe_neutral(&self) {
        self.half_open_probe_in_flight
            .store(false, Ordering::Release);
        let _ = self.circuit_state.compare_exchange(
            CircuitState::HalfOpen as u8,
            CircuitState::Closed as u8,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
    }
}

pub struct AcquiredKey {
    pub entry: Arc<KeyEntry>,
    pub health: Arc<KeyHealth>,
    key_permit: Option<OwnedSemaphorePermit>,
    provider_permit: Option<OwnedSemaphorePermit>,
    settled: bool,
}

impl AcquiredKey {
    pub fn record_success(&mut self) {
        self.settled = true;
        self.health.record_success();
    }

    pub fn record_failure(&mut self, now_ms: u64, cooldown_ms: u64) {
        self.settled = true;
        self.health.record_failure(now_ms, cooldown_ms);
    }

    pub fn record_rate_limit(&self) {
        self.health.record_rate_limit();
    }

    pub fn release_neutral(&mut self) {
        self.settled = true;
        self.health.release_probe_neutral();
    }

    pub fn take_permits(&mut self) -> (Option<OwnedSemaphorePermit>, Option<OwnedSemaphorePermit>) {
        (self.key_permit.take(), self.provider_permit.take())
    }
}

impl Drop for AcquiredKey {
    fn drop(&mut self) {
        if !self.settled {
            self.health.release_probe_neutral();
        }
    }
}

struct TierBuckets {
    tier1: Vec<Arc<KeyEntry>>,
    tier2: Vec<Arc<KeyEntry>>,
    tier3: Vec<Arc<KeyEntry>>,
}

pub struct ProviderPool {
    tiers: RwLock<TierBuckets>,
    planner_keys: RwLock<Vec<PlannerKeyEntry>>,
    health: DashMap<String, Arc<KeyHealth>>,
    provider_bulkheads: DashMap<ProviderKind, Arc<Semaphore>>,
    rr_counters: [AtomicUsize; 3],
}

impl ProviderPool {
    pub fn from_config(config: &Config) -> Self {
        let mut tier1 = Vec::new();
        let mut tier2 = Vec::new();
        let mut tier3 = Vec::new();
        let mut planner_keys = Vec::new();
        let health = DashMap::new();
        let provider_bulkheads = DashMap::new();

        for (provider, permits) in [
            (ProviderKind::Groq, TIER1_PROVIDER_PERMITS),
            (ProviderKind::Cloudflare, TIER1_PROVIDER_PERMITS),
            (ProviderKind::ElectronHub, SINGLE_KEY_PROVIDER_PERMITS),
            (ProviderKind::OpenRouter, SINGLE_KEY_PROVIDER_PERMITS),
            (ProviderKind::SiliconFlow, SINGLE_KEY_PROVIDER_PERMITS),
            (ProviderKind::Zhipu, SINGLE_KEY_PROVIDER_PERMITS),
            (ProviderKind::HuggingFace, SINGLE_KEY_PROVIDER_PERMITS),
            (ProviderKind::SeaLion, SINGLE_KEY_PROVIDER_PERMITS),
            (ProviderKind::Kilo, SINGLE_KEY_PROVIDER_PERMITS),
            (ProviderKind::FreeLlmApi, SINGLE_KEY_PROVIDER_PERMITS),
            (ProviderKind::Custom, TIER1_PROVIDER_PERMITS),
        ] {
            provider_bulkheads.insert(provider, Arc::new(Semaphore::new(permits)));
        }

        let mut push_entry = |entry: KeyEntry| {
            let id = entry.id.clone();
            let tier = entry.tier;
            let arc_entry = Arc::new(entry);
            health.insert(id, Arc::new(KeyHealth::default()));
            match tier {
                Tier::Tier1 => tier1.push(arc_entry),
                Tier::Tier2 => tier2.push(arc_entry),
                Tier::Tier3 => tier3.push(arc_entry),
            }
        };

        // Planner: Google Gemini
        for (idx, key) in config.google_keys.iter().enumerate() {
            planner_keys.push(PlannerKeyEntry {
                id: format!("google#{}", idx + 1),
                api_key: key.clone(),
                masked_key: mask_api_key(key),
                source: KeySource::Env,
                label: None,
                base_url: config.google_base_url.clone(),
            });
        }

        // Tier 1: Groq
        let groq_url = format!("{}/chat/completions", config.groq_base_url);
        for (idx, key) in config.groq_keys.iter().enumerate() {
            push_entry(KeyEntry {
                id: format!("groq#{}", idx + 1),
                tier: Tier::Tier1,
                provider: ProviderKind::Groq,
                chat_url: groq_url.clone(),
                api_key: key.clone(),
                masked_key: mask_api_key(key),
                source: KeySource::Env,
                label: None,
                model_override: None,
                bulkhead: Arc::new(Semaphore::new(PER_KEY_PERMITS)),
            });
        }

        // Tier 1: Cloudflare (dynamic account_id URL)
        for (idx, raw) in config.cloudflare_keys.iter().enumerate() {
            if let Some(acct) = parse_cloudflare_credential(idx + 1, raw) {
                push_entry(KeyEntry {
                    id: format!("cf#{}({})", acct.slot, acct.account_hint),
                    tier: Tier::Tier1,
                    provider: ProviderKind::Cloudflare,
                    chat_url: acct.chat_completions_url(&config.cloudflare_base_url),
                    api_key: acct.api_token,
                    masked_key: mask_api_key(raw),
                    source: KeySource::Env,
                    label: None,
                    model_override: None,
                    bulkhead: Arc::new(Semaphore::new(PER_KEY_PERMITS)),
                });
            }
        }

        // Tier 1: ElectronHub
        let eh_url = format!("{}/chat/completions", config.electronhub_base_url);
        for (idx, key) in config.electronhub_keys.iter().enumerate() {
            push_entry(KeyEntry {
                id: format!("electronhub#{}", idx + 1),
                tier: Tier::Tier1,
                provider: ProviderKind::ElectronHub,
                chat_url: eh_url.clone(),
                api_key: key.clone(),
                masked_key: mask_api_key(key),
                source: KeySource::Env,
                label: None,
                model_override: None,
                bulkhead: Arc::new(Semaphore::new(PER_KEY_PERMITS)),
            });
        }

        // Tier 2: Direct Overflow
        if let Some(key) = &config.openrouter_key {
            push_entry(KeyEntry {
                id: "openrouter#1".to_string(),
                tier: Tier::Tier2,
                provider: ProviderKind::OpenRouter,
                chat_url: format!("{}/chat/completions", config.openrouter_base_url),
                api_key: key.clone(),
                masked_key: mask_api_key(key),
                source: KeySource::Env,
                label: None,
                model_override: None,
                bulkhead: Arc::new(Semaphore::new(PER_KEY_PERMITS)),
            });
        }
        if let Some(key) = &config.siliconflow_key {
            push_entry(KeyEntry {
                id: "siliconflow#1".to_string(),
                tier: Tier::Tier2,
                provider: ProviderKind::SiliconFlow,
                chat_url: format!("{}/chat/completions", config.siliconflow_base_url),
                api_key: key.clone(),
                masked_key: mask_api_key(key),
                source: KeySource::Env,
                label: None,
                model_override: None,
                bulkhead: Arc::new(Semaphore::new(PER_KEY_PERMITS)),
            });
        }
        if let Some(key) = &config.zhipu_key {
            push_entry(KeyEntry {
                id: "zhipu#1".to_string(),
                tier: Tier::Tier2,
                provider: ProviderKind::Zhipu,
                chat_url: format!("{}/chat/completions", config.zhipu_base_url),
                api_key: key.clone(),
                masked_key: mask_api_key(key),
                source: KeySource::Env,
                label: None,
                model_override: None,
                bulkhead: Arc::new(Semaphore::new(PER_KEY_PERMITS)),
            });
        }
        if let Some(key) = &config.huggingface_key {
            push_entry(KeyEntry {
                id: "huggingface#1".to_string(),
                tier: Tier::Tier2,
                provider: ProviderKind::HuggingFace,
                chat_url: format!("{}/chat/completions", config.huggingface_base_url),
                api_key: key.clone(),
                masked_key: mask_api_key(key),
                source: KeySource::Env,
                label: None,
                model_override: None,
                bulkhead: Arc::new(Semaphore::new(PER_KEY_PERMITS)),
            });
        }
        if let Some(key) = &config.sealion_key {
            push_entry(KeyEntry {
                id: "sealion#1".to_string(),
                tier: Tier::Tier2,
                provider: ProviderKind::SeaLion,
                chat_url: format!("{}/chat/completions", config.sealion_base_url),
                api_key: key.clone(),
                masked_key: mask_api_key(key),
                source: KeySource::Env,
                label: None,
                model_override: None,
                bulkhead: Arc::new(Semaphore::new(PER_KEY_PERMITS)),
            });
        }
        if let Some(key) = &config.kilo_key {
            push_entry(KeyEntry {
                id: "kilo#1".to_string(),
                tier: Tier::Tier2,
                provider: ProviderKind::Kilo,
                chat_url: format!("{}/chat/completions", config.kilo_base_url),
                api_key: key.clone(),
                masked_key: mask_api_key(key),
                source: KeySource::Env,
                label: None,
                model_override: None,
                bulkhead: Arc::new(Semaphore::new(PER_KEY_PERMITS)),
            });
        }

        // Tier 3: FreeLLMAPI Fallback
        if let Some(key) = &config.freellm_api_key {
            push_entry(KeyEntry {
                id: "freellmapi#1".to_string(),
                tier: Tier::Tier3,
                provider: ProviderKind::FreeLlmApi,
                chat_url: format!("{}/chat/completions", config.freellm_base_url),
                api_key: key.clone(),
                masked_key: mask_api_key(key),
                source: KeySource::Env,
                label: None,
                model_override: None,
                bulkhead: Arc::new(Semaphore::new(PER_KEY_PERMITS)),
            });
        }

        Self {
            tiers: RwLock::new(TierBuckets {
                tier1,
                tier2,
                tier3,
            }),
            planner_keys: RwLock::new(planner_keys),
            health,
            provider_bulkheads,
            rr_counters: [AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0)],
        }
    }

    pub fn add_custom_key(
        &self,
        record: &CustomKeyRecord,
        config: &Config,
    ) -> Result<KeySnapshot, String> {
        if record.provider == "google" {
            let entry = PlannerKeyEntry {
                id: record.id.clone(),
                api_key: record.api_key.clone(),
                masked_key: mask_api_key(&record.api_key),
                source: KeySource::Custom,
                label: record.label.clone(),
                base_url: record
                    .base_url
                    .clone()
                    .unwrap_or_else(|| config.google_base_url.clone()),
            };
            let snap = KeySnapshot {
                id: entry.id.clone(),
                provider: "google".to_string(),
                tier: "planner".to_string(),
                source: "custom".to_string(),
                label: entry.label.clone(),
                masked_key: entry.masked_key.clone(),
                chat_url: format!("{}/models", entry.base_url),
                model_override: None,
                health_state: "healthy".to_string(),
                circuit_state: "closed".to_string(),
                cooldown_remaining_ms: 0,
                total_requests: 0,
                total_failures: 0,
                rate_limit_hits: 0,
                consecutive_failures: 0,
            };
            self.planner_keys.write().unwrap().push(entry);
            return Ok(snap);
        }

        let tier = match record.tier.as_str() {
            "tier1" => Tier::Tier1,
            "tier2" => Tier::Tier2,
            "tier3" => Tier::Tier3,
            other => return Err(format!("invalid tier: {other}")),
        };

        let (provider, chat_url, api_key) = match record.provider.as_str() {
            "groq" => (
                ProviderKind::Groq,
                format!(
                    "{}/chat/completions",
                    record.base_url.as_deref().unwrap_or(&config.groq_base_url)
                ),
                record.api_key.clone(),
            ),
            "cloudflare" => {
                let acct = parse_cloudflare_credential(1, &record.api_key)
                    .ok_or_else(|| "Cloudflare key must be account_id:api_token".to_string())?;
                let base = record
                    .base_url
                    .as_deref()
                    .unwrap_or(&config.cloudflare_base_url);
                (
                    ProviderKind::Cloudflare,
                    acct.chat_completions_url(base),
                    acct.api_token,
                )
            }
            "electronhub" => (
                ProviderKind::ElectronHub,
                format!(
                    "{}/chat/completions",
                    record
                        .base_url
                        .as_deref()
                        .unwrap_or(&config.electronhub_base_url)
                ),
                record.api_key.clone(),
            ),
            "openrouter" => (
                ProviderKind::OpenRouter,
                format!(
                    "{}/chat/completions",
                    record
                        .base_url
                        .as_deref()
                        .unwrap_or(&config.openrouter_base_url)
                ),
                record.api_key.clone(),
            ),
            "siliconflow" => (
                ProviderKind::SiliconFlow,
                format!(
                    "{}/chat/completions",
                    record
                        .base_url
                        .as_deref()
                        .unwrap_or(&config.siliconflow_base_url)
                ),
                record.api_key.clone(),
            ),
            "zhipu" => (
                ProviderKind::Zhipu,
                format!(
                    "{}/chat/completions",
                    record.base_url.as_deref().unwrap_or(&config.zhipu_base_url)
                ),
                record.api_key.clone(),
            ),
            "huggingface" => (
                ProviderKind::HuggingFace,
                format!(
                    "{}/chat/completions",
                    record
                        .base_url
                        .as_deref()
                        .unwrap_or(&config.huggingface_base_url)
                ),
                record.api_key.clone(),
            ),
            "sealion" => (
                ProviderKind::SeaLion,
                format!(
                    "{}/chat/completions",
                    record
                        .base_url
                        .as_deref()
                        .unwrap_or(&config.sealion_base_url)
                ),
                record.api_key.clone(),
            ),
            "kilo" => (
                ProviderKind::Kilo,
                format!(
                    "{}/chat/completions",
                    record.base_url.as_deref().unwrap_or(&config.kilo_base_url)
                ),
                record.api_key.clone(),
            ),
            "freellmapi" => (
                ProviderKind::FreeLlmApi,
                format!(
                    "{}/chat/completions",
                    record
                        .base_url
                        .as_deref()
                        .unwrap_or(&config.freellm_base_url)
                ),
                record.api_key.clone(),
            ),
            "custom" => {
                let base = record
                    .base_url
                    .as_deref()
                    .ok_or_else(|| "base_url is required for custom provider".to_string())?;
                let chat_url = if base.ends_with("/chat/completions") {
                    base.to_string()
                } else {
                    format!("{}/chat/completions", base.trim_end_matches('/'))
                };
                (ProviderKind::Custom, chat_url, record.api_key.clone())
            }
            other => return Err(format!("unsupported provider: {other}")),
        };

        let entry = KeyEntry {
            id: record.id.clone(),
            tier,
            provider,
            chat_url: chat_url.clone(),
            api_key,
            masked_key: mask_api_key(&record.api_key),
            source: KeySource::Custom,
            label: record.label.clone(),
            model_override: record.model.clone(),
            bulkhead: Arc::new(Semaphore::new(PER_KEY_PERMITS)),
        };

        self.health
            .insert(entry.id.clone(), Arc::new(KeyHealth::default()));
        let arc_entry = Arc::new(entry.clone());
        {
            let mut buckets = self.tiers.write().unwrap();
            match tier {
                Tier::Tier1 => buckets.tier1.push(arc_entry),
                Tier::Tier2 => buckets.tier2.push(arc_entry),
                Tier::Tier3 => buckets.tier3.push(arc_entry),
            }
        }

        Ok(KeySnapshot {
            id: entry.id,
            provider: entry.provider.as_str().to_string(),
            tier: tier_label(tier).to_string(),
            source: "custom".to_string(),
            label: entry.label,
            masked_key: entry.masked_key,
            chat_url,
            model_override: entry.model_override,
            health_state: "healthy".to_string(),
            circuit_state: "closed".to_string(),
            cooldown_remaining_ms: 0,
            total_requests: 0,
            total_failures: 0,
            rate_limit_hits: 0,
            consecutive_failures: 0,
        })
    }

    pub fn remove_custom_key(&self, id: &str) -> Result<bool, &'static str> {
        {
            let mut planners = self.planner_keys.write().unwrap();
            if let Some(pos) = planners.iter().position(|k| k.id == id) {
                if planners[pos].source != KeySource::Custom {
                    return Err("cannot delete read-only .env key");
                }
                planners.remove(pos);
                return Ok(true);
            }
        }

        let mut buckets = self.tiers.write().unwrap();
        let TierBuckets {
            tier1,
            tier2,
            tier3,
        } = &mut *buckets;
        for list in [tier1, tier2, tier3] {
            if let Some(pos) = list.iter().position(|e| e.id == id) {
                if list[pos].source != KeySource::Custom {
                    return Err("cannot delete read-only .env key");
                }
                list.remove(pos);
                self.health.remove(id);
                return Ok(true);
            }
        }

        Ok(false)
    }

    pub fn tier_counts(&self) -> (usize, usize, usize) {
        let buckets = self.tiers.read().unwrap();
        (buckets.tier1.len(), buckets.tier2.len(), buckets.tier3.len())
    }

    pub fn planner_count(&self) -> usize {
        self.planner_keys.read().unwrap().len()
    }

    pub fn all_planner_keys(&self) -> Vec<PlannerKeyEntry> {
        self.planner_keys.read().unwrap().clone()
    }

    pub fn total_pool_keys(&self) -> usize {
        let (t1, t2, t3) = self.tier_counts();
        t1 + t2 + t3
    }

    pub fn snapshot_all(&self) -> Vec<KeySnapshot> {
        let now = now_epoch_ms();
        let mut out = Vec::new();

        {
            let planners = self.planner_keys.read().unwrap();
            for p in planners.iter() {
                out.push(KeySnapshot {
                    id: p.id.clone(),
                    provider: "google".to_string(),
                    tier: "planner".to_string(),
                    source: p.source.as_str().to_string(),
                    label: p.label.clone(),
                    masked_key: p.masked_key.clone(),
                    chat_url: format!("{}/models", p.base_url),
                    model_override: None,
                    health_state: "healthy".to_string(),
                    circuit_state: "closed".to_string(),
                    cooldown_remaining_ms: 0,
                    total_requests: 0,
                    total_failures: 0,
                    rate_limit_hits: 0,
                    consecutive_failures: 0,
                });
            }
        }

        let entries: Vec<Arc<KeyEntry>> = {
            let buckets = self.tiers.read().unwrap();
            buckets
                .tier1
                .iter()
                .chain(buckets.tier2.iter())
                .chain(buckets.tier3.iter())
                .cloned()
                .collect()
        };

        for entry in entries {
            let health = self.health.get(&entry.id).map(|h| h.value().clone());
            let (
                health_state,
                circuit_state,
                cooldown_remaining_ms,
                total_requests,
                total_failures,
                rate_limit_hits,
                consecutive_failures,
            ) = if let Some(h) = health {
                let cs = match h.circuit_state() {
                    CircuitState::Closed => "closed",
                    CircuitState::Open => "open",
                    CircuitState::HalfOpen => "half_open",
                };
                (
                    h.health_label(now).to_string(),
                    cs.to_string(),
                    h.cooldown_remaining_ms(now),
                    h.total_requests(),
                    h.total_failures(),
                    h.rate_limit_hits(),
                    h.consecutive_failures(),
                )
            } else {
                (
                    "healthy".to_string(),
                    "closed".to_string(),
                    0,
                    0,
                    0,
                    0,
                    0,
                )
            };

            out.push(KeySnapshot {
                id: entry.id.clone(),
                provider: entry.provider.as_str().to_string(),
                tier: tier_label(entry.tier).to_string(),
                source: entry.source.as_str().to_string(),
                label: entry.label.clone(),
                masked_key: entry.masked_key.clone(),
                chat_url: entry.chat_url.clone(),
                model_override: entry.model_override.clone(),
                health_state,
                circuit_state,
                cooldown_remaining_ms,
                total_requests,
                total_failures,
                rate_limit_hits,
                consecutive_failures,
            });
        }

        out
    }

    pub fn get_entry_by_id(&self, id: &str) -> Option<Arc<KeyEntry>> {
        let buckets = self.tiers.read().unwrap();
        buckets
            .tier1
            .iter()
            .chain(buckets.tier2.iter())
            .chain(buckets.tier3.iter())
            .find(|e| e.id == id)
            .cloned()
    }

    pub fn get_planner_by_id(&self, id: &str) -> Option<PlannerKeyEntry> {
        self.planner_keys
            .read()
            .unwrap()
            .iter()
            .find(|p| p.id == id)
            .cloned()
    }

    pub fn all_entries_for_probe(&self) -> (Vec<PlannerKeyEntry>, Vec<Arc<KeyEntry>>) {
        let planners = self.planner_keys.read().unwrap().clone();
        let buckets = self.tiers.read().unwrap();
        let entries = buckets
            .tier1
            .iter()
            .chain(buckets.tier2.iter())
            .chain(buckets.tier3.iter())
            .cloned()
            .collect();
        (planners, entries)
    }

    pub fn acquire_next_in_tier(
        &self,
        tier: Tier,
        tried_ids: &[String],
    ) -> Option<AcquiredKey> {
        let entries: Vec<Arc<KeyEntry>> = {
            let buckets = self.tiers.read().unwrap();
            match tier {
                Tier::Tier1 => buckets.tier1.clone(),
                Tier::Tier2 => buckets.tier2.clone(),
                Tier::Tier3 => buckets.tier3.clone(),
            }
        };
        let len = entries.len();
        if len == 0 {
            return None;
        }

        let start = self.rr_counters[tier as usize].fetch_add(1, Ordering::Relaxed) % len;
        let now = now_epoch_ms();

        for offset in 0..len {
            let entry = &entries[(start + offset) % len];
            if tried_ids.contains(&entry.id) {
                continue;
            }
            let Some(health_ref) = self.health.get(&entry.id) else {
                continue;
            };
            let health = health_ref.value().clone();
            drop(health_ref);

            let Ok(key_permit) = entry.bulkhead.clone().try_acquire_owned() else {
                continue;
            };

            let Some(provider_sem_ref) = self.provider_bulkheads.get(&entry.provider) else {
                continue;
            };
            let provider_sem = provider_sem_ref.value().clone();
            drop(provider_sem_ref);

            let Ok(provider_permit) = provider_sem.try_acquire_owned() else {
                continue;
            };

            if !health.try_acquire_slot(now) {
                continue;
            }

            return Some(AcquiredKey {
                entry: entry.clone(),
                health,
                key_permit: Some(key_permit),
                provider_permit: Some(provider_permit),
                settled: false,
            });
        }

        None
    }

    #[cfg(test)]
    pub fn health_of(&self, id: &str) -> Option<Arc<KeyHealth>> {
        self.health.get(id).map(|r| r.value().clone())
    }
}

fn tier_label(tier: Tier) -> &'static str {
    match tier {
        Tier::Tier1 => "tier1",
        Tier::Tier2 => "tier2",
        Tier::Tier3 => "tier3",
    }
}

pub fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_config() -> Config {
        let mut cfg = Config {
            listen_addr: "127.0.0.1:0".to_string(),
            groq_base_url: "https://api.groq.com/openai/v1".to_string(),
            cloudflare_base_url: "https://api.cloudflare.com/client/v4/accounts".to_string(),
            electronhub_base_url: "https://api.electronhub.ai/v1".to_string(),
            openrouter_base_url: "https://openrouter.ai/api/v1".to_string(),
            siliconflow_base_url: "https://api.siliconflow.com/v1".to_string(),
            zhipu_base_url: "https://api.z.ai/api/paas/v4".to_string(),
            huggingface_base_url: "https://router.huggingface.co/v1".to_string(),
            sealion_base_url: "https://api.sea-lion.ai/v1".to_string(),
            kilo_base_url: "https://api.kilo.ai/api/openrouter".to_string(),
            freellm_base_url: "https://llm.delowarsir.io/v1".to_string(),
            google_base_url: "https://generativelanguage.googleapis.com/v1beta".to_string(),
            redis_url: None,
            cache_ttl_secs: 300,
            cache_max_entries: 1000,
            rate_limit_rps: 60,
            rate_limit_burst: 120,
            admin_token: None,
            data_dir: std::path::PathBuf::from("data"),
            groq_keys: vec!["g1".to_string(), "g2".to_string()],
            google_keys: vec!["goog1".to_string()],
            cloudflare_keys: vec!["acct12345678:cftoken123456".to_string()],
            electronhub_keys: vec!["eh1".to_string()],
            openrouter_key: Some("or1".to_string()),
            siliconflow_key: Some("sf1".to_string()),
            zhipu_key: Some("zp1".to_string()),
            huggingface_key: Some("hf1".to_string()),
            sealion_key: Some("sl1".to_string()),
            kilo_key: Some("kl1".to_string()),
            freellm_api_key: Some("fl1".to_string()),
            all_secrets: vec![],
        };
        cfg.all_secrets = vec!["g1".to_string()];
        cfg
    }

    #[test]
    fn builds_tiers_and_rotates_with_cooldown_and_circuit_breaker() {
        let pool = ProviderPool::from_config(&test_config());
        assert_eq!(pool.tier_counts(), (4, 6, 1));
        assert_eq!(pool.total_pool_keys(), 11);

        // Cooldown groq#1 -> should skip it
        let g1_health = pool.health_of("groq#1").unwrap();
        g1_health.record_failure(now_epoch_ms(), 10_000);

        let mut acquired_ids = Vec::new();
        let mut tried = Vec::new();
        while let Some(k) = pool.acquire_next_in_tier(Tier::Tier1, &tried) {
            acquired_ids.push(k.entry.id.clone());
            tried.push(k.entry.id.clone());
        }
        assert!(!acquired_ids.contains(&"groq#1".to_string()));
        assert_eq!(acquired_ids.len(), 3);
    }

    #[test]
    fn circuit_breaker_opens_half_opens_and_closes() {
        let h = KeyHealth::default();
        let t0 = 1_000_000u64;
        assert_eq!(h.circuit_state(), CircuitState::Closed);

        h.record_failure(t0, 0);
        h.record_failure(t0 + 1, 0);
        assert_eq!(h.circuit_state(), CircuitState::Closed);

        // 3rd failure opens circuit
        h.record_failure(t0 + 2, 0);
        assert_eq!(h.circuit_state(), CircuitState::Open);
        assert!(!h.try_acquire_slot(t0 + 100));

        // After CIRCUIT_OPEN_MS, transitions to HalfOpen and allows 1 probe
        let t_after = t0 + 2 + CIRCUIT_OPEN_MS;
        assert!(h.try_acquire_slot(t_after));
        assert_eq!(h.circuit_state(), CircuitState::HalfOpen);
        // Second concurrent probe is rejected while first is in flight
        assert!(!h.try_acquire_slot(t_after));

        // Success closes circuit
        h.record_success();
        assert_eq!(h.circuit_state(), CircuitState::Closed);
        assert!(h.try_acquire_slot(t_after + 1));
    }

    #[test]
    fn half_open_does_not_wedge_when_bulkhead_full_or_neutral_drop() {
        let mut cfg = test_config();
        cfg.groq_keys = vec!["g1".to_string()];
        cfg.cloudflare_keys.clear();
        cfg.electronhub_keys.clear();
        let pool = ProviderPool::from_config(&cfg);

        // Open the circuit on groq#1
        let h = pool.health_of("groq#1").unwrap();
        let past = now_epoch_ms().saturating_sub(CIRCUIT_OPEN_MS + 100);
        h.record_failure(past, 0);
        h.record_failure(past + 1, 0);
        h.record_failure(past + 2, 0);
        assert_eq!(h.circuit_state(), CircuitState::Open);

        // Exhaust key bulkhead permits before acquiring
        let entry_permits = {
            let buckets = pool.tiers.read().unwrap();
            buckets.tier1[0]
                .bulkhead
                .clone()
                .try_acquire_many_owned(PER_KEY_PERMITS as u32)
                .unwrap()
        };

        // Acquisition fails due to full bulkhead, must NOT wedge key in HalfOpen
        assert!(pool.acquire_next_in_tier(Tier::Tier1, &[]).is_none());
        assert_eq!(h.circuit_state(), CircuitState::Open);

        drop(entry_permits);

        // Now permit is available -> acquires HalfOpen probe, then neutral drop un-wedges it
        let acquired = pool.acquire_next_in_tier(Tier::Tier1, &[]).unwrap();
        assert_eq!(h.circuit_state(), CircuitState::HalfOpen);
        drop(acquired);

        assert_eq!(h.circuit_state(), CircuitState::Closed);
        assert!(pool.acquire_next_in_tier(Tier::Tier1, &[]).is_some());
    }
}
