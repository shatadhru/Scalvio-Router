use crate::providers::cloudflare::parse_cloudflare_credential;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

const CUSTOM_KEYS_FILE: &str = "custom_keys.json";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CustomKeyRecord {
    pub id: String,
    pub provider: String,
    pub api_key: String,
    pub tier: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    pub created_at_ms: u64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct AddCustomKeyRequest {
    pub provider: String,
    pub api_key: String,
    #[serde(default)]
    pub tier: Option<String>,
    #[serde(default)]
    pub base_url: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub label: Option<String>,
}

pub fn custom_keys_path(data_dir: &Path) -> PathBuf {
    data_dir.join(CUSTOM_KEYS_FILE)
}

pub fn load_custom_keys(data_dir: &Path) -> Vec<CustomKeyRecord> {
    let path = custom_keys_path(data_dir);
    if !path.exists() {
        return Vec::new();
    }
    match fs::read_to_string(&path) {
        Ok(contents) => match serde_json::from_str::<Vec<CustomKeyRecord>>(&contents) {
            Ok(records) => {
                tracing::info!(file = %path.display(), count = records.len(), "loaded custom keys");
                records
            }
            Err(err) => {
                tracing::warn!(file = %path.display(), error = %err, "failed to parse custom_keys.json; starting empty");
                Vec::new()
            }
        },
        Err(err) => {
            tracing::warn!(file = %path.display(), error = %err, "failed to read custom_keys.json; starting empty");
            Vec::new()
        }
    }
}

pub fn save_custom_keys(data_dir: &Path, records: &[CustomKeyRecord]) -> Result<(), String> {
    fs::create_dir_all(data_dir)
        .map_err(|e| format!("failed to create data dir {}: {e}", data_dir.display()))?;
    let path = custom_keys_path(data_dir);
    let tmp_path = data_dir.join("custom_keys.json.tmp");
    let json = serde_json::to_string_pretty(records)
        .map_err(|e| format!("failed to serialize custom keys: {e}"))?;
    fs::write(&tmp_path, json)
        .map_err(|e| format!("failed to write temp custom keys file: {e}"))?;
    fs::rename(&tmp_path, &path).map_err(|e| format!("failed to persist custom_keys.json: {e}"))?;
    Ok(())
}

pub fn default_tier_for_provider(provider: &str) -> &'static str {
    match provider {
        "groq" | "cloudflare" | "electronhub" | "custom" => "tier1",
        "openrouter" | "siliconflow" | "zhipu" | "huggingface" | "sealion" | "kilo" => "tier2",
        "freellmapi" => "tier3",
        "google" => "planner",
        _ => "tier1",
    }
}

pub fn validate_and_build_record(
    req: AddCustomKeyRequest,
    created_at_ms: u64,
    seq: usize,
) -> Result<CustomKeyRecord, String> {
    let provider = req.provider.trim().to_ascii_lowercase();
    let valid_providers = [
        "groq",
        "google",
        "cloudflare",
        "electronhub",
        "openrouter",
        "siliconflow",
        "zhipu",
        "huggingface",
        "sealion",
        "kilo",
        "freellmapi",
        "custom",
    ];
    if !valid_providers.contains(&provider.as_str()) {
        return Err(format!("Unsupported provider: {provider}"));
    }

    let api_key = req.api_key.trim().to_string();
    if api_key.is_empty() {
        return Err("API key must not be empty".to_string());
    }

    if provider == "cloudflare" && parse_cloudflare_credential(seq, &api_key).is_none() {
        return Err("Cloudflare key must be formatted as account_id:api_token".to_string());
    }

    let base_url = req
        .base_url
        .map(|s| s.trim().trim_end_matches('/').to_string())
        .filter(|s| !s.is_empty());

    let model = req
        .model
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    if provider == "custom" {
        let Some(ref url) = base_url else {
            return Err("base_url is required for custom OpenAI-compatible providers".to_string());
        };
        if !(url.starts_with("http://") || url.starts_with("https://")) {
            return Err("base_url must start with http:// or https://".to_string());
        }
        if model.is_none() {
            return Err("model is required for custom OpenAI-compatible providers".to_string());
        }
    }

    let tier = match req
        .tier
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(t) => {
            let tl = t.to_ascii_lowercase();
            if provider == "google" {
                "planner".to_string()
            } else if matches!(tl.as_str(), "tier1" | "tier2" | "tier3") {
                tl
            } else {
                return Err(format!("Invalid tier '{t}'; expected tier1, tier2, or tier3"));
            }
        }
        None => default_tier_for_provider(&provider).to_string(),
    };

    let label = req
        .label
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    let id = format!("{provider}-custom-{created_at_ms}-{seq}");

    Ok(CustomKeyRecord {
        id,
        provider,
        api_key,
        tier,
        base_url,
        model,
        label,
        created_at_ms,
    })
}

pub fn mask_api_key(raw: &str) -> String {
    let trimmed = raw.trim();
    if let Some((acct, token)) = trimmed.split_once(':') {
        let masked_acct = mask_single(acct.trim());
        let masked_tok = mask_single(token.trim());
        return format!("{masked_acct}:{masked_tok}");
    }
    mask_single(trimmed)
}

fn mask_single(s: &str) -> String {
    let chars: Vec<char> = s.chars().collect();
    if chars.len() <= 8 {
        return "***".to_string();
    }
    let prefix: String = chars.iter().take(4).collect();
    let suffix: String = chars[chars.len() - 4..].iter().collect();
    format!("{prefix}...{suffix}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir(name: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("kilorouter_ck_{name}_{nanos}"));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn masks_keys_without_exposing_raw_secrets() {
        assert_eq!(mask_api_key("gsk_1234567890abcdef"), "gsk_...cdef");
        assert_eq!(mask_api_key("short"), "***");
        assert_eq!(
            mask_api_key("acct12345678:cftoken98765432"),
            "acct...5678:cfto...5432"
        );
    }

    #[test]
    fn persists_and_reloads_custom_keys() {
        let dir = temp_dir("persist");
        let rec = validate_and_build_record(
            AddCustomKeyRequest {
                provider: "custom".to_string(),
                api_key: "sk-custom-secret-12345".to_string(),
                tier: Some("tier1".to_string()),
                base_url: Some("https://api.example.com/v1/".to_string()),
                model: Some("llama-3.3-70b".to_string()),
                label: Some("My VPS LLM".to_string()),
            },
            1735689600000,
            1,
        )
        .unwrap();

        assert_eq!(rec.base_url.as_deref(), Some("https://api.example.com/v1"));
        save_custom_keys(&dir, std::slice::from_ref(&rec)).unwrap();

        let loaded = load_custom_keys(&dir);
        assert_eq!(loaded, vec![rec]);

        let _ = fs::remove_dir_all(&dir);
    }
}
