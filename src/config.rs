use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};

const ENV_FILES: [&str; 3] = [".env", "Freellmapikey.env", "FreellmProvidorakkleys.env"];

#[derive(Clone)]
pub struct Config {
    pub listen_addr: String,
    pub groq_base_url: String,
    pub cloudflare_base_url: String,
    pub electronhub_base_url: String,
    pub openrouter_base_url: String,
    pub siliconflow_base_url: String,
    pub zhipu_base_url: String,
    pub huggingface_base_url: String,
    pub sealion_base_url: String,
    pub kilo_base_url: String,
    pub freellm_base_url: String,
    pub google_base_url: String,
    pub redis_url: Option<String>,
    pub cache_ttl_secs: u64,
    pub cache_max_entries: u64,
    pub rate_limit_rps: u64,
    pub rate_limit_burst: u64,
    pub admin_token: Option<String>,
    pub data_dir: PathBuf,
    pub groq_keys: Vec<String>,
    pub google_keys: Vec<String>,
    pub cloudflare_keys: Vec<String>,
    pub electronhub_keys: Vec<String>,
    pub openrouter_key: Option<String>,
    pub siliconflow_key: Option<String>,
    pub zhipu_key: Option<String>,
    pub huggingface_key: Option<String>,
    pub sealion_key: Option<String>,
    pub kilo_key: Option<String>,
    pub freellm_api_key: Option<String>,
    pub all_secrets: Vec<String>,
}

impl fmt::Debug for Config {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Config")
            .field("listen_addr", &self.listen_addr)
            .field("groq_base_url", &self.groq_base_url)
            .field("cloudflare_base_url", &self.cloudflare_base_url)
            .field("electronhub_base_url", &self.electronhub_base_url)
            .field("openrouter_base_url", &self.openrouter_base_url)
            .field("siliconflow_base_url", &self.siliconflow_base_url)
            .field("zhipu_base_url", &self.zhipu_base_url)
            .field("huggingface_base_url", &self.huggingface_base_url)
            .field("sealion_base_url", &self.sealion_base_url)
            .field("kilo_base_url", &self.kilo_base_url)
            .field("freellm_base_url", &self.freellm_base_url)
            .field("redis_configured", &self.redis_url.is_some())
            .field("cache_ttl_secs", &self.cache_ttl_secs)
            .field("rate_limit_rps", &self.rate_limit_rps)
            .field("rate_limit_burst", &self.rate_limit_burst)
            .field("admin_token_configured", &self.admin_token.is_some())
            .field("data_dir", &self.data_dir)
            .field("groq_keys_count", &self.groq_keys.len())
            .field("google_keys_count", &self.google_keys.len())
            .field("cloudflare_keys_count", &self.cloudflare_keys.len())
            .field("electronhub_keys_count", &self.electronhub_keys.len())
            .field("openrouter_key_present", &self.openrouter_key.is_some())
            .field("siliconflow_key_present", &self.siliconflow_key.is_some())
            .field("zhipu_key_present", &self.zhipu_key.is_some())
            .field("huggingface_key_present", &self.huggingface_key.is_some())
            .field("sealion_key_present", &self.sealion_key.is_some())
            .field("kilo_key_present", &self.kilo_key.is_some())
            .field("freellm_api_key_present", &self.freellm_api_key.is_some())
            .field("total_secrets_count", &self.all_secrets.len())
            .finish()
    }
}

impl Config {
    pub fn load() -> Self {
        Self::load_from_dir(Path::new("."))
    }

    pub fn load_from_dir(dir: &Path) -> Self {
        let mut vars: BTreeMap<String, String> = BTreeMap::new();

        for file_name in ENV_FILES {
            let path = dir.join(file_name);
            if !path.exists() {
                tracing::debug!(file = %path.display(), "env file not found; skipping");
                continue;
            }
            match dotenvy::from_path_iter(&path) {
                Ok(iter) => {
                    let mut file_count = 0usize;
                    for item in iter {
                        match item {
                            Ok((k, v)) => {
                                let v_trimmed = v.trim().to_string();
                                if !v_trimmed.is_empty() {
                                    vars.insert(k, v_trimmed);
                                    file_count += 1;
                                }
                            }
                            Err(err) => {
                                tracing::warn!(file = %path.display(), error = %err, "skipping malformed line in env file");
                            }
                        }
                    }
                    tracing::info!(file = %file_name, entries = file_count, "loaded env file");
                }
                Err(err) => {
                    tracing::warn!(file = %path.display(), error = %err, "failed to open env file");
                }
            }
        }

        // Allow process environment variables to override loaded file entries.
        for key in [
            "KILOROUTER_ADDR",
            "GROQ_BASE_URL",
            "CLOUDFLARE_BASE_URL",
            "ELECTRONHUB_BASE_URL",
            "OPENROUTER_BASE_URL",
            "SILICONFLOW_BASE_URL",
            "ZHIPU_BASE_URL",
            "HUGGINGFACE_BASE_URL",
            "SEALION_BASE_URL",
            "KILO_BASE_URL",
            "FREELLMAPI_BASE_URL",
            "GOOGLE_BASE_URL",
            "REDIS_URL",
            "KILOROUTER_CACHE_TTL_SECS",
            "KILOROUTER_CACHE_MAX_ENTRIES",
            "KILOROUTER_RATE_LIMIT_RPS",
            "KILOROUTER_RATE_LIMIT_BURST",
            "KILOROUTER_ADMIN_TOKEN",
            "KILOROUTER_DATA_DIR",
            "FREELLMAPIKEY",
        ] {
            if let Ok(val) = std::env::var(key) {
                let trimmed = val.trim().to_string();
                vars.insert(key.to_string(), trimmed);
            }
        }

        let get_url = |key: &str, default: &str| -> String {
            vars.get(key)
                .filter(|s| !s.is_empty())
                .cloned()
                .unwrap_or_else(|| default.to_string())
                .trim_end_matches('/')
                .to_string()
        };

        let listen_addr = vars
            .get("KILOROUTER_ADDR")
            .filter(|s| !s.is_empty())
            .cloned()
            .unwrap_or_else(|| "127.0.0.1:8080".to_string());
        let groq_base_url = get_url("GROQ_BASE_URL", "https://api.groq.com/openai/v1");
        let cloudflare_base_url = get_url(
            "CLOUDFLARE_BASE_URL",
            "https://api.cloudflare.com/client/v4/accounts",
        );
        let electronhub_base_url =
            get_url("ELECTRONHUB_BASE_URL", "https://api.electronhub.ai/v1");
        let openrouter_base_url =
            get_url("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1");
        let siliconflow_base_url =
            get_url("SILICONFLOW_BASE_URL", "https://api.siliconflow.com/v1");
        let zhipu_base_url = get_url("ZHIPU_BASE_URL", "https://api.z.ai/api/paas/v4");
        let huggingface_base_url =
            get_url("HUGGINGFACE_BASE_URL", "https://router.huggingface.co/v1");
        let sealion_base_url = get_url("SEALION_BASE_URL", "https://api.sea-lion.ai/v1");
        let kilo_base_url = get_url("KILO_BASE_URL", "https://api.kilo.ai/api/openrouter");
        let freellm_base_url = get_url("FREELLMAPI_BASE_URL", "https://llm.delowarsir.io/v1");
        let google_base_url = get_url(
            "GOOGLE_BASE_URL",
            "https://generativelanguage.googleapis.com/v1beta",
        );

        let redis_url = match vars.get("REDIS_URL").map(|s| s.trim()) {
            Some("") | Some("none") | Some("disabled") => None,
            Some(url) => Some(url.to_string()),
            None => Some("redis://127.0.0.1:6379".to_string()),
        };

        let cache_ttl_secs = vars
            .get("KILOROUTER_CACHE_TTL_SECS")
            .and_then(|s| s.parse::<u64>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(300);
        let cache_max_entries = vars
            .get("KILOROUTER_CACHE_MAX_ENTRIES")
            .and_then(|s| s.parse::<u64>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(10_000);
        let rate_limit_rps = vars
            .get("KILOROUTER_RATE_LIMIT_RPS")
            .and_then(|s| s.parse::<u64>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(60);
        let rate_limit_burst = vars
            .get("KILOROUTER_RATE_LIMIT_BURST")
            .and_then(|s| s.parse::<u64>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(120);
        let admin_token = vars
            .get("KILOROUTER_ADMIN_TOKEN")
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let data_dir = vars
            .get("KILOROUTER_DATA_DIR")
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("data"));

        let groq_keys = collect_prefixed_keys(&vars, "GROQ_KEY");
        let google_keys = collect_prefixed_keys(&vars, "GOOGLE_KEY");
        let cloudflare_keys = collect_prefixed_keys(&vars, "CLOUDFLARE_KEY");
        let electronhub_keys = collect_prefixed_keys(&vars, "ELECTRONHUB_KEY");

        let openrouter_key = vars.get("OPENROUTER_KEY").cloned();
        let siliconflow_key = vars.get("SILICONFLOW_KEY").cloned();
        let zhipu_key = vars.get("ZHIPU_KEY").cloned();
        let huggingface_key = vars.get("HUGGINGFACE_KEY").cloned();
        let sealion_key = vars.get("SEALION_KEY").cloned();
        let kilo_key = vars.get("KILO_KEY").cloned();
        let freellm_api_key = vars.get("FREELLMAPIKEY").cloned();

        let mut all_secrets = Vec::new();
        all_secrets.extend(groq_keys.iter().cloned());
        all_secrets.extend(google_keys.iter().cloned());
        all_secrets.extend(cloudflare_keys.iter().cloned());
        all_secrets.extend(electronhub_keys.iter().cloned());
        for opt in [
            &openrouter_key,
            &siliconflow_key,
            &zhipu_key,
            &huggingface_key,
            &sealion_key,
            &kilo_key,
            &freellm_api_key,
            &admin_token,
        ]
        .into_iter()
        .flatten()
        {
            all_secrets.push(opt.clone());
        }

        Self {
            listen_addr,
            groq_base_url,
            cloudflare_base_url,
            electronhub_base_url,
            openrouter_base_url,
            siliconflow_base_url,
            zhipu_base_url,
            huggingface_base_url,
            sealion_base_url,
            kilo_base_url,
            freellm_base_url,
            google_base_url,
            redis_url,
            cache_ttl_secs,
            cache_max_entries,
            rate_limit_rps,
            rate_limit_burst,
            admin_token,
            data_dir,
            groq_keys,
            google_keys,
            cloudflare_keys,
            electronhub_keys,
            openrouter_key,
            siliconflow_key,
            zhipu_key,
            huggingface_key,
            sealion_key,
            kilo_key,
            freellm_api_key,
            all_secrets,
        }
    }

    pub fn total_llm_keys(&self) -> usize {
        self.groq_keys.len()
            + self.google_keys.len()
            + self.cloudflare_keys.len()
            + self.electronhub_keys.len()
            + usize::from(self.openrouter_key.is_some())
            + usize::from(self.siliconflow_key.is_some())
            + usize::from(self.zhipu_key.is_some())
            + usize::from(self.huggingface_key.is_some())
            + usize::from(self.sealion_key.is_some())
            + usize::from(self.kilo_key.is_some())
            + usize::from(self.freellm_api_key.is_some())
    }
}

fn collect_prefixed_keys(vars: &BTreeMap<String, String>, base_name: &str) -> Vec<String> {
    let mut indexed: Vec<(usize, String)> = Vec::new();
    let numbered_prefix = format!("{base_name}_");

    for (k, v) in vars {
        if k == base_name {
            indexed.push((1, v.clone()));
        } else if let Some(suffix) = k.strip_prefix(&numbered_prefix) {
            if let Ok(num) = suffix.parse::<usize>() {
                indexed.push((num, v.clone()));
            }
        }
    }

    indexed.sort_by_key(|(idx, _)| *idx);
    indexed.into_iter().map(|(_, v)| v).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir(name: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("kilorouter_cfg_{name}_{nanos}"));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn loads_and_sorts_provider_keys_without_exposing_in_debug() {
        let dir = temp_dir("sort");
        fs::write(
            dir.join(".env"),
            "GOOGLE_KEY=goog_1_secret\nGOOGLE_KEY_2=goog_2_secret\n",
        )
        .unwrap();
        fs::write(
            dir.join("Freellmapikey.env"),
            "# OpenAI base URL=https://llm.delowarsir.io/v1\nFREELLMAPIKEY=freellm_secret_xyz\n",
        )
        .unwrap();
        fs::write(
            dir.join("FreellmProvidorakkleys.env"),
            "GROQ_KEY_10=groq_10_secret\nGROQ_KEY=groq_1_secret\nGROQ_KEY_2=groq_2_secret\nOPENROUTER_KEY=or_secret\n",
        )
        .unwrap();

        let cfg = Config::load_from_dir(&dir);
        assert_eq!(
            cfg.groq_keys,
            vec!["groq_1_secret", "groq_2_secret", "groq_10_secret"]
        );
        assert_eq!(cfg.google_keys, vec!["goog_1_secret", "goog_2_secret"]);
        assert_eq!(cfg.freellm_api_key.as_deref(), Some("freellm_secret_xyz"));
        assert_eq!(cfg.openrouter_key.as_deref(), Some("or_secret"));
        assert_eq!(cfg.total_llm_keys(), 7);

        let dbg = format!("{cfg:?}");
        assert!(!dbg.contains("groq_1_secret"));
        assert!(!dbg.contains("freellm_secret_xyz"));
        assert!(dbg.contains("groq_keys_count: 3"));

        let _ = fs::remove_dir_all(&dir);
    }
}
