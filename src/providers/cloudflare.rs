use std::fmt;

#[derive(Clone)]
pub struct CloudflareAccount {
    pub slot: usize,
    pub account_id: String,
    pub api_token: String,
    pub account_hint: String,
}

impl fmt::Debug for CloudflareAccount {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CloudflareAccount")
            .field("slot", &self.slot)
            .field("account_hint", &self.account_hint)
            .finish()
    }
}

impl CloudflareAccount {
    pub fn chat_completions_url(&self, base_url: &str) -> String {
        format!(
            "{}/{}/ai/v1/chat/completions",
            base_url.trim_end_matches('/'),
            self.account_id
        )
    }
}

pub fn parse_cloudflare_credential(slot: usize, raw: &str) -> Option<CloudflareAccount> {
    let trimmed = raw.trim();
    let (acct, tok) = trimmed.split_once(':')?;
    let account_id = acct.trim();
    let api_token = tok.trim();

    if account_id.is_empty() || api_token.is_empty() || account_id == api_token {
        return None;
    }

    let account_hint = mask_hint(account_id);
    Some(CloudflareAccount {
        slot,
        account_id: account_id.to_string(),
        api_token: api_token.to_string(),
        account_hint,
    })
}

pub fn map_cloudflare_model(requested: &str) -> String {
    match requested {
        "kilorouter-fast" => "@cf/meta/llama-3.1-8b-instruct-fast".to_string(),
        "kilorouter-tier-small" => "@cf/meta/llama-3.1-8b-instruct".to_string(),
        "kilorouter-tier-medium"
        | "kilorouter-tier-heavy"
        | "kilorouter-auto"
        | "kilorouter-pro" => "@cf/meta/llama-3.3-70b-instruct-fp8-fast".to_string(),
        other if other.starts_with("@cf/") => other.to_string(),
        _ => "@cf/meta/llama-3.3-70b-instruct-fp8-fast".to_string(),
    }
}

fn mask_hint(val: &str) -> String {
    let chars: Vec<char> = val.chars().collect();
    if chars.len() <= 8 {
        return "****".to_string();
    }
    let head: String = chars[..4].iter().collect();
    let tail: String = chars[chars.len() - 4..].iter().collect();
    format!("{head}..{tail}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_valid_and_rejects_malformed_cloudflare_keys() {
        let valid = parse_cloudflare_credential(1, "acct1234567890:tok_abcdef987654").unwrap();
        assert_eq!(valid.account_id, "acct1234567890");
        assert_eq!(valid.api_token, "tok_abcdef987654");
        assert_eq!(valid.account_hint, "acct..7890");
        assert_eq!(
            valid.chat_completions_url("https://api.cloudflare.com/client/v4/accounts"),
            "https://api.cloudflare.com/client/v4/accounts/acct1234567890/ai/v1/chat/completions"
        );
        assert!(!format!("{valid:?}").contains("tok_abcdef987654"));

        // Reject account_id == api_token or missing colon
        assert!(parse_cloudflare_credential(2, "sameval:sameval").is_none());
        assert!(parse_cloudflare_credential(3, "no_colon_here").is_none());
        assert!(parse_cloudflare_credential(4, ":empty_acct").is_none());
    }
}
