use regex::{Regex, RegexSet};
use serde_json::Value;
use std::borrow::Cow;
use std::collections::HashSet;
use std::fmt;

const MIN_SECRET_LEN: usize = 8;
const REDACTED_MARKER: &str = "[REDACTED]";

pub struct SecretRedactor {
    set: RegexSet,
    patterns: Vec<Regex>,
}

impl fmt::Debug for SecretRedactor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SecretRedactor")
            .field("pattern_count", &self.patterns.len())
            .finish()
    }
}

impl SecretRedactor {
    pub fn new<I, S>(secrets: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let mut unique = HashSet::new();
        let mut raw_secrets: Vec<String> = Vec::new();

        for secret in secrets {
            let trimmed = secret.as_ref().trim();
            if trimmed.len() >= MIN_SECRET_LEN && unique.insert(trimmed.to_string()) {
                raw_secrets.push(trimmed.to_string());
            }
            // If a secret is formatted as `account_id:api_token`, also guard the token portion.
            if let Some((_, token)) = trimmed.split_once(':') {
                let token = token.trim();
                if token.len() >= MIN_SECRET_LEN && unique.insert(token.to_string()) {
                    raw_secrets.push(token.to_string());
                }
            }
        }

        // Sort longest-first so full `acct:token` matches before `token` alone.
        raw_secrets.sort_by_key(|a| std::cmp::Reverse(a.len()));

        let escaped: Vec<String> = raw_secrets.iter().map(|s| regex::escape(s)).collect();
        let set = RegexSet::new(&escaped).unwrap_or_else(|_| RegexSet::empty());
        let patterns = escaped
            .iter()
            .filter_map(|pat| Regex::new(pat).ok())
            .collect();

        Self { set, patterns }
    }

    pub fn pattern_count(&self) -> usize {
        self.patterns.len()
    }

    pub fn redact_str<'a>(&self, input: &'a str) -> Cow<'a, str> {
        if self.patterns.is_empty() || input.is_empty() || !self.set.is_match(input) {
            return Cow::Borrowed(input);
        }

        let matches = self.set.matches(input);
        let mut out = input.to_string();
        for idx in matches.iter() {
            if let Some(re) = self.patterns.get(idx) {
                if re.is_match(&out) {
                    out = re.replace_all(&out, REDACTED_MARKER).into_owned();
                }
            }
        }
        Cow::Owned(out)
    }

    pub fn redact_json(&self, value: &mut Value) {
        if self.patterns.is_empty() {
            return;
        }
        match value {
            Value::String(s) => {
                if let Cow::Owned(redacted) = self.redact_str(s) {
                    *s = redacted;
                }
            }
            Value::Array(arr) => {
                for item in arr.iter_mut() {
                    self.redact_json(item);
                }
            }
            Value::Object(map) => {
                for val in map.values_mut() {
                    self.redact_json(val);
                }
            }
            Value::Null | Value::Bool(_) | Value::Number(_) => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn redacts_exact_and_composite_secrets() {
        let redactor = SecretRedactor::new([
            "gsk_test_secret_123456",
            "acct123456:cf_token_abcdef987",
            "short", // ignored because < MIN_SECRET_LEN
        ]);

        assert_eq!(
            redactor.redact_str("Authorization: Bearer gsk_test_secret_123456"),
            "Authorization: Bearer [REDACTED]"
        );
        assert_eq!(
            redactor.redact_str("cf token is cf_token_abcdef987 here"),
            "cf token is [REDACTED] here"
        );
        assert_eq!(
            redactor.redact_str("full is acct123456:cf_token_abcdef987"),
            "full is [REDACTED]"
        );
        // Short secret is not redacted
        assert_eq!(redactor.redact_str("short string"), "short string");
    }

    #[test]
    fn fast_path_borrows_when_clean() {
        let redactor = SecretRedactor::new(["sk-super-secret-key-999"]);
        let clean = "hello world without secrets";
        let res = redactor.redact_str(clean);
        assert!(matches!(res, Cow::Borrowed(_)));
    }

    #[test]
    fn handles_regex_metacharacters_safely() {
        let redactor = SecretRedactor::new(["key+with*special?chars[0].$"]);
        let text = "leaked key+with*special?chars[0].$ in prompt";
        assert_eq!(redactor.redact_str(text), "leaked [REDACTED] in prompt");
    }

    #[test]
    fn redacts_nested_json_payload() {
        let redactor = SecretRedactor::new(["AIzaSyFakeGoogleKey12345"]);
        let mut payload = json!({
            "model": "kilorouter-auto",
            "messages": [
                {
                    "role": "user",
                    "content": "please check AIzaSyFakeGoogleKey12345 in config"
                }
            ],
            "temperature": 0.2
        });

        redactor.redact_json(&mut payload);
        assert_eq!(
            payload["messages"][0]["content"],
            "please check [REDACTED] in config"
        );
        assert_eq!(payload["temperature"], 0.2);
    }
}
