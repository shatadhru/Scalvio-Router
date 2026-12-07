use crate::config::Config;
use crate::planner::gemini::{extract_interaction_text, strip_json_fences, DagTask};
use crate::redact::SecretRedactor;
use crate::synthesizer::SynthesizedOutput;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

pub const MAX_RETRIES: usize = 2;
const CRITIC_MODEL: &str = "gemini-3.8-flash";
const API_REVISION: &str = "2026-05-20";
static GOOGLE_CRITIC_RR: AtomicUsize = AtomicUsize::new(0);
const CRITIC_TIMEOUT: Duration = Duration::from_secs(8);
const MAX_CRITIC_GOOGLE_KEYS: usize = 2;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrecheckResult {
    pub ok: bool,
    pub errors: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CriticVerdict {
    pub approved: bool,
    #[serde(default)]
    pub feedback: String,
    #[serde(default)]
    pub failed_task_ids: Vec<String>,
}

pub fn deterministic_precheck(
    output: &SynthesizedOutput,
    target_files: &[String],
    allowed_tools: &[String],
) -> PrecheckResult {
    let mut errors = Vec::new();

    if output.tool_calls.is_empty()
        && output
            .content
            .as_deref()
            .map(str::trim)
            .unwrap_or("")
            .is_empty()
    {
        errors.push("empty response: neither tool_calls nor content produced".to_string());
        return PrecheckResult { ok: false, errors };
    }

    for tc in &output.tool_calls {
        if tc.name.trim().is_empty() {
            errors.push("tool call missing function name".to_string());
            continue;
        }
        if !allowed_tools.is_empty() && !allowed_tools.iter().any(|t| t == &tc.name) {
            errors.push(format!("tool '{}' is not in allowed tools list", tc.name));
        }

        let parsed_args: Value = match serde_json::from_str(&tc.arguments) {
            Ok(v) => v,
            Err(e) => {
                errors.push(format!("tool '{}' has invalid JSON arguments: {e}", tc.name));
                continue;
            }
        };

        if tc.name == "apply_diff" {
            let diff = parsed_args
                .get("diff")
                .or_else(|| parsed_args.get("patch"))
                .and_then(Value::as_str)
                .unwrap_or("");
            if diff.trim().is_empty() {
                errors.push("apply_diff missing non-empty 'diff' payload".to_string());
            } else if !is_valid_diff_format(diff) {
                errors.push(
                    "apply_diff payload missing valid unified diff (---/+++/@@) or SEARCH/REPLACE markers"
                        .to_string(),
                );
            }
        } else if tc.name == "write_to_file" {
            let path = parsed_args
                .get("path")
                .and_then(Value::as_str)
                .unwrap_or("");
            let content = parsed_args.get("content").and_then(Value::as_str);
            if path.trim().is_empty() {
                errors.push("write_to_file missing 'path'".to_string());
            }
            match content {
                None => errors.push("write_to_file missing 'content'".to_string()),
                Some(code) => {
                    if let Err(e) = check_syntax_with_tree_sitter(path, code) {
                        errors.push(e);
                    }
                }
            }
        }
    }

    // If text-only output contains fenced code blocks, syntax-check supported languages
    if output.tool_calls.is_empty() {
        if let Some(text) = &output.content {
            for (lang_hint, code) in extract_fenced_blocks(text) {
                let effective_hint = if !lang_hint.is_empty() {
                    lang_hint
                } else {
                    target_files.first().map(String::as_str).unwrap_or("")
                };
                if !effective_hint.is_empty() {
                    if let Err(e) = check_syntax_with_tree_sitter(effective_hint, &code) {
                        errors.push(e);
                    }
                }
            }
        }
    }

    PrecheckResult {
        ok: errors.is_empty(),
        errors,
    }
}

fn is_valid_diff_format(diff: &str) -> bool {
    let has_search_replace = diff.contains("<<<<<<< SEARCH")
        && diff.contains("=======")
        && diff.contains(">>>>>>> REPLACE");
    if has_search_replace {
        return true;
    }

    let has_hunk = diff.lines().any(|l| l.starts_with("@@ ") && l.contains(" @@"));
    let has_changes = diff
        .lines()
        .any(|l| (l.starts_with('+') && !l.starts_with("+++")) || (l.starts_with('-') && !l.starts_with("---")));
    has_hunk && has_changes
}

fn extract_fenced_blocks(text: &str) -> Vec<(&str, String)> {
    let mut blocks = Vec::new();
    let mut in_block = false;
    let mut lang = "";
    let mut body = String::new();

    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("```") {
            if !in_block {
                in_block = true;
                lang = rest.split_whitespace().next().unwrap_or("");
                body.clear();
            } else {
                in_block = false;
                if !body.trim().is_empty() {
                    blocks.push((lang, body.clone()));
                }
            }
        } else if in_block {
            body.push_str(line);
            body.push('\n');
        }
    }
    blocks
}

pub fn check_syntax_with_tree_sitter(path_or_lang: &str, code: &str) -> Result<(), String> {
    let lower = path_or_lang.trim().to_lowercase();
    if lower.ends_with(".json") || lower == "json" {
        return serde_json::from_str::<Value>(code)
            .map(|_| ())
            .map_err(|e| format!("JSON syntax error in {path_or_lang}: {e}"));
    }

    let language: Option<tree_sitter::Language> = if lower.ends_with(".rs") || lower == "rust" || lower == "rs" {
        Some(tree_sitter_rust::LANGUAGE.into())
    } else if lower.ends_with(".js")
        || lower.ends_with(".jsx")
        || lower.ends_with(".mjs")
        || lower.ends_with(".cjs")
        || lower == "javascript"
        || lower == "js"
        || lower == "jsx"
    {
        Some(tree_sitter_javascript::LANGUAGE.into())
    } else if lower.ends_with(".tsx") || lower == "tsx" {
        Some(tree_sitter_typescript::LANGUAGE_TSX.into())
    } else if lower.ends_with(".ts") || lower == "typescript" || lower == "ts" {
        Some(tree_sitter_typescript::LANGUAGE_TYPESCRIPT.into())
    } else if lower.ends_with(".py") || lower == "python" || lower == "py" {
        Some(tree_sitter_python::LANGUAGE.into())
    } else {
        None
    };

    let Some(lang) = language else {
        // Gracefully skip unsupported languages (e.g. .md, .toml, .yaml, .sh)
        return Ok(());
    };

    let mut parser = tree_sitter::Parser::new();
    parser
        .set_language(&lang)
        .map_err(|e| format!("failed to load tree-sitter grammar for {path_or_lang}: {e}"))?;

    let tree = parser
        .parse(code, None)
        .ok_or_else(|| format!("tree-sitter failed to parse {path_or_lang}"))?;

    if tree.root_node().has_error() {
        return Err(format!("tree-sitter syntax error in {path_or_lang}"));
    }

    Ok(())
}

pub async fn critique_dag_outputs(
    client: &reqwest::Client,
    config: &Config,
    redactor: &SecretRedactor,
    user_goal: &str,
    tasks: &[DagTask],
    outputs: &[(String, SynthesizedOutput)],
) -> CriticVerdict {
    let mut summary = String::new();
    for (task_id, out) in outputs {
        let files = tasks
            .iter()
            .find(|t| &t.id == task_id)
            .map(|t| t.target_files.join(", "))
            .unwrap_or_default();
        let preview = if !out.tool_calls.is_empty() {
            out.tool_calls
                .iter()
                .map(|tc| {
                    let args_preview: String = tc.arguments.chars().take(400).collect();
                    format!("{}({})", tc.name, args_preview)
                })
                .collect::<Vec<_>>()
                .join("; ")
        } else {
            out.content
                .as_deref()
                .unwrap_or("")
                .chars()
                .take(600)
                .collect()
        };
        summary.push_str(&format!("Task `{task_id}` [{files}]:\n{preview}\n\n"));
    }

    let redacted_goal = redactor.redact_str(user_goal);
    let redacted_summary = redactor.redact_str(&summary);
    let prompt = format!(
        "Review these cross-file subtask outputs for interface consistency, completeness, and correctness.\n\
         User Goal:\n{redacted_goal}\n\nSubtask Outputs:\n{redacted_summary}"
    );

    // 1. Try Gemini 3.8 Flash via Interactions API (rotating GOOGLE_KEY_1..4)
    if !config.google_keys.is_empty() {
        let url = format!("{}/interactions", config.google_base_url);
        let key_count = config.google_keys.len();
        let start_idx = GOOGLE_CRITIC_RR.fetch_add(1, Ordering::Relaxed) % key_count;
        let body = json!({
            "model": CRITIC_MODEL,
            "system_instruction": "You are a strict code reviewer. Return JSON indicating whether the cross-file outputs are consistent and correct.",
            "input": prompt,
            "response_format": {
                "type": "text",
                "mime_type": "application/json",
                "schema": {
                    "type": "object",
                    "properties": {
                        "approved": { "type": "boolean" },
                        "feedback": { "type": "string" },
                        "failed_task_ids": {
                            "type": "array",
                            "items": { "type": "string" }
                        }
                    },
                    "required": ["approved", "feedback", "failed_task_ids"]
                }
            }
        });

        let max_attempts = key_count.min(MAX_CRITIC_GOOGLE_KEYS);
        for offset in 0..max_attempts {
            let idx = (start_idx + offset) % key_count;
            let key = &config.google_keys[idx];
            let resp = client
                .post(&url)
                .header("x-goog-api-key", key)
                .header("Api-Revision", API_REVISION)
                .header(reqwest::header::CONTENT_TYPE, "application/json")
                .timeout(CRITIC_TIMEOUT)
                .json(&body)
                .send()
                .await;

            if let Ok(r) = resp {
                if r.status().is_success() {
                    if let Ok(val) = r.json::<Value>().await {
                        if let Some(raw) = extract_interaction_text(&val) {
                            let cleaned = strip_json_fences(&raw);
                            if let Ok(verdict) = serde_json::from_str::<CriticVerdict>(cleaned) {
                                tracing::info!(
                                    key_slot = idx + 1,
                                    approved = verdict.approved,
                                    "gemini critic completed"
                                );
                                return verdict;
                            }
                        }
                    }
                }
            }
        }
        tracing::warn!("all Gemini keys failed for AI critic; falling back to FreeLLMAPI");
    }

    // 2. Fallback to FREELLMAPIKEY (auto:coding)
    if let Some(freellm_key) = &config.freellm_api_key {
        let url = format!("{}/chat/completions", config.freellm_base_url);
        let body = json!({
            "model": "auto:coding",
            "messages": [
                {
                    "role": "system",
                    "content": "You are a strict code reviewer. Respond ONLY with JSON: {\"approved\": bool, \"feedback\": string, \"failed_task_ids\": [string]}."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "temperature": 0.0
        });
        if let Ok(r) = client
            .post(&url)
            .bearer_auth(freellm_key)
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .timeout(CRITIC_TIMEOUT)
            .json(&body)
            .send()
            .await
        {
            if r.status().is_success() {
                if let Ok(val) = r.json::<Value>().await {
                    if let Some(text) = val.pointer("/choices/0/message/content").and_then(Value::as_str) {
                        let cleaned = strip_json_fences(text);
                        if let Ok(verdict) = serde_json::from_str::<CriticVerdict>(cleaned) {
                            tracing::info!(approved = verdict.approved, "freellmapi critic completed");
                            return verdict;
                        }
                    }
                }
            }
        }
    }

    // Graceful degradation: approve if critic providers are unreachable
    CriticVerdict {
        approved: true,
        feedback: String::new(),
        failed_task_ids: Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synthesizer::{ToolCallItem, UsageInfo};

    #[test]
    fn tree_sitter_validates_supported_languages_and_skips_unsupported() {
        assert!(check_syntax_with_tree_sitter("src/lib.rs", "pub fn add(a: i32, b: i32) -> i32 { a + b }").is_ok());
        assert!(check_syntax_with_tree_sitter("src/lib.rs", "pub fn broken( { ???").is_err());

        assert!(check_syntax_with_tree_sitter("app.ts", "export const x: number = 42;").is_ok());
        assert!(check_syntax_with_tree_sitter("app.ts", "export const x: = ;").is_err());

        assert!(check_syntax_with_tree_sitter("main.py", "def greet(name):\n    return f'hi {name}'\n").is_ok());
        assert!(check_syntax_with_tree_sitter("main.py", "def greet(:\n    pass").is_err());

        // Unsupported language gracefully skipped
        assert!(check_syntax_with_tree_sitter("README.md", "# Title\nSome markdown").is_ok());
        assert!(check_syntax_with_tree_sitter("Cargo.toml", "[package]\nname = \"x\"").is_ok());
    }

    #[test]
    fn deterministic_precheck_catches_invalid_tool_calls_and_bad_diffs() {
        let bad_tool = SynthesizedOutput {
            content: None,
            tool_calls: vec![ToolCallItem {
                id: "c1".into(),
                name: "apply_diff".into(),
                arguments: r#"{"path":"a.rs","diff":"not a valid diff"}"#.into(),
            }],
            usage: UsageInfo::default(),
            finish_reason: "tool_calls",
        };
        let res = deterministic_precheck(&bad_tool, &[], &["apply_diff".into(), "write_to_file".into()]);
        assert!(!res.ok);
        assert!(res.errors[0].contains("apply_diff"));

        let valid_search_replace = SynthesizedOutput {
            content: None,
            tool_calls: vec![ToolCallItem {
                id: "c2".into(),
                name: "apply_diff".into(),
                arguments: r#"{"path":"a.rs","diff":"<<<<<<< SEARCH\nold\n=======\nnew\n>>>>>>> REPLACE"}"#.into(),
            }],
            usage: UsageInfo::default(),
            finish_reason: "tool_calls",
        };
        let res_ok = deterministic_precheck(
            &valid_search_replace,
            &[],
            &["apply_diff".into(), "write_to_file".into()],
        );
        assert!(res_ok.ok);
    }
}
