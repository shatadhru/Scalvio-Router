use crate::providers::pool::PlannerKeyEntry;
use crate::redact::SecretRedactor;
use crate::skills::SKILL_INDEX_PROMPT;
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{json, Value};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

const PLANNER_MODEL: &str = "gemini-3.5-flash-lite";
const API_REVISION: &str = "2026-05-20";
static GOOGLE_PLANNER_RR: AtomicUsize = AtomicUsize::new(0);

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq, Default)]
#[serde(rename_all = "lowercase")]
pub enum ModelTier {
    Small,
    #[default]
    Medium,
    Heavy,
}

impl ModelTier {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Small => "small",
            Self::Medium => "medium",
            Self::Heavy => "heavy",
        }
    }

    pub fn from_str_lossy(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "small" | "fast" | "lite" | "tiny" => Self::Small,
            "heavy" | "large" | "pro" | "complex" => Self::Heavy,
            _ => Self::Medium,
        }
    }

    pub fn virtual_model(self) -> &'static str {
        match self {
            Self::Small => "kilorouter-tier-small",
            Self::Medium => "kilorouter-tier-medium",
            Self::Heavy => "kilorouter-tier-heavy",
        }
    }
}

impl<'de> Deserialize<'de> for ModelTier {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let opt = Option::<String>::deserialize(deserializer)?;
        Ok(opt.as_deref().map(Self::from_str_lossy).unwrap_or_default())
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct DagTask {
    pub id: String,
    #[serde(default)]
    pub target_files: Vec<String>,
    #[serde(default)]
    pub interface_signature: String,
    #[serde(default)]
    pub depends_on: Vec<String>,
    #[serde(default)]
    pub model_tier: ModelTier,
    pub prompt: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DagPlan {
    pub tasks: Vec<DagTask>,
    #[serde(default)]
    pub skills: Vec<String>,
}

pub async fn plan_dag(
    client: &reqwest::Client,
    planner_keys: &[PlannerKeyEntry],
    redactor: &SecretRedactor,
    user_prompt: &str,
    file_hints: &[String],
    tools_summary: &str,
) -> Result<DagPlan, String> {
    if planner_keys.is_empty() {
        return Err("no GOOGLE_KEY configured for DAG planner".to_string());
    }

    let key_count = planner_keys.len();
    let start_idx = GOOGLE_PLANNER_RR.fetch_add(1, Ordering::Relaxed) % key_count;

    let redacted_prompt = redactor.redact_str(user_prompt);
    let hints_str = if file_hints.is_empty() {
        "none detected".to_string()
    } else {
        file_hints.join(", ")
    };

    let input_text = format!(
        "Decompose this coding request into an atomic DAG of file-scoped subtasks.\n\
         Detected files: {hints_str}\n\
         Available tools: {tools_summary}\n\
         {SKILL_INDEX_PROMPT}\n\n\
         Request:\n{redacted_prompt}"
    );

    let system_instruction = "You are an autonomous senior software architect (Antigravity + Claude engineering discipline). \
        Follow this loop: \
        (1) Understand goal & constraints: if target files are not in context, instruct the worker to call `read_file`/`search_files`/`list_files` first instead of guessing. \
        (2) Decompose into minimal atomic subtasks with explicit `target_files`, `interface_signature`, `depends_on`, and `model_tier` \
        (\"small\" for mechanical edits/boilerplate/renames/single-file utilities, \"medium\" for standard coding, \"heavy\" for complex cross-file architecture/reasoning). \
        (3) Instruct workers to prefer surgical `apply_diff` over full-file rewrites. \
        (4) Include verification steps (tests/lint/build) and concise reporting. \
        (5) Select 0-2 needed skills in `skills` ([] for trivial/CLI). Return valid JSON matching the schema.";

    let body = json!({
        "model": PLANNER_MODEL,
        "system_instruction": system_instruction,
        "input": input_text,
        "response_format": {
            "type": "text",
            "mime_type": "application/json",
            "schema": {
                "type": "object",
                "properties": {
                    "skills": {
                        "type": "array",
                        "items": { "type": "string" }
                    },
                    "tasks": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": { "type": "string" },
                                "target_files": {
                                    "type": "array",
                                    "items": { "type": "string" }
                                },
                                "interface_signature": { "type": "string" },
                                "depends_on": {
                                    "type": "array",
                                    "items": { "type": "string" }
                                },
                                "model_tier": {
                                    "type": "string",
                                    "enum": ["small", "medium", "heavy"]
                                },
                                "prompt": { "type": "string" }
                            },
                            "required": ["id", "target_files", "interface_signature", "depends_on", "model_tier", "prompt"]
                        }
                    }
                },
                "required": ["tasks"]
            }
        }
    });

    let mut last_err = String::new();
    for offset in 0..key_count {
        let idx = (start_idx + offset) % key_count;
        let entry = &planner_keys[idx];
        let key = &entry.api_key;
        let url = format!("{}/interactions", entry.base_url.trim_end_matches('/'));

        let resp = client
            .post(&url)
            .header("x-goog-api-key", key)
            .header("Api-Revision", API_REVISION)
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .timeout(Duration::from_secs(20))
            .json(&body)
            .send()
            .await;

        match resp {
            Ok(r) if r.status().is_success() => {
                let json_body: Value = match r.json().await {
                    Ok(v) => v,
                    Err(e) => {
                        last_err = format!("google#{} invalid JSON response: {e}", idx + 1);
                        tracing::warn!(key_slot = idx + 1, error = %last_err, "planner parse error");
                        continue;
                    }
                };
                match parse_dag_plan_from_interaction(&json_body) {
                    Ok(plan) => {
                        tracing::info!(
                            key_slot = idx + 1,
                            tasks = plan.tasks.len(),
                            skills = ?plan.skills,
                            "gemini DAG planner succeeded"
                        );
                        return Ok(plan);
                    }
                    Err(e) => {
                        last_err = format!("google#{} DAG parse error: {e}", idx + 1);
                        tracing::warn!(key_slot = idx + 1, error = %last_err, "planner schema error");
                    }
                }
            }
            Ok(r) => {
                let status = r.status();
                let preview = r.text().await.unwrap_or_default();
                let redacted = redactor.redact_str(&preview);
                last_err = format!(
                    "google#{} HTTP {}: {}",
                    idx + 1,
                    status,
                    redacted.chars().take(160).collect::<String>()
                );
                tracing::warn!(key_slot = idx + 1, status = %status, "planner key failed; rotating");
            }
            Err(e) => {
                last_err = format!(
                    "google#{} transport error: {}",
                    idx + 1,
                    redactor.redact_str(&e.to_string())
                );
                tracing::warn!(key_slot = idx + 1, error = %last_err, "planner transport error; rotating");
            }
        }
    }

    Err(last_err)
}

pub fn parse_dag_plan_from_interaction(body: &Value) -> Result<DagPlan, String> {
    let raw_text = extract_interaction_text(body)
        .ok_or_else(|| "missing output text in Gemini interaction response".to_string())?;
    let cleaned = strip_json_fences(&raw_text);
    let plan: DagPlan =
        serde_json::from_str(cleaned).map_err(|e| format!("invalid DagPlan JSON: {e}"))?;
    if plan.tasks.is_empty() {
        return Err("planner returned empty task list".to_string());
    }
    Ok(plan)
}

#[cfg_attr(not(test), allow(dead_code))]
pub fn parse_dag_from_interaction(body: &Value) -> Result<Vec<DagTask>, String> {
    parse_dag_plan_from_interaction(body).map(|p| p.tasks)
}

pub fn extract_interaction_text(body: &Value) -> Option<String> {
    if let Some(text) = body.get("output_text").and_then(Value::as_str) {
        if !text.trim().is_empty() {
            return Some(text.to_string());
        }
    }

    if let Some(outputs) = body.get("outputs").and_then(Value::as_array) {
        for item in outputs.iter().rev() {
            if let Some(text) = item.get("text").and_then(Value::as_str) {
                if !text.trim().is_empty() {
                    return Some(text.to_string());
                }
            }
        }
    }

    if let Some(steps) = body.get("steps").and_then(Value::as_array) {
        for step in steps.iter().rev() {
            if let Some(content) = step.get("content").and_then(Value::as_array) {
                for item in content.iter().rev() {
                    if let Some(text) = item.get("text").and_then(Value::as_str) {
                        if !text.trim().is_empty() {
                            return Some(text.to_string());
                        }
                    }
                }
            }
            if let Some(outputs) = step.get("outputs").and_then(Value::as_array) {
                for item in outputs.iter().rev() {
                    if let Some(text) = item.get("text").and_then(Value::as_str) {
                        if !text.trim().is_empty() {
                            return Some(text.to_string());
                        }
                    }
                }
            }
            if let Some(text) = step.get("text").and_then(Value::as_str) {
                if !text.trim().is_empty() {
                    return Some(text.to_string());
                }
            }
        }
    }

    if let Some(text) = body
        .pointer("/candidates/0/content/parts/0/text")
        .and_then(Value::as_str)
    {
        if !text.trim().is_empty() {
            return Some(text.to_string());
        }
    }

    None
}

pub fn strip_json_fences(raw: &str) -> &str {
    let trimmed = raw.trim();
    if let Some(rest) = trimmed
        .strip_prefix("```json")
        .or_else(|| trimmed.strip_prefix("```JSON"))
    {
        if let Some(inner) = rest.strip_suffix("```") {
            return inner.trim();
        }
    }
    if let Some(rest) = trimmed.strip_prefix("```") {
        if let Some(inner) = rest.strip_suffix("```") {
            return inner.trim();
        }
    }
    trimmed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_interaction_output_text_and_outputs_array() {
        let resp1 = json!({
            "id": "int_1",
            "status": "completed",
            "output_text": r#"{"tasks":[{"id":"t1","target_files":["src/a.rs"],"interface_signature":"pub fn a()","depends_on":[],"prompt":"create a"}]}"#
        });
        let tasks1 = parse_dag_from_interaction(&resp1).unwrap();
        assert_eq!(tasks1.len(), 1);
        assert_eq!(tasks1[0].id, "t1");
        assert_eq!(tasks1[0].target_files, vec!["src/a.rs"]);

        let resp2 = json!({
            "id": "int_2",
            "status": "completed",
            "outputs": [
                {"type": "thought", "text": "thinking..."},
                {"type": "text", "text": "```json\n{\"tasks\":[{\"id\":\"t1\",\"target_files\":[\"a.ts\"],\"interface_signature\":\"export function f()\",\"depends_on\":[],\"prompt\":\"do a\"},{\"id\":\"t2\",\"target_files\":[\"b.ts\"],\"interface_signature\":\"export function g()\",\"depends_on\":[\"t1\"],\"prompt\":\"do b\"}]}\n```"}
            ]
        });
        let tasks2 = parse_dag_from_interaction(&resp2).unwrap();
        assert_eq!(tasks2.len(), 2);
        assert_eq!(tasks2[1].depends_on, vec!["t1"]);

        let resp3_steps = json!({
            "id": "int_3",
            "status": "completed",
            "steps": [
                {"type": "thought", "signature": "abc"},
                {"type": "model_output", "content": [{"type": "text", "text": r#"{"tasks":[{"id":"s1","target_files":["src/lib.rs"],"interface_signature":"pub fn x()","depends_on":[],"prompt":"edit lib"}]}"#}]}
            ]
        });
        let tasks3 = parse_dag_from_interaction(&resp3_steps).unwrap();
        assert_eq!(tasks3.len(), 1);
        assert_eq!(tasks3[0].id, "s1");
    }

    #[test]
    fn rejects_empty_or_malformed_dag() {
        let empty = json!({"output_text": r#"{"tasks":[]}"#});
        assert!(parse_dag_from_interaction(&empty).is_err());

        let bad = json!({"output_text": "not json"});
        assert!(parse_dag_from_interaction(&bad).is_err());
    }

    #[test]
    fn parses_model_tiers_and_skills_with_safe_defaults() {
        let resp = json!({
            "output_text": r#"{
                "skills": ["superpower", "gstack"],
                "tasks": [
                    {"id":"t1","target_files":["a.rs"],"interface_signature":"fn a()","depends_on":[],"model_tier":"small","prompt":"rename var"},
                    {"id":"t2","target_files":["b.rs"],"interface_signature":"fn b()","depends_on":["t1"],"model_tier":"heavy","prompt":"design core"},
                    {"id":"t3","target_files":["c.rs"],"interface_signature":"fn c()","depends_on":[],"model_tier":"unknown_tier","prompt":"fallback"}
                ]
            }"#
        });
        let plan = parse_dag_plan_from_interaction(&resp).unwrap();
        assert_eq!(plan.skills, vec!["superpower", "gstack"]);
        assert_eq!(plan.tasks[0].model_tier, ModelTier::Small);
        assert_eq!(plan.tasks[1].model_tier, ModelTier::Heavy);
        assert_eq!(plan.tasks[2].model_tier, ModelTier::Medium);
    }
}
