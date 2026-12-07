pub mod gemini;
pub mod slicer;

use gemini::DagTask;
use serde_json::Value;
use std::collections::{HashMap, HashSet};

const COMPLEX_KEYWORDS: &[&str] = &[
    "multiple files",
    "multi-file",
    "across files",
    "refactor",
    "architecture",
    "migrate",
    "end-to-end",
];

const COMMAND_SCAFFOLD_KEYWORDS: &[&str] = &[
    "npx",
    "create-next-app",
    "create-vite",
    "npm",
    "pnpm",
    "yarn",
    "bun",
    "cargo new",
    "cargo init",
    "cargo build",
    "cargo test",
    "cargo run",
    "git",
    "docker",
    "vite",
    "next.js",
    "nextjs",
    "pip install",
    "poetry",
    "uv",
    "mkdir",
    "run command",
    "execute command",
    "terminal",
    "scaffold",
    "initialize project",
    "init project",
    "setup project",
    "set up a",
    "create a project",
    "create project",
    "create a next",
    "create next",
];

fn contains_word_phrase(haystack: &str, phrase: &str) -> bool {
    if phrase.is_empty() {
        return false;
    }
    let bytes = haystack.as_bytes();
    let mut start = 0;
    while let Some(rel_idx) = haystack[start..].find(phrase) {
        let idx = start + rel_idx;
        let end = idx + phrase.len();
        let left_ok = idx == 0 || !bytes[idx - 1].is_ascii_alphanumeric();
        let right_ok = end == bytes.len() || !bytes[end].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
        let step = haystack[idx..].chars().next().map_or(1, char::len_utf8);
        start = idx + step;
    }
    false
}

pub fn strip_environment_details(text: &str) -> String {
    const OPEN: &str = "<environment_details>";
    const CLOSE: &str = "</environment_details>";

    if !text.contains(OPEN) {
        return text.to_string();
    }

    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find(OPEN) {
        out.push_str(&rest[..start]);
        let after_open = &rest[start + OPEN.len()..];
        if let Some(end) = after_open.find(CLOSE) {
            rest = &after_open[end + CLOSE.len()..];
        } else {
            rest = "";
            break;
        }
    }
    out.push_str(rest);
    out.trim().to_string()
}

pub fn should_use_fast_path(payload: &Value, has_google_keys: bool) -> Option<&'static str> {
    let model = payload
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("kilorouter-auto");

    if model == "kilorouter-fast" {
        return Some("model_fast");
    }

    let messages = payload
        .get("messages")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);

    // Tool-result continuation turn: last message is role=="tool" or assistant with tool_calls
    if let Some(last) = messages.last() {
        let role = last.get("role").and_then(Value::as_str).unwrap_or("");
        if role == "tool" {
            return Some("tool_continuation");
        }
        if role == "assistant"
            && last
                .get("tool_calls")
                .and_then(Value::as_array)
                .is_some_and(|arr| !arr.is_empty())
        {
            return Some("tool_continuation");
        }
    }

    if !has_google_keys {
        return Some("no_planner_keys");
    }

    if model == "kilorouter-pro" {
        return None;
    }

    let user_texts: Vec<String> = messages
        .iter()
        .filter(|m| m.get("role").and_then(Value::as_str) == Some("user"))
        .filter_map(slicer::message_text)
        .map(|s| strip_environment_details(&s))
        .collect();

    let user_chars: usize = user_texts.iter().map(|s| s.len()).sum();

    let user_only_messages: Vec<Value> = user_texts
        .iter()
        .map(|s| serde_json::json!({ "role": "user", "content": s }))
        .collect();
    let file_mentions = slicer::extract_file_mentions(&user_only_messages);

    let last_user_lower = user_texts
        .last()
        .map(|s| s.to_lowercase())
        .unwrap_or_default();

    let has_complex_keyword = COMPLEX_KEYWORDS
        .iter()
        .any(|kw| last_user_lower.contains(kw));

    let is_command_or_scaffold = COMMAND_SCAFFOLD_KEYWORDS
        .iter()
        .any(|kw| contains_word_phrase(&last_user_lower, kw));

    if is_command_or_scaffold && file_mentions.len() < 2 && !has_complex_keyword {
        return Some("command_or_scaffold");
    }

    if file_mentions.len() < 2 && user_chars < 800 && !has_complex_keyword {
        return Some("simple_single_file");
    }

    None
}

pub fn topological_waves(tasks: &[DagTask]) -> Result<Vec<Vec<DagTask>>, String> {
    let mut by_id: HashMap<&str, &DagTask> = HashMap::new();
    for t in tasks {
        if by_id.insert(t.id.as_str(), t).is_some() {
            return Err(format!("duplicate task id '{}'", t.id));
        }
    }

    for t in tasks {
        for dep in &t.depends_on {
            if !by_id.contains_key(dep.as_str()) {
                return Err(format!("task '{}' depends on unknown '{}'", t.id, dep));
            }
            if dep == &t.id {
                return Err(format!("task '{}' depends on itself", t.id));
            }
        }
    }

    let mut completed: HashSet<String> = HashSet::new();
    let mut remaining: Vec<DagTask> = tasks.to_vec();
    let mut waves: Vec<Vec<DagTask>> = Vec::new();

    while !remaining.is_empty() {
        let mut current_wave = Vec::new();
        let mut next_remaining = Vec::new();

        for task in remaining {
            if task.depends_on.iter().all(|d| completed.contains(d)) {
                current_wave.push(task);
            } else {
                next_remaining.push(task);
            }
        }

        if current_wave.is_empty() {
            return Err("cycle detected in DAG tasks".to_string());
        }

        for task in &current_wave {
            completed.insert(task.id.clone());
        }
        waves.push(current_wave);
        remaining = next_remaining;
    }

    Ok(waves)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn fast_path_classifies_model_tool_turns_and_simple_prompts() {
        let fast_model = json!({
            "model": "kilorouter-fast",
            "messages": [{"role": "user", "content": "refactor across files a.rs b.rs c.rs"}]
        });
        assert_eq!(should_use_fast_path(&fast_model, true), Some("model_fast"));

        let tool_turn = json!({
            "model": "kilorouter-pro",
            "messages": [
                {"role": "user", "content": "edit a.rs and b.rs"},
                {"role": "assistant", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "file contents"}
            ]
        });
        assert_eq!(
            should_use_fast_path(&tool_turn, true),
            Some("tool_continuation")
        );

        let simple_auto = json!({
            "model": "kilorouter-auto",
            "messages": [{"role": "user", "content": "fix typo in main.rs"}]
        });
        assert_eq!(
            should_use_fast_path(&simple_auto, true),
            Some("simple_single_file")
        );

        let complex_auto = json!({
            "model": "kilorouter-auto",
            "messages": [{"role": "user", "content": "Implement auth in src/auth.rs and wire it in src/routes.rs"}]
        });
        assert_eq!(should_use_fast_path(&complex_auto, true), None);

        let pro_model = json!({
            "model": "kilorouter-pro",
            "messages": [{"role": "user", "content": "build a module"}]
        });
        assert_eq!(should_use_fast_path(&pro_model, true), None);
    }

    #[test]
    fn fast_path_routes_command_and_scaffold_prompts() {
        let nextjs_prompt = json!({
            "model": "kilorouter-auto",
            "messages": [{
                "role": "user",
                "content": "create a Next.js project\n\n<environment_details>\n# Open Tabs\nsrc/a.ts\nsrc/b.ts\n</environment_details>"
            }]
        });
        assert_eq!(
            should_use_fast_path(&nextjs_prompt, true),
            Some("command_or_scaffold")
        );

        let npx_prompt = json!({
            "model": "kilorouter-auto",
            "messages": [{
                "role": "user",
                "content": "run npx create-next-app@latest my-app"
            }]
        });
        assert_eq!(
            should_use_fast_path(&npx_prompt, true),
            Some("command_or_scaffold")
        );

        let scaffold_prompt = json!({
            "model": "kilorouter-auto",
            "messages": [{
                "role": "user",
                "content": "scaffold a new vite react app"
            }]
        });
        assert_eq!(
            should_use_fast_path(&scaffold_prompt, true),
            Some("command_or_scaffold")
        );

        let cargo_prompt = json!({
            "model": "kilorouter-auto",
            "messages": [{
                "role": "user",
                "content": "run cargo new hello_world and git init"
            }]
        });
        assert_eq!(
            should_use_fast_path(&cargo_prompt, true),
            Some("command_or_scaffold")
        );

        // Complex multi-file refactor still goes to DAG even if docker is mentioned
        let complex_multi = json!({
            "model": "kilorouter-auto",
            "messages": [{
                "role": "user",
                "content": "refactor the architecture across multiple files for docker deployment"
            }]
        });
        assert_eq!(should_use_fast_path(&complex_multi, true), None);

        // Substring false-positive ("invite" contains "vite") must not hijack multi-file task
        let invite_multi = json!({
            "model": "kilorouter-auto",
            "messages": [{
                "role": "user",
                "content": "Write an invite page in src/invite.tsx and src/api.ts"
            }]
        });
        assert_eq!(should_use_fast_path(&invite_multi, true), None);

        // Multi-file coding task with trailing command must still go to DAG
        let multi_file_plus_test = json!({
            "model": "kilorouter-auto",
            "messages": [{
                "role": "user",
                "content": "Update src/auth.rs and src/routes.rs and run cargo test"
            }]
        });
        assert_eq!(should_use_fast_path(&multi_file_plus_test, true), None);
    }

    #[test]
    fn topological_waves_orders_dependencies_and_detects_cycles() {
        let tasks = vec![
            DagTask {
                id: "t1".into(),
                target_files: vec!["a.rs".into()],
                interface_signature: "".into(),
                depends_on: vec![],
                prompt: "p1".into(),
                ..Default::default()
            },
            DagTask {
                id: "t2".into(),
                target_files: vec!["b.rs".into()],
                interface_signature: "".into(),
                depends_on: vec![],
                prompt: "p2".into(),
                ..Default::default()
            },
            DagTask {
                id: "t3".into(),
                target_files: vec!["c.rs".into()],
                interface_signature: "".into(),
                depends_on: vec!["t1".into(), "t2".into()],
                prompt: "p3".into(),
                ..Default::default()
            },
        ];

        let waves = topological_waves(&tasks).unwrap();
        assert_eq!(waves.len(), 2);
        assert_eq!(waves[0].len(), 2);
        assert_eq!(waves[1].len(), 1);
        assert_eq!(waves[1][0].id, "t3");

        let cyclic = vec![
            DagTask {
                id: "a".into(),
                target_files: vec![],
                interface_signature: "".into(),
                depends_on: vec!["b".into()],
                prompt: "".into(),
                ..Default::default()
            },
            DagTask {
                id: "b".into(),
                target_files: vec![],
                interface_signature: "".into(),
                depends_on: vec!["a".into()],
                prompt: "".into(),
                ..Default::default()
            },
        ];
        assert!(topological_waves(&cyclic).is_err());
    }

    #[test]
    fn strip_environment_details_preserves_trailing_text() {
        let input = "Before text\n<environment_details>\n# Open Tabs\nsrc/a.rs\n</environment_details>\nAfter text in src/b.rs";
        let cleaned = strip_environment_details(input);
        assert!(cleaned.contains("Before text"));
        assert!(cleaned.contains("After text in src/b.rs"));
        assert!(!cleaned.contains("Open Tabs"));
        assert!(!cleaned.contains("src/a.rs"));

        let multi = "A <environment_details>x</environment_details> B <environment_details>y</environment_details> C";
        assert_eq!(strip_environment_details(multi), "A  B  C");

        let unclosed = "Keep me <environment_details>drop rest";
        assert_eq!(strip_environment_details(unclosed), "Keep me");
    }
}
