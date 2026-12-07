use crate::planner::gemini::DagTask;
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};

const FILE_EXTENSIONS: &[&str] = &[
    ".rs", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".vue", ".svelte", ".py", ".go", ".java",
    ".json", ".toml", ".yaml", ".yml", ".md", ".css", ".scss", ".html", ".sql", ".sh",
];

pub fn extract_file_mentions(messages: &[Value]) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut ordered = Vec::new();

    for msg in messages {
        let Some(text) = message_text(msg) else {
            continue;
        };
        for token in text.split(|c: char| {
            c.is_whitespace() || matches!(c, '"' | '\'' | '`' | '(' | ')' | '[' | ']' | '<' | '>' | ',' | ';' | ':')
        }) {
            let trimmed = token.trim_matches(|c: char| matches!(c, '.' | '*' | '#'));
            if trimmed.is_empty() || trimmed.starts_with("http") {
                continue;
            }
            if FILE_EXTENSIONS.iter().any(|ext| trimmed.ends_with(ext))
                && trimmed.len() > 3
                && seen.insert(trimmed.to_string())
            {
                ordered.push(trimmed.to_string());
            }
        }
    }

    ordered
}

pub fn message_text(msg: &Value) -> Option<String> {
    match msg.get("content") {
        Some(Value::String(s)) => Some(s.clone()),
        Some(Value::Array(parts)) => {
            let mut buf = String::new();
            for p in parts {
                if let Some(t) = p.get("text").and_then(Value::as_str) {
                    if !buf.is_empty() {
                        buf.push('\n');
                    }
                    buf.push_str(t);
                }
            }
            if buf.is_empty() {
                None
            } else {
                Some(buf)
            }
        }
        _ => None,
    }
}

pub fn truncate_utf8(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

pub fn slice_context_for_task(
    messages: &[Value],
    task: &DagTask,
    dep_outputs: &HashMap<String, String>,
) -> Vec<Value> {
    let mut sliced = Vec::new();

    // Keep system messages (trimmed safely on UTF-8 char boundary if huge)
    for msg in messages {
        if msg.get("role").and_then(Value::as_str) == Some("system") {
            if let Some(text) = message_text(msg) {
                let condensed = if text.len() > 2000 {
                    format!("{}...\n[system prompt sliced]", truncate_utf8(&text, 2000))
                } else {
                    text
                };
                sliced.push(json!({
                    "role": "system",
                    "content": condensed
                }));
            }
        }
    }

    // Slice user/assistant context: keep target file blocks in full, condense non-target file blocks to signatures
    let mut context_parts = Vec::new();
    for msg in messages {
        let role = msg.get("role").and_then(Value::as_str).unwrap_or("");
        if role != "user" && role != "assistant" {
            continue;
        }
        let Some(text) = message_text(msg) else {
            continue;
        };
        let sliced_text = slice_fenced_blocks(&text, &task.target_files);
        if !sliced_text.trim().is_empty() {
            context_parts.push(format!("[{role}]:\n{sliced_text}"));
        }
    }

    let mut task_prompt = String::new();
    if !context_parts.is_empty() {
        task_prompt.push_str("## Sliced Context\n");
        task_prompt.push_str(&context_parts.join("\n\n"));
        task_prompt.push_str("\n\n");
    }

    if !task.depends_on.is_empty() {
        let mut dep_section = String::new();
        for dep_id in &task.depends_on {
            if let Some(out) = dep_outputs.get(dep_id) {
                let preview: String = out.chars().take(1200).collect();
                dep_section.push_str(&format!("### Dependency `{dep_id}` output:\n{preview}\n\n"));
            }
        }
        if !dep_section.is_empty() {
            task_prompt.push_str("## Completed Dependencies\n");
            task_prompt.push_str(&dep_section);
        }
    }

    task_prompt.push_str(&format!(
        "## Assigned Subtask `{}` (tier: {})\nTarget files: {}\nInterface signature: {}\n\
         Engineering rules: (1) If target files are not shown above, call `read_file`/`search_files`/`list_files` first instead of guessing. \
         (2) Prefer surgical `apply_diff` over full-file rewrites. \
         (3) Verify with tests/lint/build and report concisely.\n\nInstructions:\n{}",
        task.id,
        task.model_tier.as_str(),
        if task.target_files.is_empty() {
            "(unspecified)".to_string()
        } else {
            task.target_files.join(", ")
        },
        if task.interface_signature.is_empty() {
            "(none)".to_string()
        } else {
            task.interface_signature.clone()
        },
        task.prompt
    ));

    sliced.push(json!({
        "role": "user",
        "content": task_prompt
    }));

    sliced
}

fn slice_fenced_blocks(text: &str, target_files: &[String]) -> String {
    let mut out = String::new();
    let mut in_block = false;
    let mut block_header = String::new();
    let mut block_body = String::new();

    for line in text.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("```") {
            if !in_block {
                in_block = true;
                block_header = line.to_string();
                block_body.clear();
            } else {
                in_block = false;
                let is_target = block_matches_targets(&block_header, &block_body, target_files);
                out.push_str(&block_header);
                out.push('\n');
                if is_target || target_files.is_empty() {
                    out.push_str(&block_body);
                } else {
                    let sigs = extract_signatures(&block_body);
                    if sigs.is_empty() {
                        out.push_str("// [non-target file omitted by context slicer]\n");
                    } else {
                        out.push_str(&sigs);
                        out.push_str("// [body omitted by context slicer]\n");
                    }
                }
                out.push_str(line);
                out.push('\n');
            }
            continue;
        }

        if in_block {
            block_body.push_str(line);
            block_body.push('\n');
        } else {
            out.push_str(line);
            out.push('\n');
        }
    }

    // Handle unclosed fence gracefully
    if in_block {
        out.push_str(&block_header);
        out.push('\n');
        out.push_str(&block_body);
    }

    out
}

fn block_matches_targets(header: &str, body: &str, target_files: &[String]) -> bool {
    let first_line = body.lines().next().unwrap_or("");
    for target in target_files {
        let basename = target
            .rsplit(['/', '\\'])
            .next()
            .unwrap_or(target.as_str());
        if header.contains(target.as_str())
            || header.contains(basename)
            || first_line.contains(target.as_str())
            || first_line.contains(basename)
        {
            return true;
        }
    }
    false
}

fn extract_signatures(code: &str) -> String {
    let mut sigs = String::new();
    for line in code.lines() {
        let t = line.trim_start();
        if t.starts_with("pub ")
            || t.starts_with("fn ")
            || t.starts_with("async fn ")
            || t.starts_with("struct ")
            || t.starts_with("enum ")
            || t.starts_with("trait ")
            || t.starts_with("impl ")
            || t.starts_with("export ")
            || t.starts_with("interface ")
            || t.starts_with("type ")
            || t.starts_with("class ")
            || t.starts_with("def ")
            || t.starts_with("async def ")
            || t.starts_with("function ")
            || t.starts_with("const ")
        {
            sigs.push_str(line);
            sigs.push('\n');
        }
    }
    sigs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_file_mentions_and_slices_non_target_blocks() {
        let big_unrelated_body = (0..60)
            .map(|i| format!("    let x_{i} = {i} * 2;"))
            .collect::<Vec<_>>()
            .join("\n");
        let content = format!(
            "Update src/auth.rs and src/routes.rs.\n\
             ```rust src/routes.rs\n// src/routes.rs\npub fn handle_login() {{\n{big_unrelated_body}\n}}\n```\n\
             ```rust src/auth.rs\n// src/auth.rs\npub fn verify_token(tok: &str) -> bool {{\n    !tok.is_empty()\n}}\n```"
        );
        let messages = vec![json!({"role": "user", "content": content})];
        let mentions = extract_file_mentions(&messages);
        assert!(mentions.contains(&"src/auth.rs".to_string()));
        assert!(mentions.contains(&"src/routes.rs".to_string()));

        let task = DagTask {
            id: "t_auth".to_string(),
            target_files: vec!["src/auth.rs".to_string()],
            interface_signature: "pub fn verify_token(tok: &str) -> bool".to_string(),
            depends_on: vec![],
            prompt: "Harden verify_token".to_string(),
            ..Default::default()
        };

        let sliced = slice_context_for_task(&messages, &task, &HashMap::new());
        let sliced_text = sliced.last().unwrap()["content"].as_str().unwrap();

        // Target file body is preserved in full
        assert!(sliced_text.contains("!tok.is_empty()"));
        // Non-target file keeps its signature but omits the 60-line body
        assert!(sliced_text.contains("pub fn handle_login()"));
        assert!(!sliced_text.contains("let x_42 = 42 * 2;"));
        assert!(sliced_text.contains("omitted by context slicer"));
        // Significant token/size savings
        assert!(sliced_text.len() < content.len());
    }

    #[test]
    fn slice_context_handles_multibyte_utf8_system_prompt_without_panic() {
        // 4-byte emoji repeated so byte index 2000 lands mid-character.
        let big_utf8 = "🚀".repeat(600); // 2400 bytes
        let messages = vec![
            json!({"role": "system", "content": big_utf8}),
            json!({"role": "user", "content": "edit src/a.rs"}),
        ];
        let task = DagTask {
            id: "t_utf8".to_string(),
            target_files: vec!["src/a.rs".to_string()],
            prompt: "update".to_string(),
            ..Default::default()
        };
        let sliced = slice_context_for_task(&messages, &task, &HashMap::new());
        let sys = sliced[0]["content"].as_str().unwrap();
        assert!(sys.contains("[system prompt sliced]"));
        assert!(sys.is_char_boundary(sys.len()));
    }
}
