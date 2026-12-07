pub mod sse;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ToolCallItem {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct UsageInfo {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub total_tokens: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SynthesizedOutput {
    pub content: Option<String>,
    pub tool_calls: Vec<ToolCallItem>,
    pub usage: UsageInfo,
    pub finish_reason: &'static str,
}

pub fn extract_allowed_tool_names(payload: &Value) -> Vec<String> {
    payload
        .get("tools")
        .and_then(Value::as_array)
        .map(|tools| {
            tools
                .iter()
                .filter_map(|t| {
                    t.get("function")
                        .and_then(|f| f.get("name"))
                        .and_then(Value::as_str)
                        .map(ToString::to_string)
                })
                .collect()
        })
        .unwrap_or_default()
}

pub fn parse_worker_response(body: &Value) -> SynthesizedOutput {
    let usage = UsageInfo {
        prompt_tokens: body
            .pointer("/usage/prompt_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        completion_tokens: body
            .pointer("/usage/completion_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        total_tokens: body
            .pointer("/usage/total_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0),
    };

    let msg = body.pointer("/choices/0/message");
    let content = msg
        .and_then(crate::planner::slicer::message_text)
        .filter(|s| !s.is_empty());

    let mut tool_calls = Vec::new();
    if let Some(tcs) = msg
        .and_then(|m| m.get("tool_calls"))
        .and_then(Value::as_array)
    {
        for (idx, tc) in tcs.iter().enumerate() {
            let id = tc
                .get("id")
                .and_then(Value::as_str)
                .map(ToString::to_string)
                .unwrap_or_else(|| format!("call_kilo_{idx}"));
            let name = tc
                .pointer("/function/name")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let arguments = match tc.pointer("/function/arguments") {
                Some(Value::String(s)) => s.clone(),
                Some(other) => other.to_string(),
                None => "{}".to_string(),
            };
            if !name.is_empty() {
                tool_calls.push(ToolCallItem {
                    id,
                    name,
                    arguments,
                });
            }
        }
    }

    let finish_reason = if !tool_calls.is_empty() {
        "tool_calls"
    } else {
        "stop"
    };

    SynthesizedOutput {
        content,
        tool_calls,
        usage,
        finish_reason,
    }
}

pub fn aggregate_dag_outputs(outputs: &[SynthesizedOutput]) -> SynthesizedOutput {
    let mut all_tool_calls = Vec::new();
    let mut content_parts = Vec::new();
    let mut usage = UsageInfo::default();

    for (wave_idx, out) in outputs.iter().enumerate() {
        usage.prompt_tokens = usage.prompt_tokens.saturating_add(out.usage.prompt_tokens);
        usage.completion_tokens = usage
            .completion_tokens
            .saturating_add(out.usage.completion_tokens);
        usage.total_tokens = usage.total_tokens.saturating_add(out.usage.total_tokens);

        for (tc_idx, tc) in out.tool_calls.iter().enumerate() {
            all_tool_calls.push(ToolCallItem {
                id: if tc.id.is_empty() {
                    format!("call_dag_{wave_idx}_{tc_idx}")
                } else {
                    tc.id.clone()
                },
                name: tc.name.clone(),
                arguments: tc.arguments.clone(),
            });
        }
        if let Some(c) = &out.content {
            if !c.trim().is_empty() {
                content_parts.push(c.trim().to_string());
            }
        }
    }

    let finish_reason = if !all_tool_calls.is_empty() {
        "tool_calls"
    } else {
        "stop"
    };

    let content = if content_parts.is_empty() {
        None
    } else {
        Some(content_parts.join("\n\n"))
    };

    SynthesizedOutput {
        content,
        tool_calls: all_tool_calls,
        usage,
        finish_reason,
    }
}

pub fn build_non_stream_response(id: &str, model: &str, out: &SynthesizedOutput) -> Value {
    let mut message = serde_json::Map::new();
    message.insert("role".to_string(), Value::String("assistant".to_string()));

    if !out.tool_calls.is_empty() {
        let tc_json: Vec<Value> = out
            .tool_calls
            .iter()
            .map(|tc| {
                json!({
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": tc.arguments
                    }
                })
            })
            .collect();
        message.insert("tool_calls".to_string(), Value::Array(tc_json));
        if let Some(c) = &out.content {
            message.insert("content".to_string(), Value::String(c.clone()));
        } else {
            message.insert("content".to_string(), Value::Null);
        }
    } else {
        message.insert(
            "content".to_string(),
            Value::String(out.content.clone().unwrap_or_default()),
        );
    }

    json!({
        "id": id,
        "object": "chat.completion",
        "created": current_unix_secs(),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": Value::Object(message),
                "finish_reason": out.finish_reason
            }
        ],
        "usage": {
            "prompt_tokens": out.usage.prompt_tokens,
            "completion_tokens": out.usage.completion_tokens,
            "total_tokens": out.usage.total_tokens
        }
    })
}

pub fn current_unix_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}
