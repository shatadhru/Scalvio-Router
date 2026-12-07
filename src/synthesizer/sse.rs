use crate::synthesizer::{current_unix_secs, SynthesizedOutput};
use axum::body::Bytes;
use futures_util::Stream;
use serde_json::json;
use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::Duration;
use tokio::sync::mpsc;

pub const DEFAULT_HEARTBEAT_INTERVAL: Duration = Duration::from_secs(3);
const ARG_CHUNK_BYTES: usize = 256;

pub struct ByteChannelStream {
    rx: mpsc::Receiver<Result<Bytes, std::io::Error>>,
}

impl Stream for ByteChannelStream {
    type Item = Result<Bytes, std::io::Error>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.rx.poll_recv(cx)
    }
}

pub fn stream_with_heartbeat<F>(
    request_id: String,
    model: String,
    heartbeat_interval: Duration,
    pipeline_fut: F,
) -> ByteChannelStream
where
    F: Future<Output = Result<SynthesizedOutput, String>> + Send + 'static,
{
    let (tx, rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(32);

    tokio::spawn(async move {
        let created = current_unix_secs();
        let mut ticker = tokio::time::interval(heartbeat_interval);
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        // Consume immediate first tick so heartbeats fire at ~2s intervals while Stages 2-4 run.
        ticker.tick().await;

        tokio::pin!(pipeline_fut);
        let mut tick_count = 0u64;

        let result = loop {
            tokio::select! {
                _ = ticker.tick() => {
                    tick_count += 1;
                    let chunk = if tick_count == 1 {
                        format_reasoning_chunk(
                            &request_id,
                            &model,
                            created,
                            "Planning and decomposing task...\n",
                        )
                    } else if tick_count == 2 {
                        format_reasoning_chunk(
                            &request_id,
                            &model,
                            created,
                            "Verifying subtasks...\n",
                        )
                    } else {
                        ": keepalive\n\n".to_string()
                    };
                    if tx.send(Ok(Bytes::from(chunk))).await.is_err() {
                        return;
                    }
                }
                res = &mut pipeline_fut => {
                    break res;
                }
            }
        };

        match result {
            Ok(synth) => {
                for frame in render_synthesized_sse_frames(&request_id, &model, created, &synth) {
                    if tx.send(Ok(Bytes::from(frame))).await.is_err() {
                        return;
                    }
                }
            }
            Err(err_msg) => {
                let err_out = SynthesizedOutput {
                    content: Some(format!("Error: {err_msg}")),
                    tool_calls: Vec::new(),
                    usage: Default::default(),
                    finish_reason: "stop",
                };
                for frame in render_synthesized_sse_frames(&request_id, &model, created, &err_out) {
                    if tx.send(Ok(Bytes::from(frame))).await.is_err() {
                        return;
                    }
                }
            }
        }
    });

    ByteChannelStream { rx }
}

pub fn format_reasoning_chunk(id: &str, model: &str, created: u64, reasoning: &str) -> String {
    let payload = json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": {
                "reasoning_content": reasoning
            },
            "finish_reason": null
        }]
    });
    format!("data: {payload}\n\n")
}

pub fn render_synthesized_sse_frames(
    id: &str,
    model: &str,
    created: u64,
    out: &SynthesizedOutput,
) -> Vec<String> {
    let mut frames = Vec::new();

    // 1. Initial assistant role delta
    let role_chunk = json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": { "role": "assistant" },
            "finish_reason": null
        }]
    });
    frames.push(format!("data: {role_chunk}\n\n"));

    // 2. Content delta (if any)
    if let Some(content) = &out.content {
        for slice in split_utf8_chunks(content, ARG_CHUNK_BYTES) {
            let chunk = json!({
                "id": id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{
                    "index": 0,
                    "delta": { "content": slice },
                    "finish_reason": null
                }]
            });
            frames.push(format!("data: {chunk}\n\n"));
        }
    }

    // 3. Tool calls deltas (if any)
    for (idx, tc) in out.tool_calls.iter().enumerate() {
        let start_chunk = json!({
            "id": id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "delta": {
                    "tool_calls": [{
                        "index": idx,
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": ""
                        }
                    }]
                },
                "finish_reason": null
            }]
        });
        frames.push(format!("data: {start_chunk}\n\n"));

        for arg_slice in split_utf8_chunks(&tc.arguments, ARG_CHUNK_BYTES) {
            let arg_chunk = json!({
                "id": id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{
                    "index": 0,
                    "delta": {
                        "tool_calls": [{
                            "index": idx,
                            "function": {
                                "arguments": arg_slice
                            }
                        }]
                    },
                    "finish_reason": null
                }]
            });
            frames.push(format!("data: {arg_chunk}\n\n"));
        }
    }

    // 4. Finish reason chunk
    let finish_chunk = json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": {},
            "finish_reason": out.finish_reason
        }]
    });
    frames.push(format!("data: {finish_chunk}\n\n"));

    // 5. Usage chunk
    let usage_chunk = json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [],
        "usage": {
            "prompt_tokens": out.usage.prompt_tokens,
            "completion_tokens": out.usage.completion_tokens,
            "total_tokens": out.usage.total_tokens
        }
    });
    frames.push(format!("data: {usage_chunk}\n\n"));

    // 6. Terminal [DONE]
    frames.push("data: [DONE]\n\n".to_string());
    frames
}

fn split_utf8_chunks(s: &str, max_bytes: usize) -> Vec<&str> {
    if s.is_empty() {
        return Vec::new();
    }
    let limit = max_bytes.max(1);
    let mut chunks = Vec::new();
    let mut start = 0;
    while start < s.len() {
        let mut end = (start.saturating_add(limit)).min(s.len());
        while end > start && !s.is_char_boundary(end) {
            end -= 1;
        }
        if end == start {
            end = s[start..]
                .chars()
                .next()
                .map_or(s.len(), |c| start + c.len_utf8());
        }
        chunks.push(&s[start..end]);
        start = end;
    }
    chunks
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synthesizer::{ToolCallItem, UsageInfo};
    use futures_util::StreamExt;

    #[test]
    fn renders_openai_tool_calls_sse_frames_with_usage_and_done() {
        let out = SynthesizedOutput {
            content: None,
            tool_calls: vec![ToolCallItem {
                id: "call_1".to_string(),
                name: "apply_diff".to_string(),
                arguments: r#"{"path":"src/main.rs","diff":"--- a\n+++ b\n@@ -1 +1 @@\n-old\n+new"}"#.to_string(),
            }],
            usage: UsageInfo {
                prompt_tokens: 100,
                completion_tokens: 40,
                total_tokens: 140,
            },
            finish_reason: "tool_calls",
        };

        let frames = render_synthesized_sse_frames("chatcmpl-1", "kilorouter-auto", 123, &out);
        let joined = frames.concat();

        assert!(joined.contains(r#""role":"assistant""#));
        assert!(joined.contains(r#""name":"apply_diff""#));
        assert!(joined.contains(r#""finish_reason":"tool_calls""#));
        assert!(joined.contains(r#""total_tokens":140"#));
        assert!(joined.ends_with("data: [DONE]\n\n"));
    }

    #[tokio::test]
    async fn emits_reasoning_heartbeat_while_pipeline_runs() {
        let mut stream = stream_with_heartbeat(
            "chatcmpl-hb".to_string(),
            "kilorouter-pro".to_string(),
            Duration::from_millis(25),
            async {
                tokio::time::sleep(Duration::from_millis(80)).await;
                Ok(SynthesizedOutput {
                    content: Some("done".to_string()),
                    tool_calls: Vec::new(),
                    usage: UsageInfo {
                        prompt_tokens: 10,
                        completion_tokens: 5,
                        total_tokens: 15,
                    },
                    finish_reason: "stop",
                })
            },
        );

        let mut all = String::new();
        while let Some(item) = stream.next().await {
            let bytes = item.unwrap();
            all.push_str(&String::from_utf8_lossy(&bytes));
        }

        assert!(all.contains("reasoning_content"));
        assert!(all.contains("Planning and decomposing task"));
        assert!(all.contains(r#""content":"done""#));
        assert!(all.contains("data: [DONE]"));
    }

    #[tokio::test]
    async fn heartbeat_deduplicates_phase_messages_and_emits_sse_keepalive() {
        let mut stream = stream_with_heartbeat(
            "chatcmpl-dedup".to_string(),
            "kilorouter-pro".to_string(),
            Duration::from_millis(15),
            async {
                tokio::time::sleep(Duration::from_millis(130)).await;
                Ok(SynthesizedOutput {
                    content: Some("ok".to_string()),
                    tool_calls: Vec::new(),
                    usage: UsageInfo::default(),
                    finish_reason: "stop",
                })
            },
        );

        let mut all = String::new();
        while let Some(item) = stream.next().await {
            let bytes = item.unwrap();
            all.push_str(&String::from_utf8_lossy(&bytes));
        }

        assert_eq!(all.matches("Planning and decomposing task").count(), 1);
        assert_eq!(all.matches("Verifying subtasks").count(), 1);
        assert!(all.contains(": keepalive\n\n"));
        assert!(all.contains("data: [DONE]"));
    }

    #[test]
    fn split_utf8_chunks_handles_multibyte_and_small_limits() {
        let text = "a🚀b🦀c";
        let chunks = split_utf8_chunks(text, 2);
        assert_eq!(chunks.concat(), text);
        assert!(chunks.len() >= 4);

        let zero_limit = split_utf8_chunks("🚀x", 0);
        assert_eq!(zero_limit, vec!["🚀", "x"]);
    }
}
