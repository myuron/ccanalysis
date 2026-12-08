//! Parse a Claude Code transcript (JSONL) into per-API-call usage records.

use std::collections::BTreeSet;

use serde_json::Value;

/// Token usage of one API call (one assistant message).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Turn {
    pub message_id: String,
    pub timestamp: Option<String>,
    pub model: Option<String>,
    /// Model Claude Code asked for (may carry a `[1m]` tag that `model` lacks).
    pub requested_model: Option<String>,
    /// Id of the `api-request` record that produced this call.
    pub request_ref: Option<String>,
    pub input: u64,
    pub cache_creation: u64,
    pub cache_read: u64,
    pub output: u64,
}

impl Turn {
    /// Prompt size sent to the model in this call, i.e. the context window in use.
    pub fn context(&self) -> u64 {
        self.input + self.cache_creation + self.cache_read
    }
}

/// Everything ccanalysis needs from one transcript file.
#[derive(Debug, Clone, Default)]
pub struct Transcript {
    pub session_id: Option<String>,
    pub cwd: Option<String>,
    pub git_branch: Option<String>,
    pub first_timestamp: Option<String>,
    pub last_timestamp: Option<String>,
    pub first_prompt: Option<String>,
    pub turns: Vec<Turn>,
    pub compactions: usize,
    /// Ids of `api-request` records sent with a `context-1m-*` beta header.
    pub one_m_beta_requests: BTreeSet<String>,
}

/// Parse JSONL content. Malformed lines and unknown record types are skipped.
pub fn parse_transcript(content: &str) -> Transcript {
    let mut t = Transcript::default();
    for line in content.lines() {
        let Ok(v) = serde_json::from_str::<Value>(line) else {
            continue;
        };
        if let Some(ts) = str_field(&v, "timestamp") {
            t.first_timestamp.get_or_insert_with(|| ts.clone());
            t.last_timestamp = Some(ts);
        }
        match v.get("type").and_then(Value::as_str) {
            Some("assistant") => record_assistant(&mut t, &v),
            Some("api-request") => record_api_request(&mut t, &v),
            Some("user") => {
                if t.first_prompt.is_none() {
                    t.first_prompt = prompt_text(&v);
                }
            }
            Some("system")
                if v.get("subtype").and_then(Value::as_str) == Some("compact_boundary") =>
            {
                t.compactions += 1;
            }
            _ => {}
        }
    }
    t
}

fn str_field(v: &Value, key: &str) -> Option<String> {
    v.get(key).and_then(Value::as_str).map(str::to_owned)
}

fn record_api_request(t: &mut Transcript, v: &Value) {
    let Some(params) = v.get("params") else { return };
    let Some(id) = str_field(v, "id") else { return };
    let has_1m_beta = params
        .get("betas")
        .and_then(Value::as_array)
        .is_some_and(|b| b.iter().filter_map(Value::as_str).any(|b| b.starts_with("context-1m")));
    if has_1m_beta {
        t.one_m_beta_requests.insert(id);
    }
}

fn record_assistant(t: &mut Transcript, v: &Value) {
    // Harness-made messages and API errors are not model calls.
    if v.get("isApiErrorMessage").and_then(Value::as_bool) == Some(true) {
        return;
    }
    let Some(msg) = v.get("message") else { return };
    if msg.get("model").and_then(Value::as_str) == Some("<synthetic>") {
        return;
    }
    let Some(usage) = msg.get("usage") else { return };
    let Some(id) = str_field(msg, "id") else { return };
    let n = |k: &str| usage.get(k).and_then(Value::as_u64).unwrap_or(0);
    let turn = Turn {
        message_id: id,
        timestamp: str_field(v, "timestamp"),
        model: str_field(msg, "model"),
        requested_model: str_field(v, "requestedModel"),
        request_ref: str_field(v, "requestRef"),
        input: n("input_tokens"),
        cache_creation: n("cache_creation_input_tokens"),
        cache_read: n("cache_read_input_tokens"),
        output: n("output_tokens"),
    };

    t.session_id = t.session_id.take().or_else(|| str_field(v, "sessionId"));
    t.cwd = t.cwd.take().or_else(|| str_field(v, "cwd"));
    t.git_branch = t.git_branch.take().or_else(|| str_field(v, "gitBranch"));

    // Content blocks of one response share a message id; keep its first
    // position and the latest (final) usage.
    match t.turns.iter_mut().rev().find(|x| x.message_id == turn.message_id) {
        Some(existing) => {
            let timestamp = existing.timestamp.take();
            *existing = Turn { timestamp, ..turn };
        }
        None => t.turns.push(turn),
    }
}

/// Text the user actually typed, or `None` for meta, tool results and
/// harness-injected messages (which start with an XML-ish tag).
fn prompt_text(v: &Value) -> Option<String> {
    if v.get("isMeta").and_then(Value::as_bool) == Some(true) {
        return None;
    }
    let content = v.get("message")?.get("content")?;
    let candidates: Vec<&str> = match content {
        Value::String(s) => vec![s.as_str()],
        Value::Array(blocks) => blocks
            .iter()
            .filter(|b| b.get("type").and_then(Value::as_str) == Some("text"))
            .filter_map(|b| b.get("text").and_then(Value::as_str))
            .collect(),
        _ => return None,
    };
    candidates
        .into_iter()
        .map(str::trim)
        .find(|s| !s.is_empty() && !s.starts_with('<'))
        .map(str::to_owned)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assistant(id: &str, ts: &str, input: u64, cc: u64, cr: u64, out: u64) -> String {
        serde_json::json!({
            "type": "assistant",
            "timestamp": ts,
            "sessionId": "s1",
            "cwd": "/w",
            "gitBranch": "main",
            "message": {
                "id": id,
                "model": "claude-opus-5-5",
                "role": "assistant",
                "usage": {
                    "input_tokens": input,
                    "cache_creation_input_tokens": cc,
                    "cache_read_input_tokens": cr,
                    "output_tokens": out
                }
            }
        })
        .to_string()
    }

    #[test]
    fn context_is_sum_of_input_kinds() {
        let t = Turn { input: 2, cache_creation: 30, cache_read: 100, output: 7, ..Default::default() };
        assert_eq!(t.context(), 132);
    }

    #[test]
    fn collects_turns_in_order_with_usage() {
        let log = [
            assistant("m1", "2026-01-01T00:00:01Z", 2, 100, 0, 10),
            assistant("m2", "2026-01-01T00:00:02Z", 3, 20, 100, 5),
        ]
        .join("\n");
        let t = parse_transcript(&log);
        assert_eq!(t.turns.len(), 2);
        assert_eq!(t.turns[0].message_id, "m1");
        assert_eq!(t.turns[0].context(), 102);
        assert_eq!(t.turns[1].context(), 123);
        assert_eq!(t.turns[1].model.as_deref(), Some("claude-opus-5-5"));
        assert_eq!(t.session_id.as_deref(), Some("s1"));
        assert_eq!(t.cwd.as_deref(), Some("/w"));
        assert_eq!(t.git_branch.as_deref(), Some("main"));
    }

    #[test]
    fn dedupes_content_blocks_sharing_a_message_id() {
        // One API response is written as several lines (one per content block).
        let log = [
            assistant("m1", "2026-01-01T00:00:01Z", 2, 31750, 0, 1),
            assistant("m1", "2026-01-01T00:00:02Z", 2, 31750, 0, 217),
            assistant("m2", "2026-01-01T00:00:03Z", 2, 3768, 31750, 138),
        ]
        .join("\n");
        let t = parse_transcript(&log);
        assert_eq!(t.turns.len(), 2);
        assert_eq!(t.turns[0].output, 217, "later line has the final usage");
    }

    #[test]
    fn skips_malformed_and_unrelated_lines() {
        let log = [
            "not json".to_string(),
            r#"{"type":"mode","mode":"normal"}"#.to_string(),
            r#"{"type":"assistant","message":{"id":"x"}}"#.to_string(),
            String::new(),
            assistant("m1", "2026-01-01T00:00:01Z", 1, 1, 1, 1),
        ]
        .join("\n");
        let t = parse_transcript(&log);
        assert_eq!(t.turns.len(), 1);
    }

    #[test]
    fn tracks_first_and_last_timestamps() {
        let log = [
            r#"{"type":"user","timestamp":"2026-01-01T00:00:00Z","message":{"role":"user","content":"hi"}}"#.to_string(),
            assistant("m1", "2026-01-01T00:00:05Z", 1, 1, 1, 1),
            r#"{"type":"system","subtype":"turn_duration","timestamp":"2026-01-01T00:00:09Z"}"#.to_string(),
        ]
        .join("\n");
        let t = parse_transcript(&log);
        assert_eq!(t.first_timestamp.as_deref(), Some("2026-01-01T00:00:00Z"));
        assert_eq!(t.last_timestamp.as_deref(), Some("2026-01-01T00:00:09Z"));
    }

    #[test]
    fn first_prompt_skips_meta_and_tagged_messages() {
        let log = [
            r#"{"type":"user","isMeta":true,"message":{"role":"user","content":"meta"}}"#,
            r#"{"type":"user","message":{"role":"user","content":"<local-command-stdout></local-command-stdout>"}}"#,
            r#"{"type":"user","message":{"role":"user","content":[{"type":"text","text":"<system-reminder>ctx</system-reminder>"},{"type":"text","text":"  レビューして\n"}]}}"#,
            r#"{"type":"user","message":{"role":"user","content":"second"}}"#,
        ]
        .join("\n");
        let t = parse_transcript(&log);
        assert_eq!(t.first_prompt.as_deref(), Some("レビューして"));
    }

    #[test]
    fn first_prompt_ignores_tool_results() {
        let log = [
            r#"{"type":"user","message":{"role":"user","content":[{"type":"tool_result","tool_use_id":"t","content":"out"}]}}"#,
            r#"{"type":"user","message":{"role":"user","content":"real"}}"#,
        ]
        .join("\n");
        assert_eq!(parse_transcript(&log).first_prompt.as_deref(), Some("real"));
    }

    #[test]
    fn skips_synthetic_and_api_error_messages() {
        let log = [
            assistant("m1", "2026-01-01T00:00:01Z", 2, 100, 0, 10),
            r#"{"type":"assistant","isApiErrorMessage":false,"timestamp":"2026-01-01T00:00:09Z","message":{"id":"syn","model":"<synthetic>","usage":{"input_tokens":0,"output_tokens":0}}}"#.to_string(),
            r#"{"type":"assistant","isApiErrorMessage":true,"message":{"id":"err","model":"claude-opus-5-5","usage":{"input_tokens":0}}}"#.to_string(),
        ]
        .join("\n");
        let t = parse_transcript(&log);
        let ids: Vec<_> = t.turns.iter().map(|x| x.message_id.as_str()).collect();
        assert_eq!(ids, ["m1"]);
        assert_eq!(t.last_timestamp.as_deref(), Some("2026-01-01T00:00:09Z"), "time still advances");
    }

    #[test]
    fn records_requested_model_and_request_ref() {
        let log = r#"{"type":"assistant","requestedModel":"claude-sonnet-4-6[1m]","requestRef":"r1","message":{"id":"m","model":"claude-sonnet-4-6","usage":{"input_tokens":1}}}"#;
        let t = parse_transcript(log);
        assert_eq!(t.turns[0].requested_model.as_deref(), Some("claude-sonnet-4-6[1m]"));
        assert_eq!(t.turns[0].request_ref.as_deref(), Some("r1"));
    }

    #[test]
    fn collects_request_ids_sent_with_1m_beta() {
        let log = [
            r#"{"type":"api-request","id":"r1","params":{"model":"claude-sonnet-4-6","betas":["context-management-2025-06-27","context-1m-2025-08-07"]}}"#,
            r#"{"type":"api-request","id":"r2","params":{"model":"claude-haiku-5-5","betas":["context-management-2025-06-27"]}}"#,
            r#"{"type":"api-request","id":"r3","params":{"model":"claude-opus-5-5"}}"#,
            r#"{"type":"api-request","params":{"betas":["context-1m-2025-08-07"]}}"#,
        ]
        .join("\n");
        let t = parse_transcript(&log);
        assert_eq!(t.one_m_beta_requests.iter().collect::<Vec<_>>(), ["r1"]);
    }

    #[test]
    fn counts_compaction_boundaries() {
        let log = [
            r#"{"type":"system","subtype":"compact_boundary"}"#,
            r#"{"type":"system","subtype":"turn_duration"}"#,
            r#"{"type":"system","subtype":"compact_boundary"}"#,
        ]
        .join("\n");
        assert_eq!(parse_transcript(&log).compactions, 2);
    }
}
