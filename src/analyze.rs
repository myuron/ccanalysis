//! Aggregate transcripts into per-agent context window reports.

use std::path::Path;

use anyhow::{Context, Result};
use serde_json::Value;

use crate::locate::SessionFile;
use crate::parse::{Transcript, parse_transcript};

/// Window for models not known to have a 1M window.
pub const DEFAULT_CONTEXT_WINDOW: u64 = 200_000;
pub const EXTENDED_CONTEXT_WINDOW: u64 = 1_000_000;

/// Model families (after the `claude-` prefix) whose standard window is 1M.
const ONE_MILLION_FAMILIES: &[&str] = &[
    "fable", "mythos", "opus-5", "sonnet-5", "haiku-5", "opus-4-8", "opus-4-7", "opus-4-6",
    "sonnet-4-6",
];

/// Fields from a subagent's `agent-<id>.meta.json`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AgentMeta {
    pub agent_type: Option<String>,
    pub description: Option<String>,
    pub name: Option<String>,
}

#[derive(Debug, Clone)]
pub struct AgentReport {
    /// `"main"` for the main agent, otherwise the subagent id.
    pub id: String,
    pub meta: AgentMeta,
    pub transcript: Transcript,
}

#[derive(Debug, Clone)]
pub struct SessionReport {
    pub main: AgentReport,
    pub subagents: Vec<AgentReport>,
}

impl SessionReport {
    pub fn agents(&self) -> impl Iterator<Item = &AgentReport> {
        std::iter::once(&self.main).chain(&self.subagents)
    }
}

impl AgentReport {
    pub fn last_context(&self) -> u64 {
        self.transcript.turns.last().map_or(0, |t| t.context())
    }

    pub fn peak_context(&self) -> u64 {
        self.transcript.turns.iter().map(|t| t.context()).max().unwrap_or(0)
    }

    pub fn total_output(&self) -> u64 {
        self.transcript.turns.iter().map(|t| t.output).sum()
    }

    /// Model of the most recent call.
    pub fn model(&self) -> Option<&str> {
        self.transcript.turns.iter().rev().find_map(|t| t.model.as_deref())
    }

    /// Context window of this agent's model, unless `override_window` is given.
    pub fn context_window(&self, override_window: Option<u64>) -> u64 {
        context_window_for(self.model(), override_window)
    }

    /// Peak context as a percentage of the context window.
    pub fn peak_percent(&self, override_window: Option<u64>) -> f64 {
        let window = self.context_window(override_window);
        if window == 0 {
            return 0.0;
        }
        self.peak_context() as f64 * 100.0 / window as f64
    }
}

/// Context window size for a model id: `override_window` if given, 1M for ids
/// tagged `[1m]` or in a 1M family, otherwise [`DEFAULT_CONTEXT_WINDOW`].
pub fn context_window_for(model: Option<&str>, override_window: Option<u64>) -> u64 {
    if let Some(w) = override_window {
        return w;
    }
    let Some(model) = model.map(str::to_ascii_lowercase) else {
        return DEFAULT_CONTEXT_WINDOW;
    };
    let family = model.strip_prefix("claude-").unwrap_or(&model);
    if model.contains("[1m]") || ONE_MILLION_FAMILIES.iter().any(|f| family.starts_with(f)) {
        EXTENDED_CONTEXT_WINDOW
    } else {
        DEFAULT_CONTEXT_WINDOW
    }
}

pub fn parse_meta(json: &str) -> AgentMeta {
    let Ok(v) = serde_json::from_str::<Value>(json) else {
        return AgentMeta::default();
    };
    let s = |k: &str| v.get(k).and_then(Value::as_str).map(str::to_owned);
    AgentMeta {
        agent_type: s("agentType"),
        description: s("description"),
        name: s("name"),
    }
}

/// Load the main transcript and all subagent transcripts of a session.
/// Subagents are ordered by their first timestamp.
pub fn load_session(session: &SessionFile) -> Result<SessionReport> {
    let main = AgentReport {
        id: "main".into(),
        meta: AgentMeta::default(),
        transcript: read_transcript(&session.path)?,
    };
    let mut subagents = Vec::new();
    for path in session.subagent_files() {
        let stem = path.file_stem().unwrap_or_default().to_string_lossy();
        let id = stem.strip_prefix("agent-").unwrap_or(&stem).to_owned();
        let meta = std::fs::read_to_string(path.with_extension("meta.json"))
            .map(|s| parse_meta(&s))
            .unwrap_or_default();
        subagents.push(AgentReport { id, meta, transcript: read_transcript(&path)? });
    }
    subagents.sort_by(|a, b| a.transcript.first_timestamp.cmp(&b.transcript.first_timestamp));
    Ok(SessionReport { main, subagents })
}

fn read_transcript(path: &Path) -> Result<Transcript> {
    let content =
        std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    Ok(parse_transcript(&content))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::locate::list_sessions;
    use crate::parse::Turn;
    use std::fs;

    fn turn(ctx_read: u64, output: u64, model: &str) -> Turn {
        Turn {
            message_id: format!("m{ctx_read}"),
            model: Some(model.into()),
            cache_read: ctx_read,
            output,
            ..Default::default()
        }
    }

    fn report(turns: Vec<Turn>) -> AgentReport {
        AgentReport {
            id: "main".into(),
            meta: AgentMeta::default(),
            transcript: Transcript { turns, ..Default::default() },
        }
    }

    #[test]
    fn aggregates_last_peak_and_output() {
        let r = report(vec![turn(1000, 10, "a"), turn(50_000, 20, "a"), turn(3000, 5, "b")]);
        assert_eq!(r.last_context(), 3000);
        assert_eq!(r.peak_context(), 50_000);
        assert_eq!(r.total_output(), 35);
        assert_eq!(r.model(), Some("b"));
        assert!((r.peak_percent(Some(200_000)) - 25.0).abs() < 1e-9);
        assert_eq!(r.context_window(None), DEFAULT_CONTEXT_WINDOW, "unknown model");
    }

    #[test]
    fn empty_agent_reports_zero() {
        let r = report(vec![]);
        assert_eq!(r.last_context(), 0);
        assert_eq!(r.peak_context(), 0);
        assert_eq!(r.model(), None);
        assert_eq!(r.peak_percent(None), 0.0);
    }

    #[test]
    fn picks_context_window_from_model_id() {
        for m in [
            "claude-opus-5-5", "claude-opus-5", "claude-opus-4-8", "claude-opus-4-7",
            "claude-opus-4-6", "claude-sonnet-5-5", "claude-sonnet-5", "claude-sonnet-4-6",
            "claude-haiku-5-5", "claude-fable-5-2", "claude-mythos-5-1",
            "claude-sonnet-4-5[1m]", "claude-opus-5-5-fast",
        ] {
            assert_eq!(context_window_for(Some(m), None), 1_000_000, "{m}");
        }
        for m in [
            "claude-haiku-4-5", "claude-sonnet-4-5", "claude-opus-4-5", "claude-opus-4-1",
            "claude-3-7-sonnet", "something-else",
        ] {
            assert_eq!(context_window_for(Some(m), None), 200_000, "{m}");
        }
        assert_eq!(context_window_for(None, None), DEFAULT_CONTEXT_WINDOW);
    }

    #[test]
    fn explicit_window_overrides_model_table() {
        assert_eq!(context_window_for(Some("claude-opus-5-5"), Some(123)), 123);
        assert_eq!(context_window_for(None, Some(456)), 456);
    }

    #[test]
    fn parses_meta_json() {
        let m = parse_meta(
            r#"{"agentType":"general-purpose","description":"/code-review","name":"code-review","model":"x"}"#,
        );
        assert_eq!(m.agent_type.as_deref(), Some("general-purpose"));
        assert_eq!(m.description.as_deref(), Some("/code-review"));
        assert_eq!(m.name.as_deref(), Some("code-review"));
        assert_eq!(parse_meta("garbage"), AgentMeta::default());
    }

    fn assistant_line(id: &str, ts: &str, cache_read: u64) -> String {
        serde_json::json!({
            "type": "assistant", "timestamp": ts,
            "message": {"id": id, "model": "m", "usage": {"cache_read_input_tokens": cache_read}}
        })
        .to_string()
    }

    #[test]
    fn loads_main_and_subagents_with_meta() {
        let dir = tempfile::tempdir().unwrap();
        let sub = dir.path().join("s1/subagents");
        fs::create_dir_all(&sub).unwrap();
        fs::write(dir.path().join("s1.jsonl"), assistant_line("m", "2026-01-01T00:00:00Z", 10)).unwrap();
        // "b" starts earlier than "a", so it should come first.
        fs::write(sub.join("agent-a.jsonl"), assistant_line("x", "2026-01-01T00:00:09Z", 20)).unwrap();
        fs::write(sub.join("agent-b.jsonl"), assistant_line("y", "2026-01-01T00:00:05Z", 30)).unwrap();
        fs::write(sub.join("agent-a.meta.json"), r#"{"agentType":"Explore","description":"find"}"#).unwrap();

        let session = &list_sessions(dir.path()).unwrap()[0];
        let r = load_session(session).unwrap();
        assert_eq!(r.main.id, "main");
        assert_eq!(r.main.peak_context(), 10);
        let ids: Vec<_> = r.subagents.iter().map(|a| a.id.as_str()).collect();
        assert_eq!(ids, ["b", "a"]);
        assert_eq!(r.subagents[1].meta.agent_type.as_deref(), Some("Explore"));
        assert_eq!(r.subagents[0].meta, AgentMeta::default(), "missing meta is fine");
        assert_eq!(r.agents().count(), 3);
    }
}
