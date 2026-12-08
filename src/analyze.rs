//! Aggregate transcripts into per-agent context window reports.

use std::path::Path;

use anyhow::{Context, Result};
use serde_json::Value;

use crate::locate::SessionFile;
use crate::parse::{Transcript, parse_transcript};
use crate::window::{Window, WindowEvidence};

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

    /// Window evidence gathered from every agent of the session.
    pub fn window_evidence(&self) -> WindowEvidence {
        WindowEvidence::from_transcripts(self.agents().map(|a| &a.transcript))
    }
}

/// One call's context usage against its own model's window.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CallUsage {
    /// Index into the agent's turns.
    pub turn: usize,
    pub context: u64,
    pub window: Window,
    pub percent: f64,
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

    /// Distinct models in order of first use.
    pub fn models(&self) -> Vec<&str> {
        let mut models: Vec<&str> = Vec::new();
        for m in self.transcript.turns.iter().filter_map(|t| t.model.as_deref()) {
            if !models.contains(&m) {
                models.push(m);
            }
        }
        models
    }

    /// Context usage of each call against that call's own model's window.
    pub fn usages(&self, evidence: &WindowEvidence, override_window: Option<u64>) -> Vec<CallUsage> {
        self.transcript
            .turns
            .iter()
            .enumerate()
            .map(|(turn, t)| {
                let window = evidence.for_turn(t, override_window);
                let percent = if window.size == 0 {
                    0.0
                } else {
                    t.context() as f64 * 100.0 / window.size as f64
                };
                CallUsage { turn, context: t.context(), window, percent }
            })
            .collect()
    }

    /// The call with the highest window usage; `None` for an agent without calls.
    pub fn peak_usage(
        &self,
        evidence: &WindowEvidence,
        override_window: Option<u64>,
    ) -> Option<CallUsage> {
        self.usages(evidence, override_window)
            .into_iter()
            .reduce(|best, u| if u.percent > best.percent { u } else { best })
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
    }

    #[test]
    fn lists_distinct_models_in_order() {
        let r = report(vec![
            turn(1, 0, "claude-opus-5-5"),
            turn(2, 0, "claude-sonnet-4-6"),
            turn(3, 0, "claude-opus-5-5"),
        ]);
        assert_eq!(r.models(), ["claude-opus-5-5", "claude-sonnet-4-6"]);
    }

    #[test]
    fn empty_agent_has_no_peak() {
        let r = report(vec![]);
        assert_eq!(r.last_context(), 0);
        assert_eq!(r.peak_context(), 0);
        assert!(r.models().is_empty());
        assert_eq!(r.peak_usage(&WindowEvidence::default(), None), None);
    }

    #[test]
    fn peak_usage_uses_each_calls_own_model_window() {
        // /model switched mid-session: opus-5-5 (1M) at 300k = 30%,
        // then sonnet-4-6 (200k) at 120k = 60%. Peak % is the sonnet call.
        let r = report(vec![turn(300_000, 0, "claude-opus-5-5"), turn(120_000, 0, "claude-sonnet-4-6")]);
        let s = SessionReport { main: r, subagents: vec![] };
        let ev = s.window_evidence();
        let peak = s.main.peak_usage(&ev, None).unwrap();
        assert_eq!(peak.turn, 1);
        assert_eq!(peak.context, 120_000);
        assert_eq!(peak.window.size, 200_000);
        assert!((peak.percent - 60.0).abs() < 1e-9);
        assert_eq!(s.main.peak_context(), 300_000, "absolute peak is still the opus call");

        let per_call: Vec<f64> = s.main.usages(&ev, None).iter().map(|u| u.percent).collect();
        assert_eq!(per_call.len(), 2);
        assert!((per_call[0] - 30.0).abs() < 1e-9);
    }

    #[test]
    fn subagent_evidence_applies_to_main_agent() {
        // A subagent pushed sonnet-5-5 past 200k, proving its 1M window.
        let main = report(vec![turn(100_000, 0, "claude-sonnet-5-5")]);
        let mut sub = report(vec![turn(250_000, 0, "claude-sonnet-5-5")]);
        sub.id = "a1".into();
        let s = SessionReport { main, subagents: vec![sub] };
        let peak = s.main.peak_usage(&s.window_evidence(), None).unwrap();
        assert_eq!(peak.window.size, 1_000_000);
        assert!((peak.percent - 10.0).abs() < 1e-9);
    }

    #[test]
    fn override_applies_to_every_call() {
        let r = report(vec![turn(50_000, 0, "claude-opus-5-5")]);
        let s = SessionReport { main: r, subagents: vec![] };
        let peak = s.main.peak_usage(&s.window_evidence(), Some(100_000)).unwrap();
        assert!((peak.percent - 50.0).abs() < 1e-9);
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
