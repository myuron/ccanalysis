//! Decide each API call's context window from evidence in the session.
//!
//! Logs never record the window size, and Claude Code may run a model with a
//! smaller window than the API allows (e.g. Sonnet 4.6 at 200k), so the window
//! is resolved per model from the strongest evidence available.

use std::collections::BTreeSet;
use std::fmt;

use crate::parse::{Transcript, Turn};

pub const DEFAULT_CONTEXT_WINDOW: u64 = 200_000;
pub const EXTENDED_CONTEXT_WINDOW: u64 = 1_000_000;

/// Models confirmed to run with a 1M window in Claude Code without any tag
/// (observed above 200k in real logs).
const KNOWN_1M_MODELS: &[&str] = &["claude-opus-5-5"];

/// Why a window size was chosen, strongest first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindowSource {
    /// `--context-window` was given.
    Override,
    /// A `[1m]` model id or a `context-1m` beta header.
    Tagged,
    /// The model used more than 200k tokens somewhere in this session.
    Observed,
    /// The model is in [`KNOWN_1M_MODELS`].
    Known,
    /// No evidence of a larger window.
    Default,
}

impl fmt::Display for WindowSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            WindowSource::Override => "override",
            WindowSource::Tagged => "1m tag",
            WindowSource::Observed => "observed",
            WindowSource::Known => "known",
            WindowSource::Default => "default",
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Window {
    pub size: u64,
    pub source: WindowSource,
}

/// Per-model evidence of a 1M window, collected across every agent of a session.
#[derive(Debug, Clone, Default)]
pub struct WindowEvidence {
    tagged: BTreeSet<String>,
    observed: BTreeSet<String>,
}

/// Model id without the `[1m]` tag, lowercased, so tagged and plain ids match.
pub fn model_key(model: &str) -> String {
    let lower = model.to_ascii_lowercase();
    lower.strip_suffix("[1m]").unwrap_or(&lower).to_owned()
}

fn is_tagged(model: &str) -> bool {
    model.to_ascii_lowercase().ends_with("[1m]")
}

impl WindowEvidence {
    pub fn from_transcripts<'a>(transcripts: impl IntoIterator<Item = &'a Transcript>) -> Self {
        let mut ev = WindowEvidence::default();
        for t in transcripts {
            ev.tagged.extend(t.one_m_beta_models.iter().map(|m| model_key(m)));
            for turn in &t.turns {
                let Some(model) = turn.model.as_deref() else { continue };
                let key = model_key(model);
                let requested_tagged = turn.requested_model.as_deref().is_some_and(is_tagged);
                if is_tagged(model) || requested_tagged {
                    ev.tagged.insert(key.clone());
                }
                if turn.context() > DEFAULT_CONTEXT_WINDOW {
                    ev.observed.insert(key);
                }
            }
        }
        ev
    }

    /// Window for a call made with `model`.
    pub fn resolve(&self, model: Option<&str>, override_window: Option<u64>) -> Window {
        if let Some(size) = override_window {
            return Window { size, source: WindowSource::Override };
        }
        let one_m = |source| Window { size: EXTENDED_CONTEXT_WINDOW, source };
        let Some(model) = model else {
            return Window { size: DEFAULT_CONTEXT_WINDOW, source: WindowSource::Default };
        };
        let key = model_key(model);
        if is_tagged(model) || self.tagged.contains(&key) {
            one_m(WindowSource::Tagged)
        } else if self.observed.contains(&key) {
            one_m(WindowSource::Observed)
        } else if KNOWN_1M_MODELS.contains(&key.as_str()) {
            one_m(WindowSource::Known)
        } else {
            Window { size: DEFAULT_CONTEXT_WINDOW, source: WindowSource::Default }
        }
    }

    /// Window for one call.
    pub fn for_turn(&self, turn: &Turn, override_window: Option<u64>) -> Window {
        self.resolve(turn.model.as_deref(), override_window)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn turn(model: &str, requested: Option<&str>, ctx: u64) -> Turn {
        Turn {
            message_id: format!("{model}-{ctx}"),
            model: Some(model.into()),
            requested_model: requested.map(Into::into),
            cache_read: ctx,
            ..Default::default()
        }
    }

    fn transcript(turns: Vec<Turn>) -> Transcript {
        Transcript { turns, ..Default::default() }
    }

    fn w(size: u64, source: WindowSource) -> Window {
        Window { size, source }
    }

    #[test]
    fn model_key_strips_tag_and_case() {
        assert_eq!(model_key("claude-sonnet-4-6[1m]"), "claude-sonnet-4-6");
        assert_eq!(model_key("Claude-Opus-5-5[1M]"), "claude-opus-5-5");
        assert_eq!(model_key("claude-haiku-5-5"), "claude-haiku-5-5");
    }

    #[test]
    fn defaults_to_200k_without_evidence() {
        let ev = WindowEvidence::from_transcripts([&transcript(vec![turn("claude-sonnet-4-6", None, 150_000)])]);
        assert_eq!(ev.resolve(Some("claude-sonnet-4-6"), None), w(200_000, WindowSource::Default));
        assert_eq!(ev.resolve(Some("claude-haiku-5-5"), None), w(200_000, WindowSource::Default));
        assert_eq!(ev.resolve(None, None), w(200_000, WindowSource::Default));
    }

    #[test]
    fn known_models_use_1m() {
        let ev = WindowEvidence::default();
        assert_eq!(ev.resolve(Some("claude-opus-5-5"), None), w(1_000_000, WindowSource::Known));
    }

    #[test]
    fn observing_more_than_200k_proves_1m_for_that_model_only() {
        // Main agent ran sonnet-5-5 past 200k; a subagent used haiku-5-5.
        let main = transcript(vec![turn("claude-sonnet-5-5", None, 250_000)]);
        let sub = transcript(vec![turn("claude-haiku-5-5", None, 30_000)]);
        let ev = WindowEvidence::from_transcripts([&main, &sub]);
        assert_eq!(ev.resolve(Some("claude-sonnet-5-5"), None), w(1_000_000, WindowSource::Observed));
        assert_eq!(ev.resolve(Some("claude-haiku-5-5"), None), w(200_000, WindowSource::Default));
    }

    #[test]
    fn evidence_is_shared_across_agents() {
        // A subagent pushed sonnet-5-5 past 200k; the main agent's sonnet-5-5 calls
        // stayed small but ran on the same window.
        let main = transcript(vec![turn("claude-sonnet-5-5", None, 40_000)]);
        let sub = transcript(vec![turn("claude-sonnet-5-5", None, 210_000)]);
        let ev = WindowEvidence::from_transcripts([&main, &sub]);
        let main_turn = &main.turns[0];
        assert_eq!(ev.for_turn(main_turn, None).size, 1_000_000);
    }

    #[test]
    fn exactly_200k_is_not_evidence() {
        let ev = WindowEvidence::from_transcripts([&transcript(vec![turn("claude-sonnet-4-6", None, 200_000)])]);
        assert_eq!(ev.resolve(Some("claude-sonnet-4-6"), None).source, WindowSource::Default);
    }

    #[test]
    fn requested_model_tag_marks_the_actual_model() {
        let t = transcript(vec![turn("claude-sonnet-4-6", Some("claude-sonnet-4-6[1m]"), 10)]);
        let ev = WindowEvidence::from_transcripts([&t]);
        assert_eq!(ev.resolve(Some("claude-sonnet-4-6"), None), w(1_000_000, WindowSource::Tagged));
    }

    #[test]
    fn tagged_model_id_and_1m_beta_are_evidence() {
        let mut t = transcript(vec![turn("claude-sonnet-4-5[1m]", None, 10)]);
        t.one_m_beta_models.insert("claude-opus-4-5".into());
        let ev = WindowEvidence::from_transcripts([&t]);
        assert_eq!(ev.resolve(Some("claude-sonnet-4-5"), None).source, WindowSource::Tagged);
        assert_eq!(ev.resolve(Some("claude-sonnet-4-5[1m]"), None).source, WindowSource::Tagged);
        assert_eq!(ev.resolve(Some("claude-opus-4-5"), None).source, WindowSource::Tagged);
    }

    #[test]
    fn tag_beats_observation_and_known() {
        let t = transcript(vec![turn("claude-opus-5-5", Some("claude-opus-5-5[1m]"), 300_000)]);
        let ev = WindowEvidence::from_transcripts([&t]);
        assert_eq!(ev.resolve(Some("claude-opus-5-5"), None).source, WindowSource::Tagged);
    }

    #[test]
    fn override_wins() {
        let t = transcript(vec![turn("claude-opus-5-5", None, 300_000)]);
        let ev = WindowEvidence::from_transcripts([&t]);
        assert_eq!(ev.resolve(Some("claude-opus-5-5"), Some(123)), w(123, WindowSource::Override));
    }

    #[test]
    fn source_labels() {
        assert_eq!(WindowSource::Observed.to_string(), "observed");
        assert_eq!(WindowSource::Tagged.to_string(), "1m tag");
    }
}
