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
    /// This call used a `[1m]` model id or a `context-1m` beta header.
    Tagged,
    /// An untagged call of this model used more than 200k tokens in this session.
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

/// Evidence of 1M windows collected across every agent of a session.
///
/// A `[1m]` tag or a `context-1m` beta applies to its own call only. Usage
/// above 200k by an untagged call proves the plain model runs at 1M, and that
/// applies to every untagged call of the model in the session.
#[derive(Debug, Clone, Default)]
pub struct WindowEvidence {
    /// `api-request` ids sent with a `context-1m` beta header.
    one_m_beta_requests: BTreeSet<String>,
    /// Model keys whose untagged calls exceeded 200k.
    observed: BTreeSet<String>,
}

/// Model id without the `[1m]` tag or a trailing `-YYYYMMDD` date, lowercased,
/// so tagged, dated and plain ids match.
pub fn model_key(model: &str) -> String {
    let lower = model.to_ascii_lowercase();
    let base = lower.strip_suffix("[1m]").unwrap_or(&lower);
    match base.rsplit_once('-') {
        Some((stem, date)) if date.len() == 8 && date.bytes().all(|c| c.is_ascii_digit()) => {
            stem.to_owned()
        }
        _ => base.to_owned(),
    }
}

fn has_tag(model: &str) -> bool {
    model.to_ascii_lowercase().ends_with("[1m]")
}

impl WindowEvidence {
    pub fn from_transcripts<'a>(transcripts: impl IntoIterator<Item = &'a Transcript>) -> Self {
        let transcripts: Vec<&Transcript> = transcripts.into_iter().collect();
        let mut ev = WindowEvidence::default();
        for t in &transcripts {
            ev.one_m_beta_requests.extend(t.one_m_beta_requests.iter().cloned());
        }
        for t in &transcripts {
            for turn in &t.turns {
                let Some(model) = turn.model.as_deref() else { continue };
                if turn.context() > DEFAULT_CONTEXT_WINDOW && !ev.is_tagged(turn) {
                    ev.observed.insert(model_key(model));
                }
            }
        }
        ev
    }

    /// Whether this call itself asked for the 1M window. A tag on the requested
    /// model counts only when that model actually served the call (not a fallback).
    fn is_tagged(&self, turn: &Turn) -> bool {
        let Some(model) = turn.model.as_deref() else { return false };
        let requested_tagged = turn
            .requested_model
            .as_deref()
            .is_some_and(|r| has_tag(r) && model_key(r) == model_key(model));
        let beta = turn
            .request_ref
            .as_ref()
            .is_some_and(|r| self.one_m_beta_requests.contains(r));
        has_tag(model) || requested_tagged || beta
    }

    /// Window for one call.
    pub fn for_turn(&self, turn: &Turn, override_window: Option<u64>) -> Window {
        if let Some(size) = override_window {
            return Window { size, source: WindowSource::Override };
        }
        let one_m = |source| Window { size: EXTENDED_CONTEXT_WINDOW, source };
        let Some(model) = turn.model.as_deref() else {
            return Window { size: DEFAULT_CONTEXT_WINDOW, source: WindowSource::Default };
        };
        let key = model_key(model);
        if self.is_tagged(turn) {
            one_m(WindowSource::Tagged)
        } else if self.observed.contains(&key) {
            one_m(WindowSource::Observed)
        } else if KNOWN_1M_MODELS.contains(&key.as_str()) {
            one_m(WindowSource::Known)
        } else {
            Window { size: DEFAULT_CONTEXT_WINDOW, source: WindowSource::Default }
        }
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

    fn window_of(ev: &WindowEvidence, t: &Turn) -> Window {
        ev.for_turn(t, None)
    }

    #[test]
    fn model_key_strips_tag_case_and_date() {
        assert_eq!(model_key("claude-sonnet-4-6[1m]"), "claude-sonnet-4-6");
        assert_eq!(model_key("Claude-Opus-5-5[1M]"), "claude-opus-5-5");
        assert_eq!(model_key("claude-opus-5-5-20261201"), "claude-opus-5-5");
        assert_eq!(model_key("claude-haiku-5-5"), "claude-haiku-5-5");
        assert_eq!(model_key("claude-3-5-sonnet-latest"), "claude-3-5-sonnet-latest");
    }

    #[test]
    fn defaults_to_200k_without_evidence() {
        let t = transcript(vec![turn("claude-sonnet-4-6", None, 150_000)]);
        let ev = WindowEvidence::from_transcripts([&t]);
        assert_eq!(window_of(&ev, &t.turns[0]), w(200_000, WindowSource::Default));
        let no_model = Turn::default();
        assert_eq!(window_of(&ev, &no_model), w(200_000, WindowSource::Default));
    }

    #[test]
    fn known_models_use_1m_even_with_date_suffix() {
        let ev = WindowEvidence::default();
        let plain = turn("claude-opus-5-5", None, 1);
        let dated = turn("claude-opus-5-5-20261201", None, 1);
        assert_eq!(window_of(&ev, &plain), w(1_000_000, WindowSource::Known));
        assert_eq!(window_of(&ev, &dated), w(1_000_000, WindowSource::Known));
    }

    #[test]
    fn observing_more_than_200k_proves_1m_for_that_model_only() {
        let main = transcript(vec![turn("claude-sonnet-5-5", None, 250_000)]);
        let sub = transcript(vec![turn("claude-haiku-5-5", None, 30_000)]);
        let ev = WindowEvidence::from_transcripts([&main, &sub]);
        assert_eq!(window_of(&ev, &main.turns[0]), w(1_000_000, WindowSource::Observed));
        assert_eq!(window_of(&ev, &sub.turns[0]), w(200_000, WindowSource::Default));
    }

    #[test]
    fn observation_is_shared_across_agents() {
        let main = transcript(vec![turn("claude-sonnet-5-5", None, 40_000)]);
        let sub = transcript(vec![turn("claude-sonnet-5-5", None, 210_000)]);
        let ev = WindowEvidence::from_transcripts([&main, &sub]);
        assert_eq!(window_of(&ev, &main.turns[0]), w(1_000_000, WindowSource::Observed));
    }

    #[test]
    fn exactly_200k_is_not_evidence() {
        let t = transcript(vec![turn("claude-sonnet-4-6", None, 200_000)]);
        let ev = WindowEvidence::from_transcripts([&t]);
        assert_eq!(window_of(&ev, &t.turns[0]).source, WindowSource::Default);
    }

    #[test]
    fn tag_applies_to_its_own_call_only() {
        // /model sonnet (200k), then /model sonnet[1m] in the same session.
        let t = transcript(vec![
            turn("claude-sonnet-4-6", None, 150_000),
            turn("claude-sonnet-4-6", Some("claude-sonnet-4-6[1m]"), 400_000),
        ]);
        let ev = WindowEvidence::from_transcripts([&t]);
        assert_eq!(window_of(&ev, &t.turns[0]), w(200_000, WindowSource::Default));
        assert_eq!(window_of(&ev, &t.turns[1]), w(1_000_000, WindowSource::Tagged));
    }

    #[test]
    fn tagged_calls_over_200k_are_not_evidence_for_untagged_calls() {
        // The 400k call above must not turn the plain sonnet call into "observed".
        let t = transcript(vec![
            turn("claude-sonnet-4-6", Some("claude-sonnet-4-6[1m]"), 400_000),
            turn("claude-sonnet-4-6", None, 100_000),
        ]);
        let ev = WindowEvidence::from_transcripts([&t]);
        assert_eq!(window_of(&ev, &t.turns[1]).source, WindowSource::Default);
    }

    #[test]
    fn tagged_model_id_counts_for_its_call() {
        let t = transcript(vec![turn("claude-sonnet-4-5[1m]", None, 10)]);
        let ev = WindowEvidence::from_transcripts([&t]);
        assert_eq!(window_of(&ev, &t.turns[0]).source, WindowSource::Tagged);
    }

    #[test]
    fn fallback_to_another_model_ignores_the_requested_tag() {
        // opus-4-5[1m] was requested but sonnet-4-6 answered.
        let t = transcript(vec![turn("claude-sonnet-4-6", Some("claude-opus-4-5[1m]"), 10)]);
        let ev = WindowEvidence::from_transcripts([&t]);
        assert_eq!(window_of(&ev, &t.turns[0]).source, WindowSource::Default);
    }

    #[test]
    fn one_m_beta_marks_the_matching_call() {
        let mut first = turn("claude-sonnet-4-5", None, 10);
        first.request_ref = Some("r1".into());
        let mut second = turn("claude-sonnet-4-5", None, 10);
        second.request_ref = Some("r2".into());
        let mut t = transcript(vec![first, second]);
        t.one_m_beta_requests.insert("r1".into());
        let ev = WindowEvidence::from_transcripts([&t]);
        assert_eq!(window_of(&ev, &t.turns[0]).source, WindowSource::Tagged);
        assert_eq!(window_of(&ev, &t.turns[1]).source, WindowSource::Default);
    }

    #[test]
    fn override_wins() {
        let t = transcript(vec![turn("claude-opus-5-5", Some("claude-opus-5-5[1m]"), 300_000)]);
        let ev = WindowEvidence::from_transcripts([&t]);
        assert_eq!(ev.for_turn(&t.turns[0], Some(123)), w(123, WindowSource::Override));
    }

    #[test]
    fn source_labels() {
        assert_eq!(WindowSource::Observed.to_string(), "observed");
        assert_eq!(WindowSource::Tagged.to_string(), "1m tag");
    }
}
