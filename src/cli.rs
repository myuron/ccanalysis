//! Command-line arguments and session selection.

use std::path::PathBuf;

use anyhow::{Result, bail};
use clap::Parser;

use crate::locate::SessionFile;

/// Show context window usage of the main agent and subagents in a Claude Code session.
#[derive(Debug, Parser)]
#[command(version, about)]
pub struct Args {
    /// Session id (or a unique prefix) to analyze instead of choosing interactively.
    #[arg(short, long, conflicts_with = "latest")]
    pub session: Option<String>,

    /// Analyze the most recently updated session.
    #[arg(short, long)]
    pub latest: bool,

    /// Override the context window used for the percentage
    /// (default: inferred per call from its model and evidence in the session).
    #[arg(short = 'w', long, value_parser = clap::value_parser!(u64).range(1..))]
    pub context_window: Option<u64>,

    /// Also print a per-call table for every agent.
    #[arg(short, long)]
    pub turns: bool,

    /// Working directory whose sessions to list (default: current directory).
    #[arg(short = 'C', long)]
    pub dir: Option<PathBuf>,
}

/// How the session to analyze is decided.
#[derive(Debug, PartialEq, Eq)]
pub enum Selection {
    /// Index into the session list.
    Index(usize),
    /// Ask the user.
    Prompt,
}

/// Decide which session to analyze from the flags. `sessions` is newest first.
pub fn select(sessions: &[SessionFile], session: Option<&str>, latest: bool) -> Result<Selection> {
    if sessions.is_empty() {
        bail!("no sessions found for this directory");
    }
    if let Some(wanted) = session {
        if let Some(i) = sessions.iter().position(|s| s.id == wanted) {
            return Ok(Selection::Index(i));
        }
        let matches: Vec<usize> = (0..sessions.len())
            .filter(|&i| sessions[i].id.starts_with(wanted))
            .collect();
        return match matches.as_slice() {
            [i] => Ok(Selection::Index(*i)),
            [] => bail!("session {wanted:?} not found"),
            many => bail!("session prefix {wanted:?} is ambiguous ({} matches)", many.len()),
        };
    }
    Ok(if latest { Selection::Index(0) } else { Selection::Prompt })
}

/// Claude Code's config directory: `$CLAUDE_CONFIG_DIR`, else `~/.claude`.
pub fn claude_home() -> Result<PathBuf> {
    if let Some(dir) = std::env::var_os("CLAUDE_CONFIG_DIR") {
        return Ok(PathBuf::from(dir));
    }
    match dirs::home_dir() {
        Some(home) => Ok(home.join(".claude")),
        None => bail!("could not determine the home directory"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::SystemTime;

    fn sessions(ids: &[&str]) -> Vec<SessionFile> {
        ids.iter()
            .map(|id| SessionFile {
                id: (*id).into(),
                path: PathBuf::from(format!("/p/{id}.jsonl")),
                modified: SystemTime::UNIX_EPOCH,
            })
            .collect()
    }

    #[test]
    fn prompts_without_flags() {
        let s = sessions(&["a", "b"]);
        assert_eq!(select(&s, None, false).unwrap(), Selection::Prompt);
    }

    #[test]
    fn latest_picks_first() {
        let s = sessions(&["new", "old"]);
        assert_eq!(select(&s, None, true).unwrap(), Selection::Index(0));
    }

    #[test]
    fn session_matches_exact_id_or_unique_prefix() {
        let s = sessions(&["405cfaab-1", "8a58d5c7-2", "8a58ffff-3"]);
        assert_eq!(select(&s, Some("8a58d5c7-2"), false).unwrap(), Selection::Index(1));
        assert_eq!(select(&s, Some("405c"), false).unwrap(), Selection::Index(0));
    }

    #[test]
    fn session_errors_on_ambiguous_or_unknown() {
        let s = sessions(&["8a58d5c7-2", "8a58ffff-3"]);
        let err = select(&s, Some("8a58"), false).unwrap_err().to_string();
        assert!(err.contains("ambiguous"), "{err}");
        let err = select(&s, Some("zzz"), false).unwrap_err().to_string();
        assert!(err.contains("not found"), "{err}");
    }

    #[test]
    fn errors_when_no_sessions() {
        let err = select(&[], None, true).unwrap_err().to_string();
        assert!(err.contains("no sessions"), "{err}");
    }

    #[test]
    fn parses_flags() {
        let a = Args::try_parse_from(["ccanalysis", "--latest", "--turns", "-w", "1000000"]).unwrap();
        assert!(a.latest && a.turns);
        assert_eq!(a.context_window, Some(1_000_000));
        let a = Args::try_parse_from(["ccanalysis"]).unwrap();
        assert_eq!(a.context_window, None, "window comes from the model by default");
        assert!(Args::try_parse_from(["ccanalysis", "--latest", "--session", "x"]).is_err());
    }

    #[test]
    fn rejects_zero_context_window() {
        assert!(Args::try_parse_from(["ccanalysis", "-w", "0"]).is_err());
    }
}
