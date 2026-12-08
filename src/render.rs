//! Render reports as terminal tables.

use chrono::{DateTime, Local, TimeZone};
use comfy_table::{CellAlignment, ContentArrangement, Table, presets::UTF8_FULL_CONDENSED};

use crate::analyze::{AgentReport, SessionReport};
use crate::window::WindowEvidence;

/// `1234567` → `"1,234,567"`
pub fn fmt_tokens(n: u64) -> String {
    let digits = n.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// Signed token delta, e.g. `"+1,200"` / `"-30,000"` / `"0"`.
pub fn fmt_delta(delta: i64) -> String {
    let abs = fmt_tokens(delta.unsigned_abs());
    match delta.signum() {
        1 => format!("+{abs}"),
        -1 => format!("-{abs}"),
        _ => abs,
    }
}

/// Shorten to at most `max` characters, appending `…` when cut. Newlines become spaces.
pub fn truncate(s: &str, max: usize) -> String {
    let flat: String = s.chars().map(|c| if c.is_whitespace() { ' ' } else { c }).collect();
    if flat.chars().count() <= max {
        return flat;
    }
    let mut cut: String = flat.chars().take(max).collect();
    cut.push('…');
    cut
}

/// RFC 3339 timestamp → `YYYY-MM-DD HH:MM:SS` in `tz`; `-` when missing or invalid.
pub fn format_time_in<Tz: TimeZone>(ts: Option<&str>, tz: &Tz) -> String
where
    Tz::Offset: std::fmt::Display,
{
    ts.and_then(|s| DateTime::parse_from_rfc3339(s).ok())
        .map(|t| t.with_timezone(tz).format("%Y-%m-%d %H:%M:%S").to_string())
        .unwrap_or_else(|| "-".into())
}

pub fn format_time(ts: Option<&str>) -> String {
    format_time_in(ts, &Local)
}

/// One line of the session picker.
pub fn session_label(
    modified: &str,
    first_prompt: Option<&str>,
    subagents: usize,
    session_id: &str,
) -> String {
    let prompt = first_prompt.map_or_else(|| "(no prompt)".into(), |p| truncate(p, 50));
    let short_id: String = session_id.chars().take(8).collect();
    format!("{modified}  {subagents:>2} sub  {short_id}  {prompt}")
}

pub fn session_header(report: &SessionReport) -> String {
    let t = &report.main.transcript;
    let or_dash = |o: &Option<String>| o.clone().unwrap_or_else(|| "-".into());
    let n = report.subagents.len();
    [
        format!("Session : {}", or_dash(&t.session_id)),
        format!("Cwd     : {}", or_dash(&t.cwd)),
        format!("Branch  : {}", or_dash(&t.git_branch)),
        format!(
            "Time    : {} → {}",
            format_time(t.first_timestamp.as_deref()),
            format_time(t.last_timestamp.as_deref())
        ),
        format!("Model   : {}", models_label(&report.main)),
        format!("Agents  : main + {n} subagent{}", if n == 1 { "" } else { "s" }),
    ]
    .join("\n")
}

/// `width`: fit the table to this many columns; `None` never wraps.
/// One row per (agent, model, window); an agent's later rows leave its name blank.
pub fn summary_table(
    report: &SessionReport,
    evidence: &WindowEvidence,
    override_window: Option<u64>,
    width: Option<u16>,
) -> String {
    let mut table = new_table(width, &[
        "Agent", "Type", "Description", "Model", "Turns", "Last ctx", "Peak ctx", "Window", "Peak %",
        "Output", "Compactions",
    ]);
    for agent in report.agents() {
        let dash = || "-".to_string();
        let groups = agent.model_groups(evidence, override_window);
        let agent_cells = vec![
            agent_label(agent),
            agent.meta.agent_type.clone().unwrap_or_else(dash),
            agent.meta.description.as_deref().map_or_else(dash, |d| truncate(d, 40)),
        ];
        if groups.is_empty() {
            let mut row = agent_cells;
            row.extend(["-", "0", "0", "0", "-", "-", "0"].map(String::from));
            row.push(agent.transcript.compactions.to_string());
            table.add_row(row);
            continue;
        }
        for (i, g) in groups.iter().enumerate() {
            let mut row = if i == 0 { agent_cells.clone() } else { vec![String::new(); 3] };
            row.extend([
                g.model.clone().unwrap_or_else(dash),
                g.turns.to_string(),
                fmt_tokens(g.last_context),
                fmt_tokens(g.peak_context),
                format!("{} ({})", fmt_tokens(g.window.size), g.window.source),
                format!("{:.1}%", g.peak_percent),
                fmt_tokens(g.output),
                if i == 0 { agent.transcript.compactions.to_string() } else { String::new() },
            ]);
            table.add_row(row);
        }
    }
    right_align(&mut table, 4);
    table.to_string()
}

/// Per-call table; `%` is each call's context against its own model's window.
pub fn turns_table(
    agent: &AgentReport,
    evidence: &WindowEvidence,
    override_window: Option<u64>,
    width: Option<u16>,
) -> String {
    let mut table = new_table(width, &[
        "#", "Time", "Model", "input", "cache_create", "cache_read", "ctx", "Δctx", "%", "output",
    ]);
    let mut prev = 0i64;
    let usages = agent.usages(evidence, override_window);
    for ((i, t), u) in agent.transcript.turns.iter().enumerate().zip(&usages) {
        let ctx = t.context() as i64;
        table.add_row(vec![
            (i + 1).to_string(),
            format_time(t.timestamp.as_deref()),
            t.model.clone().unwrap_or_else(|| "-".into()),
            fmt_tokens(t.input),
            fmt_tokens(t.cache_creation),
            fmt_tokens(t.cache_read),
            fmt_tokens(t.context()),
            fmt_delta(ctx - prev),
            format!("{:.1}%", u.percent),
            fmt_tokens(t.output),
        ]);
        prev = ctx;
    }
    right_align(&mut table, 3);
    table.to_string()
}

/// Models an agent used, in order of first use.
fn models_label(agent: &AgentReport) -> String {
    let models = agent.models();
    if models.is_empty() { "-".into() } else { models.join(", ") }
}

/// Human-readable name of an agent row.
pub fn agent_label(agent: &AgentReport) -> String {
    if agent.id == "main" {
        return "main".into();
    }
    let short: String = agent.id.chars().take(8).collect();
    match &agent.meta.name {
        Some(name) => format!("{name} ({short})"),
        None => short,
    }
}

fn new_table(width: Option<u16>, header: &[&str]) -> Table {
    let mut table = Table::new();
    table.load_preset(UTF8_FULL_CONDENSED).set_header(header.to_vec());
    // Never let comfy-table probe the terminal itself: in non-interactive
    // environments it can report a tiny width and wrap every cell.
    match width {
        Some(w) => {
            table.set_content_arrangement(ContentArrangement::Dynamic).set_width(w);
        }
        None => {
            table.set_content_arrangement(ContentArrangement::Disabled);
        }
    }
    table
}

fn right_align(table: &mut Table, from_column: usize) {
    let n = table.column_count();
    for i in from_column..n {
        if let Some(col) = table.column_mut(i) {
            col.set_cell_alignment(CellAlignment::Right);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analyze::AgentMeta;
    use crate::parse::{Transcript, Turn};
    use chrono::Utc;

    fn turn(id: &str, ts: &str, cache_read: u64, cache_creation: u64, output: u64) -> Turn {
        Turn {
            message_id: id.into(),
            timestamp: Some(ts.into()),
            model: Some("claude-opus-5-5".into()),
            input: 2,
            cache_creation,
            cache_read,
            output,
            ..Default::default()
        }
    }

    fn sample() -> SessionReport {
        SessionReport {
            main: AgentReport {
                id: "main".into(),
                meta: AgentMeta::default(),
                transcript: Transcript {
                    session_id: Some("405cfaab-04e3".into()),
                    cwd: Some("/w/nippo".into()),
                    git_branch: Some("main".into()),
                    first_timestamp: Some("2026-11-30T13:53:58Z".into()),
                    last_timestamp: Some("2026-11-30T13:57:47Z".into()),
                    turns: vec![
                        turn("m1", "2026-11-30T13:54:05Z", 30_000, 13_000, 250),
                        turn("m2", "2026-11-30T13:54:08Z", 43_000, 500, 100),
                    ],
                    compactions: 1,
                    ..Default::default()
                },
            },
            subagents: vec![AgentReport {
                id: "ac1d8ab4173e98903".into(),
                meta: AgentMeta {
                    agent_type: Some("general-purpose".into()),
                    description: Some("/code-review".into()),
                    name: Some("code-review".into()),
                },
                transcript: Transcript {
                    turns: vec![turn("s1", "2026-11-30T13:54:09Z", 0, 31_750, 217)],
                    ..Default::default()
                },
            }],
        }
    }

    #[test]
    fn formats_tokens_with_separators() {
        assert_eq!(fmt_tokens(0), "0");
        assert_eq!(fmt_tokens(999), "999");
        assert_eq!(fmt_tokens(1000), "1,000");
        assert_eq!(fmt_tokens(1_234_567), "1,234,567");
    }

    #[test]
    fn formats_signed_deltas() {
        assert_eq!(fmt_delta(0), "0");
        assert_eq!(fmt_delta(1200), "+1,200");
        assert_eq!(fmt_delta(-30_000), "-30,000");
    }

    #[test]
    fn truncates_by_characters() {
        assert_eq!(truncate("short", 10), "short");
        assert_eq!(truncate("レビューしてください", 5), "レビューし…");
        assert_eq!(truncate("a\nb", 10), "a b");
    }

    #[test]
    fn formats_timestamps() {
        assert_eq!(format_time_in(Some("2026-11-30T13:54:08.233Z"), &Utc), "2026-11-30 13:54:08");
        assert_eq!(format_time_in(Some("nope"), &Utc), "-");
        assert_eq!(format_time_in(None, &Utc), "-");
    }

    #[test]
    fn session_label_has_prompt_subagents_and_short_id() {
        let l = session_label("2026-11-30 22:54", Some("レビューして"), 1, "405cfaab-04e3-4bec");
        assert!(l.contains("2026-11-30 22:54"));
        assert!(l.contains("レビューして"));
        assert!(l.contains("1 sub"));
        assert!(l.contains("405cfaab"));
        assert!(!l.contains("405cfaab-04e3"));
        assert!(session_label("t", None, 0, "abc").contains("(no prompt)"));
    }

    #[test]
    fn agent_label_prefers_name_then_id() {
        let r = sample();
        assert_eq!(agent_label(&r.main), "main");
        assert_eq!(agent_label(&r.subagents[0]), "code-review (ac1d8ab4)");
    }

    #[test]
    fn header_shows_session_metadata() {
        let h = session_header(&sample());
        for needle in ["405cfaab-04e3", "/w/nippo", "main", "claude-opus-5-5", "1 subagent"] {
            assert!(h.contains(needle), "missing {needle} in:\n{h}");
        }
    }

    #[test]
    fn summary_table_has_one_row_per_agent() {
        let out = summary_table(&sample(), &sample().window_evidence(), None, None);
        for needle in [
            "Agent", "Peak ctx", "Window", "main", "code-review (ac1d8ab4)", "general-purpose",
            "/code-review", "43,502", "31,752", "1,000,000 (known)", "4.4%", "3.2%", "350", "217",
        ] {
            assert!(out.contains(needle), "missing {needle} in:\n{out}");
        }
    }

    #[test]
    fn does_not_wrap_without_width() {
        // Regardless of the environment's terminal, no width means one line per row.
        let out = summary_table(&sample(), &sample().window_evidence(), None, None);
        assert!(
            out.lines().any(|l| l.contains("main") && l.contains("claude-opus-5-5") && l.contains("4.4%")),
            "{out}"
        );
        let out = turns_table(&sample().main, &sample().window_evidence(), None, None);
        assert!(out.lines().any(|l| l.contains("cache_create") && l.contains("output")), "{out}");
    }

    #[test]
    fn fits_tables_to_given_width() {
        for out in [summary_table(&sample(), &sample().window_evidence(), None, Some(80)), turns_table(&sample().main, &sample().window_evidence(), None, Some(50))] {
            let widest = out.lines().map(|l| l.chars().count()).max().unwrap();
            let limit = if out.contains("Peak") { 80 } else { 50 };
            assert!(widest <= limit, "{widest} > {limit}:\n{out}");
        }
    }

    #[test]
    fn turns_table_shows_each_call_and_delta() {
        let out = turns_table(&sample().main, &sample().window_evidence(), None, None);
        for needle in [
            "cache_read", "Model", "claude-opus-5-5", "43,002", "43,502", "+43,002", "+500", "4.3%",
            "4.4%", "250",
        ] {
            assert!(out.contains(needle), "missing {needle} in:\n{out}");
        }
    }

    #[test]
    fn window_override_changes_percentages() {
        let out = summary_table(&sample(), &sample().window_evidence(), Some(200_000), None);
        for needle in ["200,000 (override)", "21.8%", "15.9%"] {
            assert!(out.contains(needle), "missing {needle} in:\n{out}");
        }
    }

    #[test]
    fn mixed_models_use_each_calls_window() {
        // Main switched from opus-5-5 (1M) to sonnet-4-6 (200k by default).
        let mut r = sample();
        r.main.transcript.turns[1].model = Some("claude-sonnet-4-6".into());
        let out = summary_table(&r, &r.window_evidence(), None, None);
        // One row per model, each with its own context, window and %.
        let opus = out.lines().find(|l| l.contains("main") && l.contains("claude-opus-5-5")).expect(&out);
        for needle in ["43,002", "1,000,000 (known)", "4.3%"] {
            assert!(opus.contains(needle), "missing {needle} in: {opus}");
        }
        let sonnet = out.lines().find(|l| l.contains("claude-sonnet-4-6")).expect(&out);
        for needle in ["43,502", "200,000 (default)", "21.8%"] {
            assert!(sonnet.contains(needle), "missing {needle} in: {sonnet}");
        }
        assert!(!sonnet.contains("main"), "continuation row leaves the agent blank: {sonnet}");
        let h = session_header(&r);
        assert!(h.contains("claude-opus-5-5, claude-sonnet-4-6"), "{h}");
    }
}
