mod analyze;
mod cli;
mod locate;
mod parse;
mod render;
mod window;

use std::io::IsTerminal;
use std::time::SystemTime;

use anyhow::{Context, Result, bail};
use chrono::{DateTime, Local};
use clap::Parser;
use dialoguer::Select;

use crate::cli::{Args, Selection};
use crate::locate::SessionFile;

fn main() -> Result<()> {
    let args = Args::parse();
    let cwd = match &args.dir {
        Some(dir) => dir.clone(),
        None => std::env::current_dir().context("reading the current directory")?,
    };
    let cwd = std::fs::canonicalize(&cwd).map(locate::strip_verbatim).unwrap_or(cwd);
    let project_dir = locate::project_dir(&cli::claude_home()?, &cwd);
    if !project_dir.is_dir() {
        bail!(
            "no Claude Code sessions for {} (looked in {})",
            cwd.display(),
            project_dir.display()
        );
    }
    let sessions = locate::list_sessions(&project_dir)
        .with_context(|| format!("listing {}", project_dir.display()))?;

    let index = match cli::select(&sessions, args.session.as_deref(), args.latest)? {
        Selection::Index(i) => i,
        Selection::Prompt => match prompt(&sessions)? {
            Some(i) => i,
            None => return Ok(()),
        },
    };

    let report = analyze::load_session(&sessions[index])?;
    let width = terminal_width();
    let evidence = report.window_evidence();
    println!("{}\n", render::session_header(&report));
    println!("{}", render::summary_table(&report, &evidence, args.context_window, width));
    if args.turns {
        for agent in report.agents() {
            println!("\n[{}]", render::agent_label(agent));
            println!("{}", render::turns_table(agent, &evidence, args.context_window, width));
        }
    }
    Ok(())
}

/// Interactive session picker. `None` when the user cancels.
fn prompt(sessions: &[SessionFile]) -> Result<Option<usize>> {
    if !std::io::stdin().is_terminal() || !std::io::stderr().is_terminal() {
        bail!("not a terminal: pass --latest or --session <id>");
    }
    let labels: Vec<String> = sessions
        .iter()
        .map(|s| {
            let first_prompt = std::fs::read_to_string(&s.path)
                .ok()
                .and_then(|c| parse::parse_transcript(&c).first_prompt);
            render::session_label(
                &local_time(s.modified),
                first_prompt.as_deref(),
                s.subagent_files().len(),
                &s.id,
            )
        })
        .collect();
    let choice = Select::new()
        .with_prompt("Select a session (↑↓ to move, Enter to choose, Esc to quit)")
        .items(&labels)
        .default(0)
        .max_length(15)
        .interact_opt()?;
    Ok(choice)
}

/// Width to fit tables to, only when stdout is an interactive terminal.
fn terminal_width() -> Option<u16> {
    console::Term::stdout().size_checked().map(|(_, cols)| cols).filter(|&c| c > 0)
}

fn local_time(t: SystemTime) -> String {
    DateTime::<Local>::from(t).format("%Y-%m-%d %H:%M").to_string()
}
