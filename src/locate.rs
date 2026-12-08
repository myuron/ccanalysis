//! Locate Claude Code session logs for a working directory.

use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// A main-agent session log found in a project directory.
#[derive(Debug, Clone)]
pub struct SessionFile {
    pub id: String,
    pub path: PathBuf,
    pub modified: SystemTime,
}

impl SessionFile {
    /// Directory holding this session's sidecar data (e.g. `subagents/`).
    pub fn session_dir(&self) -> PathBuf {
        self.path.with_extension("")
    }

    /// Subagent transcript files (`subagents/agent-*.jsonl`), sorted by name.
    pub fn subagent_files(&self) -> Vec<PathBuf> {
        let Ok(entries) = std::fs::read_dir(self.session_dir().join("subagents")) else {
            return Vec::new();
        };
        let mut files: Vec<PathBuf> = entries
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.extension().is_some_and(|ext| ext == "jsonl")
                    && p.file_name()
                        .is_some_and(|n| n.to_string_lossy().starts_with("agent-"))
            })
            .collect();
        files.sort();
        files
    }
}

/// Encode a working directory the way Claude Code names its project directories:
/// every character that is not ASCII alphanumeric becomes `-`.
pub fn encode_project_dir(cwd: &Path) -> String {
    cwd.to_string_lossy()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
        .collect()
}

/// Drop the Windows verbatim prefix that `std::fs::canonicalize` adds
/// (`\\?\C:\x` → `C:\x`, `\\?\UNC\srv\share` → `\\srv\share`), so the path
/// matches the working directory Claude Code saw. Other paths are returned as is.
pub fn strip_verbatim(path: PathBuf) -> PathBuf {
    let s = path.to_string_lossy();
    if let Some(rest) = s.strip_prefix(r"\\?\UNC\") {
        return PathBuf::from(format!(r"\\{rest}"));
    }
    if let Some(rest) = s.strip_prefix(r"\\?\") {
        let b = rest.as_bytes();
        if b.len() >= 2 && b[0].is_ascii_alphabetic() && b[1] == b':' {
            return PathBuf::from(rest);
        }
    }
    path
}

/// `~/.claude/projects/<encoded cwd>`
pub fn project_dir(claude_home: &Path, cwd: &Path) -> PathBuf {
    claude_home.join("projects").join(encode_project_dir(cwd))
}

/// List main session logs in a project directory, newest first.
pub fn list_sessions(project_dir: &Path) -> std::io::Result<Vec<SessionFile>> {
    let mut sessions = Vec::new();
    for entry in std::fs::read_dir(project_dir)? {
        let entry = entry?;
        let path = entry.path();
        if !entry.file_type()?.is_file() || path.extension().is_none_or(|e| e != "jsonl") {
            continue;
        }
        let Some(id) = path.file_stem().map(|s| s.to_string_lossy().into_owned()) else {
            continue;
        };
        let modified = entry.metadata()?.modified()?;
        sessions.push(SessionFile { id, path, modified });
    }
    sessions.sort_by(|a, b| b.modified.cmp(&a.modified).then_with(|| a.id.cmp(&b.id)));
    Ok(sessions)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn encodes_slashes_and_dots_as_dashes() {
        let enc = encode_project_dir(Path::new("/home/me/ghq/github.com/me/my_repo"));
        assert_eq!(enc, "-home-me-ghq-github-com-me-my-repo");
    }

    #[test]
    fn encodes_windows_paths_like_claude_code() {
        let enc = encode_project_dir(Path::new(r"C:\Users\me\my_repo"));
        assert_eq!(enc, "C--Users-me-my-repo");
    }

    #[test]
    fn strips_verbatim_drive_prefix() {
        let p = strip_verbatim(PathBuf::from(r"\\?\C:\Users\me\repo"));
        assert_eq!(p.to_string_lossy(), r"C:\Users\me\repo");
    }

    #[test]
    fn strips_verbatim_unc_prefix() {
        let p = strip_verbatim(PathBuf::from(r"\\?\UNC\server\share\repo"));
        assert_eq!(p.to_string_lossy(), r"\\server\share\repo");
    }

    #[test]
    fn leaves_ordinary_paths_alone() {
        for s in ["/home/me/repo", r"C:\Users\me\repo", r"\\server\share\repo"] {
            assert_eq!(strip_verbatim(PathBuf::from(s)), PathBuf::from(s));
        }
    }

    #[test]
    fn project_dir_lives_under_projects() {
        let p = project_dir(Path::new("/h/.claude"), Path::new("/a/b"));
        assert_eq!(p, PathBuf::from("/h/.claude/projects/-a-b"));
    }

    #[test]
    fn lists_only_top_level_jsonl_newest_first() {
        let dir = tempfile::tempdir().unwrap();
        let old = dir.path().join("old-session.jsonl");
        let new = dir.path().join("new-session.jsonl");
        fs::write(&old, "{}\n").unwrap();
        fs::write(&new, "{}\n").unwrap();
        fs::write(dir.path().join("notes.txt"), "x").unwrap();
        fs::create_dir_all(dir.path().join("new-session/subagents")).unwrap();
        fs::write(dir.path().join("new-session/subagents/agent-a1.jsonl"), "{}\n").unwrap();

        let past = SystemTime::now() - std::time::Duration::from_secs(3600);
        fs::File::options()
            .write(true)
            .open(&old)
            .unwrap()
            .set_modified(past)
            .unwrap();

        let sessions = list_sessions(dir.path()).unwrap();
        let ids: Vec<_> = sessions.iter().map(|s| s.id.as_str()).collect();
        assert_eq!(ids, ["new-session", "old-session"]);
    }

    #[test]
    fn finds_subagent_transcripts_but_not_meta_files() {
        let dir = tempfile::tempdir().unwrap();
        let sub = dir.path().join("s1/subagents");
        fs::create_dir_all(&sub).unwrap();
        fs::write(dir.path().join("s1.jsonl"), "{}\n").unwrap();
        fs::write(sub.join("agent-b.jsonl"), "{}\n").unwrap();
        fs::write(sub.join("agent-a.jsonl"), "{}\n").unwrap();
        fs::write(sub.join("agent-a.meta.json"), "{}").unwrap();

        let session = &list_sessions(dir.path()).unwrap()[0];
        let names: Vec<_> = session
            .subagent_files()
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        assert_eq!(names, ["agent-a.jsonl", "agent-b.jsonl"]);
    }

    #[test]
    fn subagent_files_is_empty_without_directory() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("s1.jsonl"), "{}\n").unwrap();
        let session = &list_sessions(dir.path()).unwrap()[0];
        assert!(session.subagent_files().is_empty());
    }
}
