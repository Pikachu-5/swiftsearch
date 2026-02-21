use notify::{Event, EventKind, RecommendedWatcher, RecursiveMode, Watcher};
use std::path::PathBuf;
use std::sync::mpsc::Sender;

/// Raw event kinds emitted by the OS watcher before debouncing.
#[derive(Debug, Clone)]
pub enum RawEventKind {
    Create,
    Modify,
    Delete,
    /// Rename detected by the watcher directly (not always reliable cross-platform).
    Rename(PathBuf),
}

/// A raw file event from the OS.
#[derive(Debug, Clone)]
pub struct RawFileEvent {
    pub path: PathBuf,
    pub kind: RawEventKind,
}

/// Errors from the file watcher.
#[derive(Debug, thiserror::Error)]
pub enum WatcherError {
    #[error("Notify error: {0}")]
    Notify(#[from] notify::Error),
    #[error("No paths to watch")]
    NoPaths,
}

/// Active file watcher. Drop to stop watching.
pub struct FileWatcher {
    /// Kept alive to maintain watch subscription.
    _watcher: RecommendedWatcher,
}

impl FileWatcher {
    /// Start watching `paths` recursively. Sends `RawFileEvent` to `tx`.
    /// Filters out common temp files and system directories automatically.
    pub fn start(
        paths: &[PathBuf],
        exclude_patterns: &[String],
        tx: Sender<RawFileEvent>,
    ) -> Result<Self, WatcherError> {
        if paths.is_empty() {
            return Err(WatcherError::NoPaths);
        }

        let excludes = exclude_patterns.to_vec();
        let mut watcher = notify::recommended_watcher(move |res: notify::Result<Event>| {
            let event = match res {
                Ok(e) => e,
                Err(e) => {
                    log::warn!("Watcher error: {}", e);
                    return;
                }
            };

            let raw_events = translate_event(event, &excludes);
            for raw in raw_events {
                if tx.send(raw).is_err() {
                    // Receiver dropped — watcher should be stopped
                    break;
                }
            }
        })?;

        for path in paths {
            if path.exists() {
                watcher.watch(path, RecursiveMode::Recursive)?;
                log::info!("Watching: {}", path.display());
            } else {
                log::warn!("Watch path does not exist: {}", path.display());
            }
        }

        Ok(Self { _watcher: watcher })
    }

    /// Add an additional path to watch at runtime.
    pub fn watch_path(&mut self, path: &PathBuf) -> Result<(), WatcherError> {
        self._watcher.watch(path, RecursiveMode::Recursive)?;
        log::info!("Added watch: {}", path.display());
        Ok(())
    }
}

/// Translate a notify `Event` into zero or more `RawFileEvent`s.
/// Filters temp files and system paths.
fn translate_event(event: Event, excludes: &[String]) -> Vec<RawFileEvent> {
    let mut results = Vec::new();

    let kind = match &event.kind {
        EventKind::Create(_) => Some(RawEventKind::Create),
        EventKind::Modify(_) => Some(RawEventKind::Modify),
        EventKind::Remove(_) => Some(RawEventKind::Delete),
        EventKind::Access(_) => None, // read-only, ignore
        EventKind::Other => None,
        EventKind::Any => None,
    };

    let Some(raw_kind) = kind else {
        return results;
    };

    for path in event.paths {
        // Skip directories — we only care about files
        if path.is_dir() {
            continue;
        }

        // Skip temp / swap files
        if is_temp_file(&path) {
            continue;
        }

        // Skip excluded patterns
        if is_excluded(&path, excludes) {
            continue;
        }

        results.push(RawFileEvent {
            path,
            kind: raw_kind.clone(),
        });
    }

    results
}

/// Returns true if the file looks like a temporary / editor swap file.
fn is_temp_file(path: &std::path::Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    name.ends_with(".tmp")
        || name.ends_with(".swp")
        || name.ends_with(".swo")
        || name.starts_with('~')
        || name.starts_with(".#")
        || name.ends_with('~')
        || name == ".DS_Store"
}

/// Returns true if the path matches any of the glob-like exclude patterns
/// (simple prefix/suffix check; full glob matching done in scanner).
fn is_excluded(path: &std::path::Path, excludes: &[String]) -> bool {
    let path_str = path.to_string_lossy();
    let path_str = path_str.replace('\\', "/");

    for pattern in excludes {
        let pattern = pattern.trim_end_matches("/**").trim_end_matches("/*");
        if path_str.contains(pattern.trim_start_matches('*')) {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_is_temp_file() {
        assert!(is_temp_file(std::path::Path::new("foo.tmp")));
        assert!(is_temp_file(std::path::Path::new("foo.swp")));
        assert!(is_temp_file(std::path::Path::new("~foo.txt")));
        assert!(is_temp_file(std::path::Path::new("backup~")));
        assert!(!is_temp_file(std::path::Path::new("real.txt")));
        assert!(!is_temp_file(std::path::Path::new("main.rs")));
    }

    #[test]
    fn test_is_excluded() {
        let excludes = vec![
            ".git/**".to_string(),
            "node_modules/**".to_string(),
            "target/**".to_string(),
        ];
        assert!(is_excluded(
            std::path::Path::new("/project/.git/config"),
            &excludes
        ));
        assert!(is_excluded(
            std::path::Path::new("/project/node_modules/lodash/index.js"),
            &excludes
        ));
        assert!(!is_excluded(
            std::path::Path::new("/project/src/main.rs"),
            &excludes
        ));
    }
}
