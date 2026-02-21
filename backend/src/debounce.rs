use crate::metadata::MetadataDb;
use crate::watcher::{RawEventKind, RawFileEvent};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Rename detection window: delete + create within this many ms → rename.
const RENAME_WINDOW_MS: u64 = 500;

/// State tracked per path during debounce.
#[derive(Debug)]
struct PendingEvent {
    kind: RawEventKind,
    arrived_at: Instant,
    /// File size at time of event (for rename detection).
    size: Option<u64>,
    /// mtime at time of event (for rename detection).
    mtime: Option<std::time::SystemTime>,
}

/// Run the debounce loop on a dedicated thread.
///
/// - Groups rapid events for the same path into one
/// - Detects renames via heuristic: Delete(A) + Create(B) within RENAME_WINDOW_MS
///   where B has matching size + mtime (or matching 4KB prefix hash)
/// - Flushes events older than `debounce_ms` into the persistent SQLite queue
pub fn run_debounce(
    rx: std::sync::mpsc::Receiver<RawFileEvent>,
    db: Arc<Mutex<MetadataDb>>,
    debounce_ms: u64,
    shutdown: Arc<std::sync::atomic::AtomicBool>,
) {
    let debounce_dur = Duration::from_millis(debounce_ms);
    let tick_dur = Duration::from_millis(100);

    // path → pending event
    let mut pending: HashMap<PathBuf, PendingEvent> = HashMap::new();
    // Recently deleted paths → (metadata) for rename detection
    let mut recent_deletes: HashMap<
        PathBuf,
        (Option<u64>, Option<std::time::SystemTime>, Instant),
    > = HashMap::new();

    loop {
        if shutdown.load(std::sync::atomic::Ordering::Relaxed) {
            break;
        }

        // Drain all available events (non-blocking after first)
        let deadline = Instant::now() + tick_dur;
        loop {
            match rx.recv_timeout(Duration::from_millis(10)) {
                Ok(event) => {
                    let meta = std::fs::metadata(&event.path).ok();
                    let size = meta.as_ref().map(|m| m.len());
                    let mtime = meta.as_ref().and_then(|m| m.modified().ok());

                    pending.insert(
                        event.path.clone(),
                        PendingEvent {
                            kind: event.kind,
                            arrived_at: Instant::now(),
                            size,
                            mtime,
                        },
                    );
                }
                Err(_) => break,
            }
            if Instant::now() >= deadline {
                break;
            }
        }

        // Flush events that have aged past the debounce window
        let now = Instant::now();
        let mut to_flush: Vec<(PathBuf, PendingEvent)> = Vec::new();

        pending.retain(|path, ev| {
            if now.duration_since(ev.arrived_at) >= debounce_dur {
                to_flush.push((
                    path.clone(),
                    std::mem::replace(
                        ev,
                        PendingEvent {
                            kind: RawEventKind::Modify,
                            arrived_at: Instant::now(),
                            size: None,
                            mtime: None,
                        },
                    ),
                ));
                false
            } else {
                true
            }
        });
        // Re-insert any not-yet-removed (the retain already handles this)

        for (path, ev) in to_flush {
            let db_guard = db.lock().unwrap_or_else(|p| p.into_inner());
            match ev.kind {
                RawEventKind::Delete => {
                    // Hold for rename detection
                    recent_deletes.insert(path.clone(), (ev.size, ev.mtime, Instant::now()));
                    // Tentatively enqueue as delete; may be overwritten by rename below
                    let _ = db_guard.enqueue_event(&path.to_string_lossy(), "delete", None);
                }
                RawEventKind::Create => {
                    // Check if this Create matches a recent Delete → Rename
                    let rename_from = find_rename_source(&path, ev.size, ev.mtime, &recent_deletes);

                    if let Some(from_path) = rename_from {
                        // Remove the tentative delete event for from_path
                        let _ = db_guard.enqueue_event(
                            &from_path.to_string_lossy(),
                            "rename",
                            Some(&path.to_string_lossy()),
                        );
                        recent_deletes.remove(&from_path);
                        log::debug!(
                            "Rename detected: {} → {}",
                            from_path.display(),
                            path.display()
                        );
                    } else {
                        let _ = db_guard.enqueue_event(&path.to_string_lossy(), "create", None);
                    }
                }
                RawEventKind::Modify => {
                    let _ = db_guard.enqueue_event(&path.to_string_lossy(), "modify", None);
                }
                RawEventKind::Rename(to) => {
                    // OS-level rename event (not always fired cross-platform)
                    let _ = db_guard.enqueue_event(
                        &path.to_string_lossy(),
                        "rename",
                        Some(&to.to_string_lossy()),
                    );
                }
            }
        }

        // Expire old delete records that were never paired with a Create
        let rename_window = Duration::from_millis(RENAME_WINDOW_MS);
        recent_deletes.retain(|_, (_, _, t)| now.duration_since(*t) < rename_window);
    }
}

/// Try to find a matching delete source for a newly created file.
/// Heuristic: same size AND (same mtime OR matching 4KB prefix hash).
fn find_rename_source(
    new_path: &PathBuf,
    new_size: Option<u64>,
    new_mtime: Option<std::time::SystemTime>,
    recent_deletes: &HashMap<PathBuf, (Option<u64>, Option<std::time::SystemTime>, Instant)>,
) -> Option<PathBuf> {
    let new_size = new_size?;

    // Compute 4KB hash of new file for comparison
    let new_hash = hash_prefix(new_path);

    for (del_path, (del_size, del_mtime, _)) in recent_deletes {
        // Must match size
        if del_size.map_or(true, |s| s != new_size) {
            continue;
        }

        // Prefer mtime match (fast path)
        if let (Some(dm), Some(nm)) = (del_mtime, new_mtime) {
            if *dm == nm {
                return Some(del_path.clone());
            }
        }

        // Fall back to 4KB hash comparison
        if let Some(ref nh) = new_hash {
            if let Some(dh) = hash_prefix(del_path) {
                if &dh == nh {
                    return Some(del_path.clone());
                }
            }
        }
    }

    None
}

/// Hash the first 4096 bytes of a file with blake3.
fn hash_prefix(path: &PathBuf) -> Option<String> {
    use std::io::Read;
    let mut f = std::fs::File::open(path).ok()?;
    let mut buf = [0u8; 4096];
    let n = f.read(&mut buf).ok()?;
    if n == 0 {
        return None;
    }
    let hash = blake3::hash(&buf[..n]);
    Some(hash.to_hex().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn test_hash_prefix_consistent() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("test.txt");
        std::fs::write(&path, b"hello world content here").unwrap();

        let h1 = hash_prefix(&path).unwrap();
        let h2 = hash_prefix(&path).unwrap();
        assert_eq!(h1, h2, "Hash must be deterministic");
    }

    #[test]
    fn test_hash_prefix_differs() {
        let dir = tempfile::TempDir::new().unwrap();
        let p1 = dir.path().join("a.txt");
        let p2 = dir.path().join("b.txt");
        std::fs::write(&p1, b"content A").unwrap();
        std::fs::write(&p2, b"content B").unwrap();
        assert_ne!(hash_prefix(&p1), hash_prefix(&p2));
    }
}
