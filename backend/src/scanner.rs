use crate::document::FileEntry;
use glob::Pattern;
use log;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::SyncSender;
use std::sync::Arc;
use walkdir::WalkDir;

/// Single-threaded file scanner. Walks directories and emits FileEntry into a bounded channel.
/// Disk IO doesn't scale linearly with threads — keep scanning single-threaded,
/// let parsing be parallelized downstream.
pub fn scan_directories(
    roots: &[PathBuf],
    exclude_patterns: &[String],
    max_file_size_bytes: u64,
    tx: SyncSender<FileEntry>,
    scanned_count: Arc<AtomicU64>,
    skipped_count: Arc<AtomicU64>,
) {
    let compiled_excludes: Vec<Pattern> = exclude_patterns
        .iter()
        .filter_map(|p| {
            Pattern::new(p)
                .map_err(|e| {
                    log::warn!("Invalid exclude pattern '{}': {}", p, e);
                    e
                })
                .ok()
        })
        .collect();

    for root in roots {
        if !root.exists() {
            log::warn!("Root directory does not exist: {}", root.display());
            continue;
        }

        log::info!("Scanning directory: {}", root.display());

        for entry in WalkDir::new(root)
            .follow_links(false)
            .into_iter()
            .filter_entry(|e| !is_excluded(e.path(), root, &compiled_excludes))
        {
            let entry = match entry {
                Ok(e) => e,
                Err(e) => {
                    log::debug!("Walkdir error: {}", e);
                    skipped_count.fetch_add(1, Ordering::Relaxed);
                    continue;
                }
            };

            // Only process files, not directories
            if !entry.file_type().is_file() {
                continue;
            }

            let metadata = match entry.metadata() {
                Ok(m) => m,
                Err(e) => {
                    log::debug!("Cannot read metadata for {}: {}", entry.path().display(), e);
                    skipped_count.fetch_add(1, Ordering::Relaxed);
                    continue;
                }
            };

            // Skip files exceeding size limit
            if metadata.len() > max_file_size_bytes {
                log::debug!(
                    "Skipping large file ({} bytes): {}",
                    metadata.len(),
                    entry.path().display()
                );
                skipped_count.fetch_add(1, Ordering::Relaxed);
                continue;
            }

            let mtime = metadata
                .modified()
                .unwrap_or(std::time::SystemTime::UNIX_EPOCH);

            let file_entry = FileEntry {
                path: entry.path().to_path_buf(),
                size: metadata.len(),
                mtime,
            };

            scanned_count.fetch_add(1, Ordering::Relaxed);

            // If the receiver is dropped, stop scanning
            if tx.send(file_entry).is_err() {
                log::info!("Scanner channel closed, stopping scan.");
                return;
            }
        }
    }

    log::info!(
        "Scanning complete. {} files found.",
        scanned_count.load(Ordering::Relaxed)
    );
}

/// Check if a path matches any exclude pattern.
fn is_excluded(path: &Path, root: &Path, patterns: &[Pattern]) -> bool {
    let relative = path.strip_prefix(root).unwrap_or(path);
    let relative_str = relative.to_string_lossy();
    // Normalize to forward slashes for glob matching
    let normalized = relative_str.replace('\\', "/");

    for pattern in patterns {
        if pattern.matches(&normalized) {
            return true;
        }
        // Also check just the filename component
        if let Some(name) = path.file_name() {
            if pattern.matches(&name.to_string_lossy()) {
                return true;
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::sync::mpsc;
    use tempfile::TempDir;

    #[test]
    fn test_scan_finds_files() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("a.txt"), "hello").unwrap();
        fs::write(dir.path().join("b.md"), "world").unwrap();
        fs::create_dir(dir.path().join("sub")).unwrap();
        fs::write(dir.path().join("sub").join("c.rs"), "fn main() {}").unwrap();

        let (tx, rx) = mpsc::sync_channel(64);
        let scanned = Arc::new(AtomicU64::new(0));
        let skipped = Arc::new(AtomicU64::new(0));

        scan_directories(
            &[dir.path().to_path_buf()],
            &[],
            50 * 1024 * 1024,
            tx,
            scanned.clone(),
            skipped.clone(),
        );

        let entries: Vec<FileEntry> = rx.into_iter().collect();
        assert_eq!(entries.len(), 3);
        assert_eq!(scanned.load(Ordering::Relaxed), 3);
    }

    #[test]
    fn test_scan_respects_excludes() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("good.txt"), "yes").unwrap();
        fs::write(dir.path().join("bad.tmp"), "no").unwrap();

        let (tx, rx) = mpsc::sync_channel(64);
        let scanned = Arc::new(AtomicU64::new(0));
        let skipped = Arc::new(AtomicU64::new(0));

        scan_directories(
            &[dir.path().to_path_buf()],
            &["*.tmp".to_string()],
            50 * 1024 * 1024,
            tx,
            scanned.clone(),
            skipped.clone(),
        );

        let entries: Vec<FileEntry> = rx.into_iter().collect();
        assert_eq!(entries.len(), 1);
        assert!(entries[0].path.to_string_lossy().contains("good.txt"));
    }

    #[test]
    fn test_scan_skips_large_files() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("small.txt"), "hi").unwrap();
        fs::write(dir.path().join("big.txt"), "x".repeat(1000)).unwrap();

        let (tx, rx) = mpsc::sync_channel(64);
        let scanned = Arc::new(AtomicU64::new(0));
        let skipped = Arc::new(AtomicU64::new(0));

        // Max 500 bytes
        scan_directories(
            &[dir.path().to_path_buf()],
            &[],
            500,
            tx,
            scanned.clone(),
            skipped.clone(),
        );

        let entries: Vec<FileEntry> = rx.into_iter().collect();
        assert_eq!(entries.len(), 1);
        assert_eq!(skipped.load(Ordering::Relaxed), 1);
    }
}
