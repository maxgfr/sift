//! Caching fetched GGUF headers in `~/.sift/cache/`, validated by ETag.
//!
//! A `fit` sweep reads one header per quantization — 25 for Qwen3-30B-A3B, 72 for a fully
//! split repo — and re-read every one of them on every invocation. Running the same command
//! twice paid the same megabytes twice.
//!
//! # Why ETags rather than an expiry
//!
//! A time-based cache has to choose between being wrong and being useless: short enough to
//! notice a re-upload means it rarely hits, long enough to be worth having means it can
//! serve a stale header. HuggingFace returns a strong ETag on every file, so the cache asks
//! instead of guessing. A conditional request costs one small round-trip and a `304 Not
//! Modified` proves the bytes on disk are still the bytes on the server.
//!
//! That matters more here than for most caches: the tool's whole claim is that it reads the
//! **real header of the real file**, so a cache that could serve a stale one would undercut
//! the reason to use it at all.
//!
//! # What is not kept
//!
//! A signed URL is a password to its file. The sidecar names the URL without its query and
//! credentials ([`redact_url`]), and only the user can read the files. Versions up to 0.8
//! wrote the whole URL, readable by everyone: [`Cache::user`] rewrites what they left.

use crate::http::redact_url;
use std::ffi::OsString;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// What was cached for one URL.
pub struct Entry {
    /// The prefix of the file that was fetched.
    pub body: Vec<u8>,
    /// Total file size the server reported.
    pub total: Option<u64>,
    /// The validator to send back as `If-None-Match`.
    pub etag: String,
}

/// The cache directory, or `None` when caching is unavailable or switched off.
///
/// `SIFT_NO_CACHE` disables it outright. Useful when debugging a parse against a file you
/// are actively re-uploading, where even a validated cache is one more thing to rule out.
pub fn dir() -> Option<PathBuf> {
    dir_from(
        std::env::var_os("SIFT_NO_CACHE"),
        std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")),
    )
}

/// [`dir`] from explicit inputs, so the rule is testable without touching the process
/// environment — which every other test in the binary shares.
fn dir_from(no_cache: Option<OsString>, home: Option<OsString>) -> Option<PathBuf> {
    if no_cache.is_some() {
        return None;
    }
    Some(PathBuf::from(home?).join(".sift/cache/headers"))
}

/// A filesystem-safe key for a URL.
///
/// FNV-1a rather than `DefaultHasher`, whose output is explicitly not stable across Rust
/// releases — a cache keyed on it would silently miss everything after a toolchain upgrade.
/// A collision cannot serve the wrong file: [`Cache::load`] checks the URL and the
/// [`second_key`] recorded beside the body, and the ETag decides whether the bytes are
/// current.
///
/// The query is hashed, since `?file=a` and `?file=b` are two files. Credentials are left
/// out: they do not name a file, and a short password could be guessed back from its hash.
fn key(url: &str) -> String {
    fnv(without_credentials(url).bytes())
}

/// Another hash of what [`key`] hashes, read backwards, for the sidecar: the URL recorded
/// there has no query, so it cannot tell two queries of one [`key`] apart.
fn second_key(url: &str) -> String {
    fnv(without_credentials(url).bytes().rev())
}

fn without_credentials(url: &str) -> String {
    let bare = url.split_once("://").and_then(|(scheme, rest)| {
        let authority = &rest[..rest.find(['/', '?', '#']).unwrap_or(rest.len())];
        let at = authority.rfind('@')?;
        Some(format!("{scheme}://{}", &rest[at + 1..]))
    });
    bare.unwrap_or_else(|| url.to_string())
}

fn fnv(bytes: impl Iterator<Item = u8>) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{h:016x}")
}

/// A header cache rooted at one directory.
///
/// The directory is a value rather than a global so that tests point it at a temporary
/// directory: a test that wrote to `~/.sift` would measure, and corrupt, whatever the
/// developer running it had cached.
#[derive(Debug, Clone)]
pub struct Cache {
    dir: PathBuf,
}

impl Cache {
    /// The user's cache, unless switched off or `HOME` is unset.
    ///
    /// The first call cleans up after older versions. A failure there is not reported here
    /// but by [`stats`]: the entry is a miss, and the next [`Self::store`] replaces it.
    pub fn user() -> Option<Self> {
        static SECURED: std::sync::Once = std::sync::Once::new();
        let dir = dir()?;
        SECURED.call_once(|| {
            let _ = secure_in(&dir);
        });
        Some(Self::at(dir))
    }

    /// A cache rooted at `dir`.
    pub fn at(dir: impl Into<PathBuf>) -> Self {
        Self { dir: dir.into() }
    }

    fn paths(&self, url: &str) -> (PathBuf, PathBuf) {
        let k = key(url);
        (
            self.dir.join(format!("{k}.bin")),
            self.dir.join(format!("{k}.json")),
        )
    }

    /// Load what was cached for `url`, if anything.
    ///
    /// Any inconsistency — missing sidecar, unparseable metadata, a body whose length
    /// disagrees with what was recorded, an entry recorded for a different URL — is treated
    /// as a miss. A cache is an optimisation, and a corrupt one must degrade to a fetch
    /// rather than to a wrong answer.
    pub fn load(&self, url: &str) -> Option<Entry> {
        let (body_path, meta_path) = self.paths(url);
        let meta: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&meta_path).ok()?).ok()?;
        let shown = redact_url(url);
        if meta["url"].as_str() != Some(shown.as_str()) {
            return None;
        }
        // Versions up to 0.10 recorded no second key. Their entry is known to be this file
        // when the URL was recorded whole.
        let same = match meta["key2"].as_str() {
            Some(k) => k == second_key(url),
            None => shown == url,
        };
        if !same {
            return None;
        }
        let etag = meta["etag"].as_str()?.to_string();
        let recorded_len = meta["len"].as_u64()?;
        let body = std::fs::read(&body_path).ok()?;

        if body.len() as u64 != recorded_len {
            return None;
        }
        Some(Entry {
            body,
            total: meta["total"].as_u64(),
            etag,
        })
    }

    /// Record a fetched prefix against its ETag.
    ///
    /// Best effort throughout: a full disk or a read-only home should slow the tool down,
    /// never break it. An entry without an ETag is not stored at all, since there would be
    /// no way to prove later that it is still current.
    pub fn store(&self, url: &str, body: &[u8], total: Option<u64>, etag: Option<&str>) {
        let Some(etag) = etag else { return };
        let (body_path, meta_path) = self.paths(url);
        if create_private_dir(&self.dir).is_err() {
            return;
        }

        // Body first, sidecar second. A crash between the two leaves a body with no
        // metadata, which `load` reads as a miss. The reverse order could leave metadata
        // pointing at a body that was never written.
        if write_atomically(&body_path, body).is_err() {
            return;
        }
        let meta = serde_json::json!({
            "url": redact_url(url),
            "key2": second_key(url),
            "etag": etag,
            "len": body.len() as u64,
            "total": total,
        });
        let _ = write_atomically(&meta_path, meta.to_string().as_bytes());
    }
}

/// Write via a temporary file and rename, so a reader never sees a half-written entry.
///
/// The temporary name is unique per process and per call: `fit` reads files from eight
/// threads, and two of them sharing `key.tmp` could rename each other's half-written file
/// into place.
fn write_atomically(path: &Path, bytes: &[u8]) -> io::Result<()> {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = path.with_extension(format!("{}.{n}.tmp", std::process::id()));
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    options
        .open(&tmp)
        .and_then(|mut f| io::Write::write_all(&mut f, bytes))
        .and_then(|()| std::fs::rename(&tmp, path))
        .inspect_err(|_| {
            let _ = std::fs::remove_file(&tmp);
        })
}

/// Create `dir`, or take an existing one, for the user alone.
fn create_private_dir(dir: &Path) -> io::Result<()> {
    std::fs::create_dir_all(dir)?;
    make_private(dir, 0o700)
}

/// Take away what others may do with `path`. On Windows a profile is private already.
fn make_private(path: &Path, mode: u32) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if std::fs::metadata(path)?.permissions().mode() & 0o077 != 0 {
            std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode))?;
        }
    }
    #[cfg(not(unix))]
    let _ = (path, mode);
    Ok(())
}

/// Whether `path` is named as this cache names its files: a [`key`], then an extension.
fn is_ours(path: &Path) -> bool {
    path.file_name()
        .and_then(|n| n.to_str())
        .and_then(|n| n.split_once('.'))
        .is_some_and(|(k, _)| k.len() == 16 && k.bytes().all(|b| b.is_ascii_hexdigit()))
}

/// Bring a cache written by an older version up to what this one writes: no secret in a
/// sidecar, and no file another user can read.
///
/// An entry whose URL held a secret is kept under its new sidecar, so its header is still
/// not fetched again. A sidecar that is not JSON can serve nothing and may hold anything,
/// so it goes, as does a temporary file an interrupted run left behind.
fn secure_in(dir: &Path) -> io::Result<()> {
    let entries = match std::fs::read_dir(dir) {
        Ok(e) => e,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e),
    };
    make_private(dir, 0o700)?;
    let mut result = Ok(());
    for path in entries.flatten().map(|e| e.path()).filter(|p| is_ours(p)) {
        let secured = match path.extension().and_then(|e| e.to_str()) {
            Some("json") => secure_sidecar(dir, &path),
            Some("tmp") if is_abandoned(&path) => std::fs::remove_file(&path),
            _ => make_private(&path, 0o600),
        };
        match secured {
            // Another run got there first.
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => result = Err(e),
            Ok(()) => {}
        }
    }
    result
}

/// [`secure_in`] for one sidecar.
fn secure_sidecar(dir: &Path, path: &Path) -> io::Result<()> {
    let Ok(mut meta) = serde_json::from_slice::<serde_json::Value>(&std::fs::read(path)?) else {
        return std::fs::remove_file(path);
    };
    let url = meta["url"].as_str().unwrap_or_default().to_string();
    let shown = redact_url(&url);
    if shown == url {
        return make_private(path, 0o600);
    }
    meta["url"] = shown.into();
    meta["key2"] = second_key(&url).into();
    let new = dir.join(format!("{}.json", key(&url)));
    let body = path.with_extension("bin");
    if new != path && body.exists() {
        // Before the rename: the listing [`secure_in`] walks may not hold the new name.
        make_private(&body, 0o600)?;
        std::fs::rename(&body, new.with_extension("bin"))?;
    }
    // Replaced or gone: a sidecar that cannot be rewritten is not left with its secret.
    let written = write_atomically(&new, meta.to_string().as_bytes());
    if new != path || written.is_err() {
        std::fs::remove_file(path)?;
    }
    written
}

/// Whether a temporary file is too old for the write it belonged to to be running still.
fn is_abandoned(path: &Path) -> bool {
    std::fs::metadata(path)
        .and_then(|m| m.modified())
        .is_ok_and(|t| t.elapsed().is_ok_and(|age| age.as_secs() > 3600))
}

/// What the cache is holding right now.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub struct Stats {
    /// Cached headers. One entry is a body plus its metadata sidecar.
    pub entries: u64,
    /// Bytes on disk, both files counted.
    pub bytes: u64,
}

/// Measure the cache directory.
///
/// Entries are counted by their metadata sidecars, since a body without one is unreadable
/// and would otherwise be reported as something the cache can serve.
pub fn stats() -> io::Result<Stats> {
    match dir() {
        Some(dir) => {
            secure_in(&dir)?;
            stats_in(&dir)
        }
        None => Ok(Stats::default()),
    }
}

/// [`stats`] against an explicit directory.
///
/// The path is a parameter so this is testable against a fixture. A test that ran on
/// `~/.sift/cache` would be measuring — and, for [`clear_in`], deleting — whatever the
/// developer running it happened to have cached.
fn stats_in(dir: &Path) -> io::Result<Stats> {
    let mut s = Stats::default();
    let entries = match std::fs::read_dir(dir) {
        Ok(e) => e,
        // Never created, or caching is off. Nothing held is not an error.
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Stats::default()),
        Err(e) => return Err(e),
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if let Ok(meta) = entry.metadata() {
            s.bytes += meta.len();
        }
        if path.extension().is_some_and(|e| e == "json") {
            s.entries += 1;
        }
    }
    Ok(s)
}

/// Delete every cached header, returning what was freed.
///
/// # Why this exists rather than an eviction policy
///
/// Entries are validated, never expired: a `304` proves a cached header is still the file
/// on the server, so age alone is not evidence an entry is stale, and evicting on it would
/// throw away entries that are provably current. What the cache lacks is not a policy but
/// a bound — it grows with every distinct file inspected — and the honest fix for an
/// unbounded store whose contents are all equally valid is a command that empties it.
///
/// Removes the directory itself, so a partially-written entry from an interrupted run goes
/// with the rest rather than being skipped for having no sidecar.
pub fn clear() -> io::Result<Stats> {
    match dir() {
        Some(dir) => clear_in(&dir),
        None => Ok(Stats::default()),
    }
}

/// [`clear`] against an explicit directory.
fn clear_in(dir: &Path) -> io::Result<Stats> {
    let freed = stats_in(dir)?;
    match std::fs::remove_dir_all(dir) {
        Ok(()) => Ok(freed),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(Stats::default()),
        Err(e) => Err(e),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_key_is_stable_and_filesystem_safe() {
        let k = key("https://huggingface.co/org/repo/resolve/main/model.gguf");
        assert_eq!(
            k,
            key("https://huggingface.co/org/repo/resolve/main/model.gguf")
        );
        assert_eq!(k.len(), 16);
        assert!(k.chars().all(|c| c.is_ascii_hexdigit()));
    }

    #[test]
    fn different_urls_get_different_keys() {
        assert_ne!(key("https://a/x.gguf"), key("https://a/y.gguf"));
    }

    #[test]
    fn caching_is_switched_off_by_the_environment_variable() {
        // Tested on the pure rule rather than by setting the variable: tests share a
        // process, and an env var set in one leaks into every other running at the time.
        assert!(dir_from(Some("1".into()), Some("/home/u".into())).is_none());
        assert_eq!(
            dir_from(None, Some("/home/u".into())),
            Some(PathBuf::from("/home/u/.sift/cache/headers"))
        );
        assert!(dir_from(None, None).is_none());
    }

    #[test]
    fn a_stored_entry_round_trips_and_is_refused_for_another_url() {
        let d = tempfile::tempdir().expect("temp dir");
        let cache = Cache::at(d.path());
        let url = "https://example.invalid/a.gguf";
        cache.store(url, b"body", Some(99), Some("\"e1\""));
        let e = cache.load(url).expect("hit");
        assert_eq!(
            (e.body.as_slice(), e.total, e.etag.as_str()),
            (&b"body"[..], Some(99), "\"e1\"")
        );

        // Simulate a key collision: another URL's sidecar under this URL's key.
        let (_, meta) = cache.paths(url);
        let forged = serde_json::json!({"url": "https://other/b.gguf", "etag": "x", "len": 4});
        std::fs::write(meta, forged.to_string()).expect("write");
        assert!(cache.load(url).is_none(), "a collision must read as a miss");
    }

    #[test]
    fn two_queries_of_one_key_do_not_share_an_entry() {
        let d = tempfile::tempdir().expect("temp dir");
        let cache = Cache::at(d.path());
        let a = "https://h.invalid/m.gguf?file=ASX1UAT6hrP";
        let b = "https://h.invalid/m.gguf?file=R9UnZ2l3MjE";
        assert_eq!(key(a), key(b), "a real collision of the key");
        cache.store(a, b"body", Some(4), Some("\"e1\""));
        assert!(cache.load(b).is_none(), "the header of another file");
        assert!(cache.load(a).is_some());
    }

    #[test]
    fn a_signed_url_is_cached_without_its_signature() {
        let d = tempfile::tempdir().expect("temp dir");
        let cache = Cache::at(d.path().join("headers"));
        let url = "https://user:DEMO1@h.invalid/m.gguf?X-Sig=DEMO2";
        cache.store(url, b"body", Some(4), Some("\"e1\""));
        assert_eq!(cache.load(url).expect("hit").body, b"body");
        assert!(
            cache.load("https://h.invalid/m.gguf?X-Sig=OTHER").is_none(),
            "another query can be another file"
        );
        for e in std::fs::read_dir(d.path().join("headers"))
            .unwrap()
            .flatten()
        {
            let held = std::fs::read_to_string(e.path()).unwrap();
            assert!(!held.contains("DEMO"), "{held}");
            #[cfg(unix)]
            assert_eq!(mode(&e.path()), 0o600);
        }
        #[cfg(unix)]
        assert_eq!(mode(&d.path().join("headers")), 0o700);
    }

    #[cfg(unix)]
    fn mode(path: &Path) -> u32 {
        use std::os::unix::fs::PermissionsExt;
        std::fs::metadata(path).unwrap().permissions().mode() & 0o777
    }

    #[test]
    fn entries_of_older_versions_are_kept_without_their_secret() {
        let d = tempfile::tempdir().expect("temp dir");
        // As 0.8 wrote them: named after the hash of the whole URL, credentials included.
        let old = |name: &str, url: &str| {
            let meta = serde_json::json!({"url": url, "etag": "\"e1\"", "len": 4, "total": 9});
            std::fs::write(d.path().join(format!("{name}.json")), meta.to_string()).unwrap();
            std::fs::write(d.path().join(format!("{name}.bin")), b"body").unwrap();
        };
        let signed = "https://h.invalid/m.gguf?X-Sig=DEMO1";
        let plain = "https://h.invalid/plain.gguf";
        let login = "https://user:DEMO2@h.invalid/login.gguf";
        old(&key(signed), signed);
        old(&key(plain), plain);
        old("0123456789abcdef", login);
        std::fs::write(d.path().join("00000000000000aa.json"), "{\"url\":\"DEMO3").unwrap();
        std::fs::write(d.path().join("notes.json"), "not ours").unwrap();

        secure_in(d.path()).expect("secured");
        let cache = Cache::at(d.path());
        for url in [signed, plain, login] {
            let e = cache.load(url).unwrap_or_else(|| panic!("{url} was lost"));
            assert_eq!((e.body.as_slice(), e.total), (&b"body"[..], Some(9)));
        }
        let mut names = Vec::new();
        for e in std::fs::read_dir(d.path()).unwrap().flatten() {
            let held = std::fs::read_to_string(e.path()).unwrap();
            assert!(!held.contains("DEMO"), "{held}");
            names.push(e.file_name().into_string().unwrap());
        }
        assert_eq!(
            names.len(),
            7,
            "three entries and a stranger's file: {names:?}"
        );
        assert!(names.contains(&"notes.json".to_string()));
        secure_in(d.path()).expect("a second pass finds nothing to do");
        assert!(cache.load(login).is_some());
    }

    #[test]
    fn no_temporary_file_is_left_behind() {
        let d = tempfile::tempdir().expect("temp dir");
        let cache = Cache::at(d.path());
        for i in 0..4 {
            cache.store(&format!("https://x/{i}"), b"b", None, Some("e"));
        }
        let stray = std::fs::read_dir(d.path())
            .expect("dir")
            .flatten()
            .filter(|e| e.path().to_string_lossy().ends_with(".tmp"))
            .count();
        assert_eq!(stray, 0);
    }

    /// A cache directory holding `n` entries, plus one stray body from an interrupted run.
    fn fixture(n: usize) -> tempfile::TempDir {
        let d = tempfile::tempdir().expect("temp dir");
        for i in 0..n {
            std::fs::write(d.path().join(format!("{i:016x}.bin")), vec![0u8; 1024]).expect("body");
            std::fs::write(d.path().join(format!("{i:016x}.json")), r#"{"etag":"x"}"#)
                .expect("meta");
        }
        std::fs::write(d.path().join("deadbeef.bin"), vec![0u8; 512]).expect("orphan");
        d
    }

    #[test]
    fn entries_are_counted_by_what_can_actually_be_served() {
        // A body whose sidecar never landed cannot be validated, so it is not an entry —
        // but its bytes are still on the disk and must show in the size.
        let d = fixture(3);
        let s = stats_in(d.path()).expect("stats");
        assert_eq!(s.entries, 3, "the orphaned body is not a servable entry");
        assert_eq!(s.bytes, 3 * (1024 + 12) + 512, "but its bytes are counted");
    }

    #[test]
    fn clearing_reports_what_it_freed_and_leaves_nothing_behind() {
        let d = fixture(2);
        let before = stats_in(d.path()).expect("stats");
        let freed = clear_in(d.path()).expect("clear");
        assert_eq!(freed, before, "the report is what was actually there");
        assert_eq!(
            stats_in(d.path()).expect("stats after"),
            Stats::default(),
            "including the orphan, which an entry-by-entry sweep would have skipped"
        );
    }

    #[test]
    fn clearing_an_absent_cache_is_not_an_error() {
        // `sift cache clear` on a machine that has never fetched a header should say it
        // freed nothing, not fail.
        let d = tempfile::tempdir().expect("temp dir");
        let missing = d.path().join("never-created");
        assert_eq!(stats_in(&missing).expect("stats"), Stats::default());
        assert_eq!(clear_in(&missing).expect("clear"), Stats::default());
    }

    #[cfg(unix)]
    #[test]
    fn a_body_that_gets_a_new_name_is_private_whatever_the_folder_lists_first() {
        use std::os::unix::fs::PermissionsExt;
        let d = tempfile::tempdir().expect("temp dir");
        let url = "https://h.invalid/m.gguf?X-Sig=DEMO";
        let sidecar = d.path().join("0123456789abcdef.json");
        let body = d.path().join("0123456789abcdef.bin");
        std::fs::write(&sidecar, serde_json::json!({"url": url}).to_string()).unwrap();
        std::fs::write(&body, b"body").unwrap();
        std::fs::set_permissions(&body, std::fs::Permissions::from_mode(0o644)).unwrap();

        secure_sidecar(d.path(), &sidecar).expect("secured");
        assert_eq!(mode(&d.path().join(format!("{}.bin", key(url)))), 0o600);
    }

    #[test]
    fn an_entry_without_an_etag_is_not_stored() {
        // There would be no way to prove later that it is still current, and a cache that
        // cannot be validated is exactly what this design refuses.
        let d = tempfile::tempdir().expect("temp dir");
        let cache = Cache::at(d.path());
        let url = "https://example.invalid/no-etag.gguf";
        cache.store(url, b"body", Some(4), None);
        assert!(cache.load(url).is_none());
    }
}
