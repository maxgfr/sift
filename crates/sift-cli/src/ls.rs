//! `sift ls` — every local model, across tools that do not know about each other.
//!
//! LM Studio, Ollama and colibri each keep their own library and none of them can see the
//! others. A user with three engines installed has no way to answer "what do I already
//! have, and which of it actually runs well here" without opening three applications and
//! doing the arithmetic by hand.
//!
//! The two layouts are genuinely different and both are handled on their own terms:
//!
//! - **LM Studio, colibri and `~/.sift`** store weight files in a directory tree, so the
//!   path is the name. A model split across files is one model, and a safetensors model
//!   reads the `config.json` beside it.
//! - **The HuggingFace cache**, where `hf download`, mlx-lm and others put what they fetch,
//!   keeps one directory per repo and revision, and models that are not language models.
//! - **Ollama** stores content-addressed blobs — `blobs/sha256-<digest>`, no extension, no
//!   hint of what they are — and keeps the names in separate manifests. Listing the blob
//!   directory would report a pile of hashes, so the manifests are read instead and each
//!   model's weights layer is followed to its blob.

use crate::output::shown;
use anyhow::Result;
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::ffi::OsString;
use std::path::{Path, PathBuf};

/// A model found on this machine.
pub struct LocalModel {
    /// Which tool's library it came from.
    pub source: &'static str,
    /// Name as that tool would show it.
    pub name: String,
    /// Every file the model is stored in, in order. One for the ordinary case.
    pub paths: Vec<PathBuf>,
    pub size_bytes: u64,
    /// Other names the same weights go by (Ollama tags that share a blob).
    pub aliases: Vec<String>,
    /// Why this is not a whole model, when parts of it are missing.
    pub incomplete: Option<String>,
}

/// What a search of this machine yields.
#[derive(Default)]
pub struct Found {
    pub models: Vec<LocalModel>,
    /// Places that exist and could not be read, with the reason. Models in them are not
    /// listed, so without these the list would pass for the whole of it.
    pub unread: Vec<(PathBuf, String)>,
}

impl Found {
    /// Note a place that could not be read. One that is not there is no loss.
    fn note(&mut self, path: &Path, e: &std::io::Error) {
        if e.kind() != std::io::ErrorKind::NotFound {
            self.unread.push((path.to_path_buf(), e.to_string()));
        }
    }
}

/// The user's home directory: `HOME`, or `USERPROFILE` on Windows.
fn home_dir() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
}

/// Find every local model across the engines this knows about.
///
/// Missing directories are not an error: most machines have one or two of these engines,
/// and an absent library is the normal case rather than a failure.
pub fn discover() -> Found {
    let mut found = Found::default();
    let Some(home) = home_dir() else {
        let why = "HOME is not set, so no library can be found".to_string();
        found.unread.push((PathBuf::from("~"), why));
        return found;
    };

    if let Err(why) = lmstudio_settings(&home) {
        found.unread.push((home.join(LMSTUDIO_SETTINGS), why));
    }
    for (source, dir) in [
        ("LM Studio", lmstudio_models_dir(&home)),
        ("colibri", home.join(".colibri/models")),
        ("sift", home.join(".sift/models")),
    ] {
        let models = collect_weights(&dir, source, &mut found);
        found.models.extend(models);
    }
    let cache = hf_cache_dir(
        &home,
        std::env::var_os("HF_HUB_CACHE"),
        std::env::var_os("HUGGINGFACE_HUB_CACHE"),
        std::env::var_os("HF_HOME"),
        std::env::var_os("XDG_CACHE_HOME"),
    );
    let models = hf_cache_models(&cache, &mut found);
    found.models.extend(models);
    if let Some(dir) = ollama_models_dir(&home, &mut found) {
        let models = ollama_models(&dir, &mut found);
        found.models.extend(models);
    }

    found
        .models
        .sort_by(|a, b| a.source.cmp(b.source).then(a.name.cmp(&b.name)));
    found
}

const LMSTUDIO_SETTINGS: &str = ".lmstudio/settings.json";

/// LM Studio's settings, when it has some, or why they could not be read.
fn lmstudio_settings(home: &Path) -> Result<Option<serde_json::Value>, String> {
    let unread = |e: &dyn std::fmt::Display| {
        format!("it names LM Studio's model folder and could not be read: {e}")
    };
    match std::fs::read(home.join(LMSTUDIO_SETTINGS)) {
        Ok(text) => serde_json::from_slice(&text)
            .map(Some)
            .map_err(|e| unread(&e)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(unread(&e)),
    }
}

/// LM Studio's model folder: the one its settings name, else the default.
///
/// The folder can be moved in LM Studio's settings, which record it as `downloadsFolder`.
fn lmstudio_models_dir(home: &Path) -> PathBuf {
    lmstudio_settings(home)
        .ok()
        .flatten()
        .and_then(|v| v["downloadsFolder"].as_str().map(PathBuf::from))
        .filter(|p| p.is_dir())
        .unwrap_or_else(|| home.join(".lmstudio/models"))
}

/// The HuggingFace cache, found as `huggingface_hub` finds it: `HF_HUB_CACHE`, or its
/// deprecated name `HUGGINGFACE_HUB_CACHE`, else `hub` in `HF_HOME`, which defaults to
/// `$XDG_CACHE_HOME/huggingface` and then to `~/.cache/huggingface`.
fn hf_cache_dir(
    home: &Path,
    hub_cache: Option<OsString>,
    old_hub_cache: Option<OsString>,
    hf_home: Option<OsString>,
    xdg_cache_home: Option<OsString>,
) -> PathBuf {
    // An empty variable is an unset one, and a leading `~` is expanded.
    let path = |v: Option<OsString>| {
        let p = PathBuf::from(v.filter(|v| !v.is_empty())?);
        Some(match p.strip_prefix("~") {
            Ok(rest) => home.join(rest),
            Err(_) => p,
        })
    };
    path(hub_cache)
        .or_else(|| path(old_hub_cache))
        .unwrap_or_else(|| {
            path(hf_home)
                .unwrap_or_else(|| {
                    path(xdg_cache_home)
                        .unwrap_or_else(|| home.join(".cache"))
                        .join("huggingface")
                })
                .join("hub")
        })
}

/// The language models in a HuggingFace cache, named `org/repo/file`.
///
/// Each repo is read at one revision, the one `main` points at or else the newest: older
/// ones share blobs with it, and a file that did not change is one file on disk. A
/// safetensors file is listed only when its `config.json` names a generating architecture,
/// since image models, encoders and voices are cached here too.
fn hf_cache_models(root: &Path, unread: &mut Found) -> Vec<LocalModel> {
    let mut out = Vec::new();
    let repos = match std::fs::read_dir(root) {
        Ok(repos) => repos,
        Err(e) => {
            unread.note(root, &e);
            return out;
        }
    };
    for repo in repos.flatten() {
        let dir = repo.file_name().to_string_lossy().into_owned();
        let Some(id) = dir.strip_prefix("models--") else {
            continue;
        };
        let snapshots = repo.path().join("snapshots");
        let current = std::fs::read_to_string(repo.path().join("refs/main"))
            .map(|sha| snapshots.join(sha.trim()))
            .ok()
            .filter(|p| p.is_dir());
        let newest = || {
            let revisions = std::fs::read_dir(&snapshots).ok()?.flatten();
            let latest = revisions.max_by_key(|r| r.metadata().and_then(|m| m.modified()).ok())?;
            Some(latest.path())
        };
        let Some(snapshot) = current.or_else(newest) else {
            continue;
        };
        let id = PathBuf::from_iter(id.split("--"));
        for mut model in collect_weights(&snapshot, "HF cache", unread) {
            if model.paths.first().is_some_and(|p| generates(p)) {
                model.name = id.join(&model.name).to_string_lossy().into_owned();
                out.push(model);
            }
        }
    }
    out
}

/// Whether a cached weight file is a model that writes text, as far as its repo says.
fn generates(path: &Path) -> bool {
    if path.extension().is_some_and(|e| e == "gguf") {
        return true;
    }
    // One that could not be read is reported by [`collect_weights`].
    let config = path
        .parent()
        .and_then(|dir| crate::source::local_config(dir).ok()?);
    config.is_some_and(|config| {
        config["architectures"].as_array().is_some_and(|names| {
            names
                .iter()
                .filter_map(|n| n.as_str())
                .any(|n| n.ends_with("ForCausalLM") || n.ends_with("ForConditionalGeneration"))
        })
    })
}

/// Ollama's model store: `OLLAMA_MODELS`, the user's `~/.ollama/models`, or the system
/// service's `/usr/share/ollama/.ollama/models` that Linux packages install.
fn ollama_models_dir(home: &Path, unread: &mut Found) -> Option<PathBuf> {
    // An empty variable is an unset one, to Ollama too.
    if let Some(dir) = std::env::var_os("OLLAMA_MODELS").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(dir));
    }
    [
        home.join(".ollama/models"),
        PathBuf::from("/usr/share/ollama/.ollama/models"),
    ]
    .into_iter()
    .find(|d| match std::fs::metadata(d.join("manifests")) {
        Ok(m) => m.is_dir(),
        // The system service keeps its store to itself on some Linux distributions.
        Err(e) => {
            unread.note(d, &e);
            false
        }
    })
}

/// Every weight file under `root`, grouped into models.
///
/// Symlinks are followed — LM Studio users link models in from other disks — with a depth
/// bound and a set of canonical paths visited, so a link loop cannot hang the tool and a
/// file linked twice is listed once.
fn collect_weights(root: &Path, source: &'static str, unread: &mut Found) -> Vec<LocalModel> {
    let mut files: Vec<(PathBuf, u64)> = Vec::new();
    let mut seen: HashSet<PathBuf> = HashSet::new();
    walk(root, 0, &mut seen, &mut files, unread);

    let display = |p: &Path| {
        p.strip_prefix(root)
            .unwrap_or(p)
            .to_string_lossy()
            .to_string()
    };

    // A safetensors index names the files of its model, whatever they are called, so the
    // files it claims are one model before any name is looked at.
    let mut out = Vec::new();
    let is_safetensors = |p: &Path| p.extension().is_some_and(|e| e == "safetensors");
    let dirs: BTreeSet<PathBuf> = files
        .iter()
        .filter(|(p, _)| is_safetensors(p))
        .filter_map(|(p, _)| p.parent().map(Path::to_path_buf))
        .collect();
    let mut doubts: BTreeMap<PathBuf, String> = BTreeMap::new();
    for dir in dirs {
        if let Err(why) = crate::source::local_config(&dir) {
            unread.unread.push((dir.clone(), why.clone()));
            doubts.insert(dir.clone(), why);
        }
        let mut indexes = crate::source::local_indexes(&dir);
        // One left over from another conversion must not take the files of a whole model.
        indexes.sort_by_key(|i| i.as_ref().is_ok_and(|i| i.incomplete.is_some()));
        for index in indexes {
            let index = match index {
                Ok(index) => index,
                Err(why) => {
                    // Not known to be incomplete: nobody could tell.
                    unread.unread.push((dir.clone(), why.clone()));
                    doubts.insert(dir.clone(), why);
                    continue;
                }
            };
            let before = files.len();
            files.retain(|(p, _)| !index.found.contains(p));
            // Claimed by another index already, or listed where its links point.
            if files.len() == before {
                continue;
            }
            let size = |p: &PathBuf| std::fs::metadata(p).map_or(0, |m| m.len());
            out.push(LocalModel {
                source,
                name: display(&index.base),
                size_bytes: index.found.iter().map(size).sum(),
                paths: index.found,
                aliases: Vec::new(),
                incomplete: index.incomplete,
            });
        }
    }
    let doubt = |p: &Path| {
        let why = doubts.get(p.parent()?)?;
        is_safetensors(p).then(|| why.clone())
    };

    // Split models — `Model-00001-of-00003.gguf`, `model-00001-of-00002.safetensors` — are
    // one model each. Grouped on their directory and base name, so two quantizations in
    // one folder stay two models.
    let mut groups: BTreeMap<PathBuf, Vec<(u32, u32, PathBuf, u64)>> = BTreeMap::new();
    let mut whole = Vec::new();
    for (path, size) in files {
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        match sift_core::hub::shard_position(&name) {
            Some((base, index, total)) => groups
                .entry(path.with_file_name(base))
                .or_default()
                .push((index, total, path.clone(), size)),
            None => whole.push((path, size)),
        }
    }

    out.extend(whole.into_iter().map(|(path, size)| LocalModel {
        source,
        name: display(&path),
        incomplete: doubt(&path),
        paths: vec![path],
        size_bytes: size,
        aliases: Vec::new(),
    }));
    for (base, mut parts) in groups {
        parts.sort_by_key(|p| p.0);
        let expected = parts.iter().map(|p| p.1).max().unwrap_or(0);
        let set = sift_core::hub::ShardSet {
            base: sift_core::hub::RepoFile {
                path: display(&base),
                size: None,
            },
            parts: Vec::new(),
            indices: parts.iter().map(|p| p.0).collect(),
            expected,
            totals_agree: parts.iter().all(|p| p.1 == expected),
        };
        let incomplete = (!set.is_complete()).then(|| {
            format!(
                "only {} of its {expected} parts are here, so no engine can load it",
                parts.len()
            )
        });
        let incomplete = incomplete.or_else(|| doubt(&base));
        out.push(LocalModel {
            source,
            name: display(&base),
            size_bytes: parts.iter().map(|p| p.3).sum(),
            paths: parts.into_iter().map(|p| p.2).collect(),
            aliases: Vec::new(),
            incomplete,
        });
    }
    out
}

fn walk(
    dir: &Path,
    depth: u32,
    seen: &mut HashSet<PathBuf>,
    out: &mut Vec<(PathBuf, u64)>,
    unread: &mut Found,
) {
    if depth > 8 {
        return;
    }
    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(e) => return unread.note(dir, &e),
    };
    for entry in entries.flatten() {
        let path = entry.path();
        // `fs::metadata` follows symlinks; `DirEntry::metadata` would describe the link.
        let found = std::fs::metadata(&path).and_then(|m| Ok((m, std::fs::canonicalize(&path)?)));
        let (meta, canonical) = match found {
            Ok(found) => found,
            Err(e) => {
                unread.note(&path, &e);
                continue;
            }
        };
        if !seen.insert(canonical) {
            continue;
        }
        if meta.is_dir() {
            walk(&path, depth + 1, seen, out, unread);
            continue;
        }
        // MLX models ship as safetensors and live in the same libraries, so a scan for
        // `.gguf` alone reports a partial answer on any machine that has one.
        let is_weights = path
            .extension()
            .is_some_and(|e| e == "gguf" || e == "safetensors");
        // Vision projectors and speculative-decoding heads ship alongside a model and are
        // not one. Listing them as models would have the user trying to chat with an
        // encoder. The same rule the hub listing applies.
        let adjunct = sift_core::hub::RepoFile {
            path: path.to_string_lossy().to_string(),
            size: None,
        }
        .is_adjunct();
        if is_weights && !adjunct {
            out.push((path, meta.len()));
        }
    }
}

/// The name Ollama shows for a manifest at `parts` (host, namespace…, model, tag).
///
/// `registry.ollama.ai/library/qwen3/4b` is `qwen3:4b`; a user namespace on the same
/// registry keeps its namespace (`user/model:tag`); any other host keeps everything
/// (`hf.co/unsloth/Qwen3-GGUF:Q4_K_M`). Showing only the last two parts made an `hf.co`
/// pull and a library model of the same name indistinguishable.
fn ollama_name(parts: &[String]) -> Option<String> {
    let (tag, rest) = parts.split_last()?;
    let (model, prefix) = rest.split_last()?;
    let prefix: Vec<&str> = prefix.iter().map(String::as_str).collect();
    let path = match prefix.as_slice() {
        ["registry.ollama.ai", "library"] | [] => model.clone(),
        ["registry.ollama.ai", ns @ ..] => format!("{}/{model}", ns.join("/")),
        all => format!("{}/{model}", all.join("/")),
    };
    Some(format!("{path}:{tag}"))
}

/// Read Ollama's manifests and resolve each model to its weights blob.
///
/// The blob directory alone is unusable — `sha256-1a2b…` files with no extension and no
/// indication of which is a model, which a projector and which a template. The manifest
/// names the media type, so the model layer can be picked out and given its real name.
/// Several tags can point at one blob (`qwen3:latest` and `qwen3:8b`); that is one model
/// on disk, listed once with its other names alongside.
fn ollama_models(root: &Path, unread: &mut Found) -> Vec<LocalModel> {
    let manifests = root.join("manifests");
    let blobs = root.join("blobs");

    let mut files = Vec::new();
    collect_files(&manifests, 0, &mut files, unread);
    files.sort();

    let mut by_blob: BTreeMap<PathBuf, Vec<String>> = BTreeMap::new();
    for manifest in files {
        // `.DS_Store` and its like are not manifests.
        if manifest
            .file_name()
            .is_some_and(|n| n.to_string_lossy().starts_with('.'))
        {
            continue;
        }
        let read = std::fs::read(&manifest)
            .and_then(|text| Ok(serde_json::from_slice::<serde_json::Value>(&text)?));
        let json = match read {
            Ok(json) => json,
            Err(e) => {
                unread.note(&manifest, &e);
                continue;
            }
        };
        let Some(digest) = json["layers"].as_array().and_then(|ls| {
            ls.iter()
                .find(|l| l["mediaType"].as_str() == Some("application/vnd.ollama.image.model"))
                .and_then(|l| l["digest"].as_str())
        }) else {
            continue;
        };
        let rel = manifest.strip_prefix(&manifests).unwrap_or(&manifest);
        let parts: Vec<String> = rel
            .components()
            .map(|c| c.as_os_str().to_string_lossy().to_string())
            .collect();
        let Some(name) = ollama_name(&parts) else {
            continue;
        };
        // Digests are written `sha256:abc…` in the manifest and `sha256-abc…` on disk.
        by_blob
            .entry(blobs.join(digest.replace(':', "-")))
            .or_default()
            .push(name);
    }

    by_blob
        .into_iter()
        .map(|(blob, mut names)| {
            let size = std::fs::metadata(&blob).map(|m| m.len());
            names.sort();
            let name = names.remove(0);
            LocalModel {
                source: "Ollama",
                name,
                size_bytes: *size.as_ref().unwrap_or(&0),
                aliases: names,
                incomplete: size
                    .err()
                    .map(|e| format!("its weights are not in the store: {e}")),
                paths: vec![blob],
            }
        })
        .collect()
}

/// Collect every regular file under a directory, depth-bounded.
fn collect_files(dir: &Path, depth: u32, out: &mut Vec<PathBuf>, unread: &mut Found) {
    if depth > 8 {
        return;
    }
    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(e) => return unread.note(dir, &e),
    };
    for entry in entries.flatten() {
        let path = entry.path();
        match std::fs::metadata(&path) {
            Ok(m) if m.is_dir() => collect_files(&path, depth + 1, out, unread),
            Ok(_) => out.push(path),
            Err(_) => continue,
        }
    }
}

/// One local model, evaluated against this machine.
pub struct Row {
    pub model: LocalModel,
    /// `None` when the header could not be read.
    pub regime: Option<sift_core::engine::Regime>,
    pub bits_per_weight: Option<f64>,
    pub is_moe: bool,
    /// An embedding model: it encodes text and generates nothing, so it has no decode
    /// speed to estimate.
    pub is_embedding: bool,
    pub format: Option<sift_core::engine::Format>,
    pub bytes_per_token: u64,
    /// Tensors of a dtype this build cannot size, left out of `bits_per_weight`.
    pub dropped_tensors: u64,
    /// `None` when the model does not fit, where memory bandwidth no longer sets the pace,
    /// and for embedding models.
    pub est_tok_s: Option<f64>,
    /// Set when the header could not be read, so the row still appears rather than
    /// vanishing without explanation.
    pub error: Option<String>,
}

/// Evaluate every discovered model against this machine.
///
/// Headers are read in parallel on scoped threads, as `fit` reads remote ones: a library
/// of a dozen models is a dozen independent file reads.
pub fn evaluate(
    models: Vec<LocalModel>,
    mem_bytes_per_sec: f64,
    usable_ram: u64,
    context_tokens: u64,
) -> Vec<Row> {
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .clamp(1, 8)
        .min(models.len().max(1));
    let queue = std::sync::Mutex::new(models.into_iter().enumerate());
    let out = std::sync::Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| loop {
                let Some((i, m)) = queue.lock().expect("queue lock").next() else {
                    return;
                };
                let row = evaluate_one(m, mem_bytes_per_sec, usable_ram, context_tokens);
                out.lock().expect("results lock").push((i, row));
            });
        }
    });
    let mut rows = out.into_inner().expect("results lock");
    rows.sort_by_key(|(i, _)| *i);
    rows.into_iter().map(|(_, r)| r).collect()
}

/// Read a model that is all there. One that is not is told so in [`LocalModel::incomplete`].
fn read_whole(m: &mut LocalModel) -> Result<crate::source::Loaded> {
    if m.incomplete.is_none() {
        let loaded = crate::source::read_local(&m.paths)?;
        match loaded.problem {
            // Found in the headers: a renamed shard, a download that stopped.
            Some(why) => m.incomplete = Some(why),
            None => return Ok(loaded),
        }
    }
    anyhow::bail!("{}", m.incomplete.as_deref().unwrap_or_default())
}

/// Whether a model encodes rather than generates.
///
/// An embedding GGUF declares a pooling type, BERT-family architectures are encoders by
/// construction, and an embedding model built on a decoder (Qwen3-Embedding) says so in
/// its name.
fn is_embedding(shape: &sift_core::model::ModelShape, name: &str, pooling: bool) -> bool {
    let arch = shape
        .architecture()
        .unwrap_or_default()
        .to_ascii_lowercase();
    pooling || arch.contains("bert") || name.to_ascii_lowercase().contains("embed")
}

fn evaluate_one(
    mut m: LocalModel,
    mem_bytes_per_sec: f64,
    usable_ram: u64,
    context_tokens: u64,
) -> Row {
    use sift_core::engine::Regime;
    use sift_core::model;

    let crate::source::Loaded {
        shape,
        format,
        gguf,
        ..
    } = match read_whole(&mut m) {
        Ok(r) => r,
        Err(e) => return errored(m, format!("{e:#}")),
    };
    // Only embedding models declare a pooling type.
    let pooling = gguf.is_some_and(|g| g.arch_value("pooling_type").is_some());
    let embedding = is_embedding(&shape, &m.name, pooling);

    let (traffic, moe) = model::token_traffic(&shape);

    let kv = model::infer_kv_shape(&shape)
        .map(|k| k.bytes_at(context_tokens, model::KV_F16_BYTES))
        .unwrap_or(0);
    let regime = Regime::classify(m.size_bytes.saturating_add(kv), usable_ram);
    let efficiency = if moe.is_some() {
        crate::fit::MOE_EFFICIENCY
    } else {
        crate::fit::DENSE_EFFICIENCY
    };

    Row {
        regime: Some(regime),
        bits_per_weight: shape.bits_per_weight(),
        is_moe: moe.is_some(),
        is_embedding: embedding,
        format: Some(format),
        bytes_per_token: traffic.total(),
        dropped_tensors: shape.dropped_tensors,
        est_tok_s: match regime {
            _ if embedding => None,
            Regime::Fits | Regime::Tight => {
                Some(traffic.tokens_per_sec(mem_bytes_per_sec * efficiency, 0.0))
            }
            Regime::Oversized => None,
        },
        error: None,
        model: m,
    }
}

fn errored(model: LocalModel, why: String) -> Row {
    Row {
        model,
        regime: None,
        bits_per_weight: None,
        is_moe: false,
        is_embedding: false,
        format: None,
        bytes_per_token: 0,
        dropped_tensors: 0,
        est_tok_s: None,
        error: Some(why),
    }
}

/// Whether every place and every file could be read.
///
/// A model that is known to be incomplete is an answer, not a gap in the list.
pub fn is_complete(rows: &[Row], unread: &[(PathBuf, String)]) -> bool {
    let unreadable = |r: &Row| r.error.is_some() && r.model.incomplete.is_none();
    unread.is_empty() && !rows.iter().any(unreadable)
}

/// Print the table.
pub fn report(
    rows: &[Row],
    unread: &[(PathBuf, String)],
    context_tokens: u64,
    json: bool,
) -> Result<()> {
    if json {
        let items: Vec<_> = rows
            .iter()
            .map(|r| {
                serde_json::json!({
                    "source": r.model.source,
                    "name": r.model.name,
                    "aliases": r.model.aliases,
                    "path": r.model.paths.first().map(|p| p.display().to_string()),
                    "paths": r.model.paths.iter().map(|p| p.display().to_string()).collect::<Vec<_>>(),
                    "size_bytes": r.model.size_bytes,
                    "format": r.format,
                    // Null for a row whose header could not be read: "unknown" is not
                    // "does not fit".
                    "regime": r.regime,
                    "bits_per_weight": r.bits_per_weight,
                    "is_moe": r.is_moe,
                    "is_embedding": r.is_embedding,
                    "bytes_per_token": r.bytes_per_token,
                    "dropped_tensors": r.dropped_tensors,
                    "estimated_tokens_per_sec": r.est_tok_s,
                    "error": r.error,
                    // Why this is not a whole model. With `error` and without this, the
                    // file could not be read at all.
                    "incomplete": r.model.incomplete,
                })
            })
            .collect();
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "context_tokens": context_tokens,
                // False when a file or a folder could not be read, so that the list is
                // short of what is here.
                "complete": is_complete(rows, unread),
                "unread": unread.iter().map(|(path, why)| serde_json::json!({
                    "path": path.display().to_string(),
                    "reason": why,
                })).collect::<Vec<_>>(),
                "models": items,
            }))?
        );
        return Ok(());
    }

    for (path, why) in unread {
        println!(
            "  could not read {}: {why}\n  models in it are not listed.\n",
            shown(&path.to_string_lossy())
        );
    }
    if rows.is_empty() {
        println!("no local models found.");
        println!("  Looked in LM Studio's model folder, Ollama's store, the HuggingFace cache,");
        println!("  ~/.colibri/models and ~/.sift/models. If your library lives elsewhere, sift does not know");
        println!("  about it yet — that is a gap, not a claim that you have nothing.");
        return Ok(());
    }

    println!(
        "  {:<12} {:<44} {:>9} {:>7} {:>6} {:>10}",
        "engine", "model", "size", "fits", "bpw", "est tok/s"
    );
    for r in rows {
        if let Some(e) = &r.error {
            println!(
                "  {:<12} {:<44} {:>6.2} GB   {}: {}",
                r.model.source,
                truncate(&shown(&r.model.name), 44),
                r.model.size_bytes as f64 / 1e9,
                if r.model.incomplete.is_some() {
                    "incomplete"
                } else {
                    "unreadable"
                },
                shown(e),
            );
            continue;
        }
        let mut notes = vec![if r.is_moe { "moe" } else { "dense" }.to_string()];
        if r.is_embedding {
            notes.push("embedding".to_string());
        }
        if r.format == Some(sift_core::engine::Format::Mlx) {
            notes.push("mlx".to_string());
        }
        if r.model.paths.len() > 1 {
            notes.push(format!("{} parts", r.model.paths.len()));
        }
        if r.dropped_tensors > 0 {
            notes.push(format!("{} unsized tensors", r.dropped_tensors));
        }
        if !r.model.aliases.is_empty() {
            let aliases = r.model.aliases.join(", ");
            notes.push(format!("also {}", shown(&aliases)));
        }
        println!(
            "  {:<12} {:<44} {:>6.2} GB {:>7} {:>6} {:>10}  {}",
            r.model.source,
            truncate(&shown(&r.model.name), 44),
            r.model.size_bytes as f64 / 1e9,
            match r.regime {
                Some(sift_core::engine::Regime::Fits) => "yes",
                Some(sift_core::engine::Regime::Tight) => "tight",
                Some(sift_core::engine::Regime::Oversized) | None => "no",
            },
            match r.bits_per_weight {
                Some(b) => format!("{b:.2}"),
                None => "?".into(),
            },
            match r.est_tok_s {
                Some(t) => format!("{t:.0}"),
                None if r.is_embedding => "—".into(),
                None => "disk-bound".into(),
            },
            notes.join(", "),
        );
    }

    println!(
        "\n  fits assumes {context_tokens} tokens of context. tok/s are estimates from\n  \
         measured memory bandwidth, not measurements; embedding models generate nothing\n  \
         and get none."
    );
    Ok(())
}

/// Shorten a name to fit its column, keeping the end.
///
/// The end is what distinguishes `…-Q4_K_M` from `…-Q8_0`, so trimming from the front
/// keeps the part a reader needs.
fn truncate(s: &str, width: usize) -> String {
    let chars: Vec<char> = s.chars().collect();
    if chars.len() <= width {
        return s.to_string();
    }
    let tail: String = chars[chars.len() - (width - 1)..].iter().collect();
    format!("…{tail}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_short_name_is_left_alone() {
        assert_eq!(truncate("Qwen3-9B-Q4_K_M.gguf", 44), "Qwen3-9B-Q4_K_M.gguf");
    }

    #[test]
    fn a_long_name_keeps_its_end_because_that_is_the_quant() {
        // Trimming from the end would leave every row of a library reading the same, since
        // the vendor prefix is shared and the quantization is the last thing on the line.
        let long = "lmstudio-community/Some-Very-Long-Vendor-Name/Model-Name-Q4_K_M.gguf";
        let t = truncate(long, 30);
        assert_eq!(t.chars().count(), 30);
        assert!(t.starts_with('…'));
        assert!(t.ends_with("Q4_K_M.gguf"));
    }

    #[test]
    fn truncation_counts_characters_not_bytes() {
        // A name with non-ASCII in it must not panic on a byte boundary.
        let t = truncate("modèle-très-long-avec-des-accents-Q4_K_M.gguf", 20);
        assert_eq!(t.chars().count(), 20);
    }

    fn parts(p: &str) -> Vec<String> {
        p.split('/').map(str::to_owned).collect()
    }

    #[test]
    fn ollama_names_keep_their_namespace_and_host() {
        // Regression: only the last two path parts were shown, so `hf.co/…:Q4_K_M` read
        // as a bare `Qwen3-GGUF:Q4_K_M`.
        assert_eq!(
            ollama_name(&parts("registry.ollama.ai/library/qwen3/4b")).unwrap(),
            "qwen3:4b"
        );
        assert_eq!(
            ollama_name(&parts("registry.ollama.ai/someone/model/latest")).unwrap(),
            "someone/model:latest"
        );
        assert_eq!(
            ollama_name(&parts("hf.co/unsloth/Qwen3-GGUF/Q4_K_M")).unwrap(),
            "hf.co/unsloth/Qwen3-GGUF:Q4_K_M"
        );
    }

    fn write_manifest(root: &Path, rel: &str, digest: &str) {
        let p = root.join("manifests").join(rel);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        let m = serde_json::json!({"layers": [
            {"mediaType": "application/vnd.ollama.image.model", "digest": digest}
        ]});
        std::fs::write(p, m.to_string()).unwrap();
    }

    #[test]
    fn tags_sharing_a_blob_are_one_model_with_aliases() {
        let d = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(d.path().join("blobs")).unwrap();
        std::fs::write(d.path().join("blobs/sha256-aa"), vec![0u8; 10]).unwrap();
        write_manifest(
            d.path(),
            "registry.ollama.ai/library/qwen3/latest",
            "sha256:aa",
        );
        write_manifest(d.path(), "registry.ollama.ai/library/qwen3/8b", "sha256:aa");
        let models = ollama_models(d.path(), &mut Found::default());
        assert_eq!(models.len(), 1, "one blob on disk is one model");
        assert_eq!(models[0].name, "qwen3:8b");
        assert_eq!(models[0].aliases, ["qwen3:latest"]);
    }

    #[test]
    fn split_files_are_one_model_and_two_quants_in_a_folder_stay_two() {
        let d = tempfile::tempdir().unwrap();
        let dir = d.path().join("org/Model-GGUF");
        std::fs::create_dir_all(&dir).unwrap();
        for f in [
            "Model-Q8_0-00001-of-00002.gguf",
            "Model-Q8_0-00002-of-00002.gguf",
            "Model-Q4_K_M.gguf",
            "mmproj-F16.gguf",
            "eagle3-Model-BF16.gguf",
        ] {
            std::fs::write(dir.join(f), b"x").unwrap();
        }
        let mut models = collect_weights(d.path(), "LM Studio", &mut Found::default());
        models.sort_by(|a, b| a.name.cmp(&b.name));
        let names: Vec<&str> = models.iter().map(|m| m.name.as_str()).collect();
        // Names are paths relative to the library, in the platform's own separator.
        let rel = |f: &str| {
            Path::new("org")
                .join("Model-GGUF")
                .join(f)
                .to_string_lossy()
                .to_string()
        };
        assert_eq!(names, [rel("Model-Q4_K_M.gguf"), rel("Model-Q8_0.gguf")]);
        assert_eq!(models[1].paths.len(), 2);
        assert_eq!(models[1].size_bytes, 2);
    }

    #[test]
    fn a_split_model_with_a_part_missing_is_not_sized_as_a_smaller_model() {
        // A download still running, or one part deleted: the parts that are there summed to
        // a plausible size that "fits", with a speed, for a model no engine can load.
        let d = tempfile::tempdir().unwrap();
        for f in ["M-Q8_0-00001-of-00003.gguf", "M-Q8_0-00003-of-00003.gguf"] {
            std::fs::write(d.path().join(f), b"x").unwrap();
        }
        let rows = evaluate(
            collect_weights(d.path(), "LM Studio", &mut Found::default()),
            1e11,
            1 << 34,
            4096,
        );
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].regime, None);
        assert_eq!(rows[0].est_tok_s, None);
        let why = rows[0].error.as_deref().unwrap();
        assert!(why.contains("2 of its 3 parts"), "{why}");
    }

    #[test]
    fn the_huggingface_cache_lists_language_models_at_their_current_revision() {
        // `sift fit` tells people to run `hf download`, which puts the file here.
        let d = tempfile::tempdir().unwrap();
        let file = |rel: &str, body: &str| {
            let p = d.path().join(rel);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, body).unwrap();
        };
        let gguf = "models--unsloth--Qwen3-4B-GGUF";
        file(&format!("{gguf}/refs/main"), "bbb");
        file(&format!("{gguf}/snapshots/aaa/Qwen3-4B-Q8_0.gguf"), "old");
        file(&format!("{gguf}/snapshots/bbb/Qwen3-4B-Q4_K_M.gguf"), "new");
        let mlx = "models--mlx-community--Qwen3-4B-4bit/snapshots/ccc";
        file(&format!("{mlx}/model.safetensors"), "x");
        file(
            &format!("{mlx}/config.json"),
            r#"{"architectures": ["Qwen3ForCausalLM"]}"#,
        );
        // What else lives there: encoders, image models, datasets
        let clip = "models--openai--clip/snapshots/ddd";
        file(&format!("{clip}/model.safetensors"), "x");
        file(
            &format!("{clip}/config.json"),
            r#"{"architectures": ["CLIPModel"]}"#,
        );
        file("models--org--image/snapshots/eee/unet.safetensors", "x");
        file("datasets--org--set/snapshots/fff/data.gguf", "x");

        let mut names: Vec<String> = hf_cache_models(d.path(), &mut Found::default())
            .into_iter()
            .map(|m| m.name.replace('\\', "/"))
            .collect();
        names.sort();
        assert_eq!(
            names,
            [
                "mlx-community/Qwen3-4B-4bit/model.safetensors",
                "unsloth/Qwen3-4B-GGUF/Qwen3-4B-Q4_K_M.gguf",
            ]
        );
    }

    #[test]
    fn the_huggingface_cache_is_found_where_its_own_tools_put_it() {
        let home = Path::new("/home/u");
        let set = |v: &str| Some(std::ffi::OsString::from(v));
        for (hub, old_hub, hf_home, xdg, expected) in [
            (None, None, None, None, "/home/u/.cache/huggingface/hub"),
            (None, None, None, set("/x"), "/x/huggingface/hub"),
            (None, None, set("~/hf"), set("/x"), "/home/u/hf/hub"),
            (None, set("/old"), set("/hf"), None, "/old"),
            (set("/cache"), set("/old"), set("/hf"), None, "/cache"),
            (
                set(""),
                set(""),
                set(""),
                set(""),
                "/home/u/.cache/huggingface/hub",
            ),
        ] {
            assert_eq!(
                hf_cache_dir(home, hub, old_hub, hf_home, xdg),
                Path::new(expected)
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn symlinks_are_followed_and_a_file_linked_twice_is_listed_once() {
        let d = tempfile::tempdir().unwrap();
        let elsewhere = tempfile::tempdir().unwrap();
        std::fs::write(elsewhere.path().join("m.gguf"), b"x").unwrap();
        std::os::unix::fs::symlink(elsewhere.path(), d.path().join("linked")).unwrap();
        std::os::unix::fs::symlink(elsewhere.path(), d.path().join("again")).unwrap();
        // And a loop, which must not hang the walk.
        std::os::unix::fs::symlink(d.path(), d.path().join("loop")).unwrap();
        let models = collect_weights(d.path(), "LM Studio", &mut Found::default());
        assert_eq!(
            models.len(),
            1,
            "{:?}",
            models.iter().map(|m| &m.name).collect::<Vec<_>>()
        );
    }

    #[test]
    fn lm_studio_s_own_setting_names_its_model_folder() {
        let home = tempfile::tempdir().unwrap();
        let custom = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(home.path().join(".lmstudio")).unwrap();
        std::fs::write(
            home.path().join(".lmstudio/settings.json"),
            serde_json::json!({"downloadsFolder": custom.path()}).to_string(),
        )
        .unwrap();
        assert_eq!(lmstudio_models_dir(home.path()), custom.path());
        let bare = tempfile::tempdir().unwrap();
        assert_eq!(
            lmstudio_models_dir(bare.path()),
            bare.path().join(".lmstudio/models")
        );
    }

    #[test]
    fn an_unreadable_row_has_no_regime_rather_than_oversized() {
        let r = errored(
            LocalModel {
                source: "Ollama",
                name: "x".into(),
                paths: vec![],
                size_bytes: 1,
                aliases: vec![],
                incomplete: None,
            },
            "bad".into(),
        );
        assert_eq!(r.regime, None);
    }
}
