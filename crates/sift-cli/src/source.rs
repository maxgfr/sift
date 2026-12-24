//! Working out what the user meant by a model reference.
//!
//! One argument covers everything a user might reasonably type:
//!
//! ```text
//! ./model.gguf  ~/models/x.gguf  C:\m\x.gguf   a local file
//! unsloth/Qwen3-30B-A3B-GGUF                   a repo — pick a model from it
//! unsloth/Qwen3-30B-A3B-GGUF:Q4_K_M            a repo and a quantization
//! https://huggingface.co/org/repo/blob/main/x  a file on the hub, as a browser shows it
//! https://…/model.gguf                         any other URL
//! ```
//!
//! [`RepoRef::parse`] reads all of these, for every command, so `fit` and `inspect` cannot
//! disagree about what `org/repo:Q4_K_M` means. Resolution is ordered so that a path that
//! exists always wins: someone with a directory named `org/repo` should get their file,
//! not a network request.

use crate::output::{shell_arg, shown};
use anyhow::{bail, Context, Result};
use sift_core::http::redact_url;
use sift_core::hub::{self, HubFile, RepoFile};
use sift_core::model::{hf_url_at, Gguf, RemoteFile, Safetensors};
use std::path::{Path, PathBuf};

/// What a model reference names, before anything is fetched.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RepoRef {
    /// A path on this machine. It exists, or was unmistakably meant as a path.
    Path(PathBuf),
    /// A file on HuggingFace, at a revision.
    HubFile(HubFile),
    /// Any other URL.
    Url(String),
    /// An `org/repo`, optionally narrowed to one quantization.
    Repo { repo: String, quant: Option<String> },
}

impl RepoRef {
    /// Read a user-supplied reference. `quant_flag` is `--quant`, which may also be given
    /// inline as `repo:QUANT` — but not both differently.
    pub fn parse(reference: &str, quant_flag: Option<&str>) -> Result<Self> {
        let expanded = expand_home(reference);
        let as_path = Path::new(&expanded);
        if as_path.exists() {
            return Ok(RepoRef::Path(as_path.to_path_buf()));
        }

        let known = |repo: String| match hub::is_repo_id(&repo) {
            true => Ok(repo),
            false => bail!(
                "`{}` is not a name a HuggingFace repo can have",
                shown(&repo)
            ),
        };
        if let Some(f) = hub::parse_hub_url(reference) {
            return Ok(RepoRef::HubFile(HubFile {
                repo: known(f.repo)?,
                ..f
            }));
        }
        if let Some(repo) = hub_repo_url(reference) {
            return Ok(RepoRef::Repo {
                repo: known(repo)?,
                quant: quant_flag.map(str::to_owned),
            });
        }
        // Compared without case, as schemes are: `HTTPS://…` is not a file name.
        let scheme = reference.split_once("://").map(|(s, _)| s);
        if scheme.is_some_and(|s| ["http", "https"].iter().any(|k| s.eq_ignore_ascii_case(k))) {
            return Ok(RepoRef::Url(reference.to_string()));
        }

        // A path that does not exist is a typo, not a hub repo. Asking HuggingFace about
        // `/models/x.gguf` produces a 404 that reads as a network problem.
        if looks_like_path(reference) {
            bail!("no such file: {}", shown(&as_path.to_string_lossy()));
        }

        let (repo, inline) = split_quant(reference);
        let quant = match (inline, quant_flag) {
            (Some(a), Some(b)) if !a.eq_ignore_ascii_case(b) => {
                bail!("`{reference}` asks for {a} and --quant asks for {b}; name one quantization")
            }
            (a, b) => a.or(b).map(str::to_owned),
        };
        if !hub::is_repo_id(repo) {
            bail!(
                "`{}` is neither an existing path nor an `org/repo` reference.\n\
                 Try:  sift inspect ./model.gguf\n   \
                 or:  sift inspect unsloth/Qwen3-30B-A3B-GGUF:Q4_K_M",
                shown(reference)
            );
        }
        Ok(RepoRef::Repo {
            repo: repo.to_string(),
            quant,
        })
    }
}

/// `~` and `~/…` expanded to the home directory; anything else unchanged.
fn expand_home(reference: &str) -> String {
    let rest = match reference.strip_prefix('~') {
        Some(r) if r.is_empty() || r.starts_with('/') || r.starts_with('\\') => r,
        _ => return reference.to_string(),
    };
    match std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) {
        Some(home) => format!("{}{rest}", PathBuf::from(home).display()),
        None => reference.to_string(),
    }
}

/// `https://huggingface.co/org/repo` — a repo's page, with nothing after it.
fn hub_repo_url(url: &str) -> Option<String> {
    let rest = url
        .strip_prefix("https://huggingface.co/")
        .or_else(|| url.strip_prefix("https://hf.co/"))?;
    let rest = rest.split(['?', '#']).next()?.trim_end_matches('/');
    let mut it = rest.split('/');
    let (org, name) = (it.next()?, it.next()?);
    (it.next().is_none() && !org.is_empty() && !name.is_empty()).then(|| format!("{org}/{name}"))
}

/// A resolved model reference.
#[derive(Debug)]
pub enum Source {
    /// A model on this machine: the file named, or every part of the split model it is
    /// one shard of, in order.
    Local(LocalSet),
    /// A model on the network: one URL, or every part of a split model in order.
    Remote {
        urls: Vec<String>,
        label: String,
        /// The `org/repo` this was resolved from, when it was. A safetensors file keeps
        /// its architecture numbers in the repo's `config.json`, so knowing the repo is
        /// what makes KV sizing possible for that format.
        repo: Option<String>,
        /// The revision the URLs are pinned to, for fetching the matching `config.json`.
        revision: String,
        /// Why this is not known to be a whole model, from the repo's own indexes.
        incomplete: Option<String>,
    },
}

/// The files of one model on this machine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalSet {
    pub paths: Vec<PathBuf>,
    /// Why they are not known to be a whole model, from the index beside them.
    pub incomplete: Option<String>,
}

/// A model's shape, read from wherever it lives.
pub struct Loaded {
    pub shape: sift_core::model::ModelShape,
    /// Bytes over the network, for a remote source.
    pub fetched: Option<Fetched>,
    /// The weight format, which routing depends on.
    pub format: sift_core::engine::Format,
    /// The parsed GGUF directory of the first part, kept so a caller that needs its byte
    /// offsets does not fetch the header a second time.
    pub gguf: Option<Gguf>,
    /// The architecture as `config.json` names it, for a safetensors model that has one.
    /// Routing needs it for engines that run only some architectures.
    pub model_type: Option<String>,
    /// Why no engine should be recommended for this and no speed stated: the files are part
    /// of a model, are cut short, or contradict themselves.
    pub problem: Option<String>,
    /// Bytes the files take, when their sizes are known.
    pub file_bytes: Option<u64>,
}

impl Loaded {
    /// Refuse what [`Self::problem`] describes, for a command that would answer with
    /// confidence. `inspect` shows the problem instead.
    pub fn require_whole(&self, label: &str) -> Result<()> {
        match &self.problem {
            Some(why) => bail!("{} is not a whole model: {why}", shown(label)),
            None => Ok(()),
        }
    }
}

/// What keeps files that parsed from being a model to recommend, if anything does.
///
/// `ends` is what the files' own lengths say, part by part. The other two are what the
/// headers say: a renamed shard, and a file that holds a head or a projector.
fn problem_of(
    ends: impl IntoIterator<Item = Option<String>>,
    ggufs: &[Gguf],
    shape: &sift_core::model::ModelShape,
) -> Option<String> {
    ends.into_iter()
        .flatten()
        .next()
        .or_else(|| sift_core::model::split_defect(ggufs))
        .or_else(|| shape.empty_defect())
        .or_else(|| crate::fit::not_a_model(shape).map(str::to_owned))
        // Tensor names come from the file.
        .map(|why| shown(&why).into_owned())
}

/// Read a local model's shape from its files. Payload is never read.
///
/// Shared by `ls` and the commands that take one model, so that they cannot disagree about
/// which files make a model.
pub fn read_local(paths: &[PathBuf]) -> Result<Loaded> {
    let first = paths.first().context("a model with no parts")?;
    let lengths = paths
        .iter()
        .map(|p| std::fs::metadata(p).map(|m| m.len()))
        .collect::<Result<Vec<_>, _>>()
        .with_context(|| format!("reading {}", shown(&first.to_string_lossy())))?;
    let reading = |p: &Path| format!("reading {}", shown(&p.to_string_lossy()));
    let file_bytes = Some(lengths.iter().sum());

    if sift_core::engine::is_safetensors(&first.to_string_lossy()) {
        let mut parts = Vec::with_capacity(paths.len());
        for p in paths {
            let mut f = std::fs::File::open(p).with_context(|| reading(p))?;
            parts.push(Safetensors::parse(&mut f).with_context(|| reading(p))?);
        }
        let ends: Vec<_> = parts
            .iter()
            .zip(&lengths)
            .map(|(s, &n)| s.defect(n))
            .collect();
        let (config, unread) = match local_config(first.parent().unwrap_or(Path::new(""))) {
            Ok(config) => (config, None),
            Err(why) => (None, Some(why)),
        };
        let shape = sift_core::model::safetensors::model_shape(parts, config.as_ref());
        return Ok(Loaded {
            problem: problem_of(ends, &[], &shape).or(unread),
            shape,
            fetched: None,
            format: sift_core::engine::format_of(&first.to_string_lossy(), config.as_ref()),
            gguf: None,
            model_type: config
                .as_ref()
                .and_then(sift_core::engine::model_type_of)
                .map(str::to_owned),
            file_bytes,
        });
    }

    // `Gguf::open` buffers, so the header's thousands of small reads are not thousands of
    // syscalls.
    let parts = paths
        .iter()
        .map(|p| Gguf::open(p).with_context(|| reading(p)))
        .collect::<Result<Vec<_>>>()?;
    let ends = parts.iter().zip(&lengths).map(|(g, &n)| g.defect(n));
    let shape = sift_core::model::ModelShape::sharded(&parts).context("a model with no parts")?;
    Ok(Loaded {
        problem: problem_of(ends, &parts, &shape),
        shape,
        fetched: None,
        format: sift_core::engine::Format::Gguf,
        gguf: parts.into_iter().next(),
        model_type: None,
        file_bytes,
    })
}

/// Why a remote file whose size the server did not give cannot be vouched for.
pub const NO_SIZE: &str = "the server does not say how long the file is, so nothing shows \
                           that it is whole";

/// The `config.json` of a directory of safetensors files, if there is one, or why the one
/// that is there could not be read.
///
/// Every MLX and HuggingFace download keeps it there. Without it a 1-bit MLX model reads
/// as 23.8 bits per weight and its KV cache goes unsized.
pub fn local_config(dir: &Path) -> Result<Option<serde_json::Value>, String> {
    let unread = |e: &dyn std::fmt::Display| format!("its config.json could not be read: {e}");
    match std::fs::read(dir.join("config.json")) {
        Ok(text) => serde_json::from_slice(&text)
            .map(Some)
            .map_err(|e| unread(&e)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(unread(&e)),
    }
}

/// Bytes that crossed the network to read a remote model's shape.
///
/// Kept in two figures because they answer two different questions. `header` is the part
/// of the *model file* that was read, and zero means the cached header was revalidated
/// with a `304`. `config` is the repo's `config.json`, a separate small document that is
/// not part of the model at all, so folding it into the first figure would misreport a
/// cached header as a partial read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fetched {
    pub header: u64,
    pub config: u64,
}

impl Fetched {
    /// Everything that crossed the network, for the headline figure.
    pub fn total(self) -> u64 {
        self.header + self.config
    }
}

/// Split a `repo:QUANT` reference into its two halves.
///
/// Splits on the last colon so a URL-ish repo name is not mangled, and refuses a suffix
/// containing `/`, which would mean the colon was part of something else.
pub fn split_quant(reference: &str) -> (&str, Option<&str>) {
    match reference.rsplit_once(':') {
        // A trailing colon with nothing after it is a slip of the finger, not a
        // quantization, and not part of the repo name either.
        Some((repo, "")) => (repo, None),
        Some((repo, quant)) if !quant.contains('/') => (repo, Some(quant)),
        _ => (reference, None),
    }
}

/// Whether a reference that does not exist on disk was nonetheless meant as a path.
///
/// `org/repo` and `/models/x.gguf` both contain a slash; only the second should be answered
/// with "no such file" rather than a network request that fails with an HTTP status. A
/// weight-file extension, a leading `/`, `./`, `../` or `~`, or a Windows drive or UNC
/// prefix all settle it.
fn looks_like_path(reference: &str) -> bool {
    let lower = reference.to_ascii_lowercase();
    let b = reference.as_bytes();
    lower.ends_with(".gguf")
        || lower.ends_with(".safetensors")
        || reference.starts_with('/')
        || reference.starts_with("./")
        || reference.starts_with("../")
        || reference.starts_with(".\\")
        || reference.starts_with("..\\")
        || reference.starts_with('~')
        || reference.starts_with('\\')
        || (b.len() > 2
            && b[0].is_ascii_alphabetic()
            && b[1] == b':'
            && matches!(b[2], b'\\' | b'/'))
}

/// One model a repo offers: a single file, or every part of a split set.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Model {
    label: String,
    /// Where the label came from, to tell two models of the same label apart.
    path: String,
    parts: Vec<String>,
    size: u64,
    split: bool,
}

/// Every model a repo listing holds. Incomplete sets are not models: two of three shards
/// describe a model that cannot be loaded.
fn models(files: &[RepoFile], indexed: &[(String, Vec<String>)]) -> Vec<Model> {
    let (whole, sets) = hub::group_models(files, indexed);
    whole
        .iter()
        .map(|f| Model {
            label: f.quant_label(),
            path: f.path.clone(),
            parts: vec![f.path.clone()],
            size: f.size.unwrap_or(0),
            split: false,
        })
        .chain(sets.iter().filter(|s| s.is_complete()).map(|s| Model {
            label: s.base.quant_label(),
            path: s.base.path.clone(),
            parts: s.parts.iter().map(|p| p.path.clone()).collect(),
            size: s.size().unwrap_or(0),
            split: true,
        }))
        .collect()
}

impl Source {
    /// Resolve a user-supplied reference to something readable.
    ///
    /// `quant` optionally narrows a repo reference; it is also accepted inline as
    /// `repo:QUANT`.
    pub fn resolve(reference: &str, quant: Option<&str>) -> Result<Self> {
        match RepoRef::parse(reference, quant)? {
            RepoRef::Path(p) => {
                if p.is_dir() {
                    bail!("{}", directory_hint(&p));
                }
                Ok(Source::Local(local_parts(&p)))
            }
            RepoRef::HubFile(f) if f.path.ends_with(".safetensors") => {
                // What a safetensors file is part of, only the repo's indexes can say: the
                // parts need not be numbered.
                let listing = hub::list_weights(&f.repo, Some(&f.revision))?;
                let indexes =
                    hub::fetch_indexes(&f.repo, &f.revision, &listing.indexes, &listing.files);
                let (_, sets) = hub::group_models(&listing.files, &indexes.read);
                let set = sets
                    .iter()
                    .find(|s| s.parts.iter().any(|p| p.path == f.path));
                let whole = set.filter(|s| s.is_complete());
                let incomplete = indexes.doubt(&f.path).or_else(|| {
                    let s = set.filter(|s| !s.is_complete())?;
                    Some(format!(
                        "it is one of the {} files of {}, and the repo does not hold them all",
                        s.expected,
                        shown(&s.base.path)
                    ))
                });
                let label = RepoFile {
                    path: whole.map_or(&f.path, |s| &s.base.path).clone(),
                    size: None,
                }
                .quant_label();
                let parts = match whole {
                    Some(s) => s.parts.iter().map(|p| p.path.clone()).collect(),
                    None => vec![f.path.clone()],
                };
                Ok(Source::Remote {
                    urls: parts
                        .iter()
                        .map(|p| hf_url_at(&f.repo, &f.revision, p))
                        .collect(),
                    label: format!("{}:{label}", f.repo),
                    repo: Some(f.repo),
                    revision: f.revision,
                    incomplete,
                })
            }
            // A HuggingFace page URL — the `blob` form a browser shows, or `resolve` —
            // names a repo, a revision and a file. Read as a raw URL, the `blob` form
            // fetched an HTML page; read this way it is the file, with the repo's
            // config.json in reach.
            RepoRef::HubFile(f) => {
                // One shard of a split model is read with the rest of its set, which only
                // the repo listing can name.
                let shard_base = hub::shard_position(&f.path).map(|(base, _, _)| base);
                let set = match &shard_base {
                    Some(_) => {
                        let listing = hub::list_weights(&f.repo, Some(&f.revision))?;
                        parts_of(&listing.files, &[], &f.path)
                    }
                    None => None,
                };
                // A set is labelled as the model it is, not as the part that was named.
                let label = RepoFile {
                    path: match (&set, shard_base) {
                        (Some(_), Some(base)) => base,
                        _ => f.path.clone(),
                    },
                    size: None,
                }
                .quant_label();
                let parts = set.unwrap_or_else(|| vec![f.path.clone()]);
                Ok(Source::Remote {
                    urls: parts
                        .iter()
                        .map(|p| hf_url_at(&f.repo, &f.revision, p))
                        .collect(),
                    label: format!("{}:{label}", f.repo),
                    repo: Some(f.repo),
                    revision: f.revision,
                    incomplete: None,
                })
            }
            RepoRef::Url(url) => Ok(Source::Remote {
                label: url_label(&url),
                urls: vec![url],
                repo: None,
                revision: "main".to_string(),
                incomplete: None,
            }),
            RepoRef::Repo { repo, quant } => {
                let listing = hub::list_weights(&repo, None)?;
                let revision = listing.revision(None).to_string();
                let indexes =
                    hub::fetch_indexes(&repo, &revision, &listing.indexes, &listing.files);
                let offered = models(&listing.files, &indexes.read);
                let chosen = pick(&offered, quant.as_deref())
                    .with_context(|| format!("choosing a model from `{repo}`"))?;
                let incomplete = indexes.doubt(&chosen.parts[0]);
                Ok(Source::Remote {
                    urls: chosen
                        .parts
                        .iter()
                        .map(|p| hf_url_at(&repo, &revision, p))
                        .collect(),
                    label: format!("{repo}:{}", chosen.label),
                    repo: Some(repo),
                    revision,
                    incomplete,
                })
            }
        }
    }

    /// Whether this source names safetensors rather than GGUF.
    fn is_safetensors(&self) -> bool {
        use sift_core::engine::is_safetensors;
        match self {
            Source::Local(set) => set
                .paths
                .iter()
                .any(|p| is_safetensors(&p.to_string_lossy())),
            Source::Remote { urls, .. } => urls.iter().any(|u| is_safetensors(u)),
        }
    }

    /// What the names and indexes around the model say against it, before it is read.
    fn incomplete(&self) -> Option<&String> {
        match self {
            Source::Local(set) => set.incomplete.as_ref(),
            Source::Remote { incomplete, .. } => incomplete.as_ref(),
        }
    }

    /// Read the model's shape, whatever format it is in. Payload is never fetched.
    ///
    /// Returns the shape, its format and, for remote sources, how many bytes crossed the
    /// network — which callers print, because "we did not download the model" is a claim
    /// that should come with evidence. A split model is read part by part and merged,
    /// since each part carries only its own slice of the tensor directory.
    ///
    /// GGUF carries its architecture facts in its own header. A safetensors file keeps them
    /// in `config.json`: the repo's, when the reference named a repo, or the one beside a
    /// local file — the layout every MLX and HF download has. A bare file or URL with
    /// neither is reported as unsized, not guessed at.
    pub fn read_shape(&self) -> Result<Loaded> {
        let mut loaded = self.read_files()?;
        if let Some(why) = self.incomplete() {
            loaded.problem = Some(why.clone());
        } else if loaded.problem.is_none() {
            loaded.problem = self.lone_part().map(|(index, total, _)| {
                format!(
                    "its name says it is part {index} of {total} of a split model, and the \
                     other parts were not found with it"
                )
            });
        }
        Ok(loaded)
    }

    fn read_files(&self) -> Result<Loaded> {
        let safetensors = self.is_safetensors();
        let reading = |url: &str| format!("reading {}", redact_url(url));
        match self {
            Source::Local(set) => read_local(&set.paths),
            Source::Remote {
                urls,
                repo,
                revision,
                ..
            } if safetensors => {
                let read = each_part(urls, |_, url| {
                    let mut f = RemoteFile::new(url).with_initial_fetch(8);
                    let part = Safetensors::parse(&mut f).with_context(|| reading(url))?;
                    f.persist();
                    let end = f.total_size().map(|n| part.defect(n));
                    Ok(Part::of(part, end, &f))
                })?;
                let file_bytes = read.iter().map(|p| p.size).sum();
                let header = read.iter().map(|p| p.fetched).sum();
                let (parts, ends): (Vec<_>, Vec<_>) =
                    read.into_iter().map(|p| (p.header, p.defect)).unzip();
                // Counted, but separately from the header: "nothing was downloaded" is a
                // claim that should include every request made to back it, and a 660-byte
                // config must not turn a revalidated header into "0.00 MiB of the model
                // was read".
                let fetched = match repo {
                    Some(r) => hub::fetch_config(r, revision).context("reading config.json")?,
                    None => None,
                };
                let (config, n) = match fetched {
                    Some((cfg, n)) => (Some(cfg), n),
                    None => (None, 0),
                };
                let shape = sift_core::model::safetensors::model_shape(parts, config.as_ref());
                Ok(Loaded {
                    problem: problem_of(ends, &[], &shape),
                    shape,
                    fetched: Some(Fetched { header, config: n }),
                    format: sift_core::engine::format_of(&urls[0], config.as_ref()),
                    gguf: None,
                    model_type: config
                        .as_ref()
                        .and_then(sift_core::engine::model_type_of)
                        .map(str::to_owned),
                    file_bytes,
                })
            }
            Source::Remote { urls, .. } => {
                let read = each_part(urls, |i, url| {
                    let mut f = RemoteFile::new(url);
                    // Only the first part of a split model carries the tokenizer.
                    if i > 0 {
                        f = f.with_initial_fetch(64 << 10);
                    }
                    let part = Gguf::parse(&mut f).with_context(|| reading(url))?;
                    f.persist();
                    let end = f.total_size().map(|n| part.defect(n));
                    Ok(Part::of(part, end, &f))
                })?;
                let file_bytes = read.iter().map(|p| p.size).sum();
                let header = read.iter().map(|p| p.fetched).sum();
                let (parts, ends): (Vec<_>, Vec<_>) =
                    read.into_iter().map(|p| (p.header, p.defect)).unzip();
                let shape = sift_core::model::ModelShape::sharded(&parts)
                    .context("a model with no parts")?;
                Ok(Loaded {
                    problem: problem_of(ends, &parts, &shape),
                    shape,
                    fetched: Some(Fetched { header, config: 0 }),
                    format: sift_core::engine::Format::Gguf,
                    gguf: parts.into_iter().next(),
                    model_type: None,
                    file_bytes,
                })
            }
        }
    }

    /// Refuse one part of a split model whose other parts were not found.
    ///
    /// [`Source::resolve`] reads a part together with its set when the set is there. What
    /// is left is a fraction no engine can load, and an engine or a speed for it would be a
    /// confident answer about a model that does not exist. `inspect` still reads it.
    ///
    /// This is what names and indexes tell without reading a header. A part under another
    /// name is recognised once it is read: see [`Loaded::require_whole`].
    pub fn require_complete(&self) -> Result<()> {
        let label = self.label();
        if let Some(why) = self.incomplete() {
            bail!("{} is not a whole model: {why}", shown(&label));
        }
        match self.lone_part() {
            Some((index, total, only)) => bail!(
                "{} is part {index} of {total} of a split model, and the other parts were not \
                 found with it.\n\
                 For what this part alone holds:  sift inspect {}",
                shown(&label),
                pasteable(&only)
            ),
            None => Ok(()),
        }
    }

    /// The one file this source holds, when its name says it is part `index` of `total`.
    fn lone_part(&self) -> Option<(u32, u32, String)> {
        let only = match self {
            Source::Local(set) => match set.paths.as_slice() {
                [p] => p.to_string_lossy().into_owned(),
                _ => return None,
            },
            Source::Remote { urls, .. } => match urls.as_slice() {
                [u] => u.clone(),
                _ => return None,
            },
        };
        let path = match self {
            Source::Local(_) => only.as_str(),
            Source::Remote { .. } => only.split(['?', '#']).next().unwrap_or(&only),
        };
        let (_, index, total) = hub::shard_position(path).filter(|&(_, _, total)| total > 1)?;
        Some((index, total, only))
    }

    /// How to describe this source to a human.
    pub fn label(&self) -> String {
        match self {
            Source::Local(set) => set
                .paths
                .first()
                .map(|p| p.display().to_string())
                .unwrap_or_default(),
            Source::Remote { label, .. } => label.clone(),
        }
    }
}

/// Read every part of a remote model, eight at a time as `fit` does, and return them in
/// order. The error is the first part's that has one, as when they are read in turn.
fn each_part<T: Send + Sync>(
    urls: &[String],
    read: impl Fn(usize, &str) -> Result<T> + Sync,
) -> Result<Vec<T>> {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    let next = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let slots: Vec<std::sync::OnceLock<Result<T>>> =
        urls.iter().map(|_| std::sync::OnceLock::new()).collect();
    std::thread::scope(|scope| {
        for _ in 0..urls.len().min(8) {
            scope.spawn(|| {
                while !failed.load(Ordering::Relaxed) {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(url) = urls.get(i) else { return };
                    let part = read(i, url);
                    if part.is_err() {
                        failed.store(true, Ordering::Relaxed);
                    }
                    let _ = slots[i].set(part);
                }
            });
        }
    });
    // Parts are taken in order, so one that was not read comes after the one that failed.
    slots
        .into_iter()
        .map_while(std::sync::OnceLock::into_inner)
        .collect()
}

/// One part of a remote model, read.
struct Part<T> {
    header: T,
    /// Why the file is not the whole of what its header declares, if it is not.
    defect: Option<String>,
    size: Option<u64>,
    fetched: u64,
}

impl<T> Part<T> {
    /// `defect` is `None` when the server did not say how long the file is.
    fn of(header: T, defect: Option<Option<String>>, file: &RemoteFile) -> Self {
        Part {
            header,
            defect: defect.unwrap_or_else(|| Some(NO_SIZE.to_string())),
            size: file.total_size(),
            fetched: file.bytes_fetched(),
        }
    }
}

/// A model reference as a command to paste takes it, or a word to fill in when it cannot
/// be written: a URL with a secret in it is not printed, and some names no quoting saves.
pub fn pasteable(reference: &str) -> String {
    let whole = redact_url(reference) == reference;
    shell_arg(reference)
        .filter(|_| whole)
        .unwrap_or_else(|| "<the same reference>".to_string())
}

/// What a plain URL is called: its file name, without the query that may be its password.
fn url_label(url: &str) -> String {
    let clean = redact_url(url);
    let path = clean.split(['?', '#']).next().unwrap_or(&clean);
    match path.rsplit('/').next() {
        Some(name) if !name.is_empty() => name.to_string(),
        _ => clean,
    }
}

/// Every part of the split model `path` belongs to, in shard order, when `files` holds all
/// of them. `None` for a file that is a model on its own, or a part of an incomplete set.
///
/// A reference to one shard — a `-00002-of-00003` file, a browser URL to one — names a
/// model whose other parts hold the rest of its tensors. Read alone, every figure covers
/// that part only, and `route` and `plan` sized a fraction of the model without a word.
fn parts_of(
    files: &[RepoFile],
    indexed: &[(String, Vec<String>)],
    path: &str,
) -> Option<Vec<String>> {
    models(files, indexed)
        .into_iter()
        .find(|m| m.split && m.parts.iter().any(|p| p == path))
        .map(|m| m.parts)
}

/// A model an index in a local folder describes.
pub struct LocalIndex {
    /// The path the model would have as one file.
    pub base: PathBuf,
    /// The files it names that are here, in order.
    pub found: Vec<PathBuf>,
    /// Why the model is not whole, when files it names are not here.
    pub incomplete: Option<String>,
}

/// Every safetensors index in `dir`, or why it could not be read.
///
/// `hf download` puts the index beside the weights, and it is the only thing that says
/// which files make the model when they are not numbered.
pub fn local_indexes(dir: &Path) -> Vec<Result<LocalIndex, String>> {
    let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)
        .map(|entries| entries.flatten().map(|e| e.path()).collect())
        .unwrap_or_default();
    paths.retain(|p| p.to_string_lossy().ends_with(".safetensors.index.json"));
    paths.sort();
    paths.iter().filter_map(|p| local_index(dir, p)).collect()
}

/// One index of [`local_indexes`]; `None` when it names no file, or none that is here, as
/// an index left over from another conversion does.
fn local_index(dir: &Path, path: &Path) -> Option<Result<LocalIndex, String>> {
    let name = path.file_name()?.to_string_lossy().into_owned();
    let read = std::fs::read(path).map_err(|e| e.to_string());
    let index = match read.and_then(|b| serde_json::from_slice(&b).map_err(|e| e.to_string())) {
        Ok(json) => hub::index_parts("", &json),
        Err(e) => {
            return Some(Err(format!(
                "{}, which says what files the model is made of, could not be read: {e}",
                shown(&name)
            )))
        }
    };
    let (found, missing): (Vec<&String>, Vec<&String>) = index.iter().partition(|part| {
        // A path out of the folder is not a part of the model in it.
        let inside = Path::new(part)
            .components()
            .all(|c| matches!(c, std::path::Component::Normal(_)));
        inside && dir.join(part).is_file()
    });
    if found.is_empty() {
        return None;
    }
    let incomplete = missing.first().map(|first| {
        format!(
            "{} names {} files and {} of them {} not here, {} for one",
            shown(&name),
            index.len(),
            missing.len(),
            if missing.len() == 1 { "is" } else { "are" },
            shown(first)
        )
    });
    Some(Ok(LocalIndex {
        base: dir.join(name.trim_end_matches(".index.json")),
        found: found.iter().map(|p| dir.join(p)).collect(),
        incomplete,
    }))
}

/// Every part of the split model a local file belongs to, found beside it; the file
/// alone when it is not a part or its set is not all there.
///
/// An index beside the file decides, as it does for a repo; the `-0000x-of-0000N` in file
/// names is for the models that have none.
fn local_parts(path: &Path) -> LocalSet {
    let alone = |incomplete| LocalSet {
        paths: vec![path.to_path_buf()],
        incomplete,
    };
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return alone(None);
    };
    let dir = match path.parent() {
        Some(d) if !d.as_os_str().is_empty() => d,
        _ => Path::new("."),
    };
    let mut doubt = None;
    if name.ends_with(".safetensors") {
        let mut claims = Vec::new();
        for index in local_indexes(dir) {
            match index {
                Ok(i) if i.found.contains(&dir.join(name)) => claims.push(i),
                Ok(_) => {}
                Err(why) => doubt = Some(why),
            }
        }
        if let Some(whole) = claims.iter().find(|i| i.incomplete.is_none()) {
            return LocalSet {
                paths: whole.found.clone(),
                incomplete: None,
            };
        }
        if let Some(part) = claims.into_iter().next() {
            return alone(part.incomplete);
        }
    }
    if hub::shard_position(name).is_none() {
        return alone(doubt);
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return alone(doubt);
    };
    let files: Vec<RepoFile> = entries
        .flatten()
        .filter_map(|e| e.file_name().into_string().ok())
        .map(|path| RepoFile { path, size: None })
        .collect();
    match parts_of(&files, &[], name) {
        Some(parts) => LocalSet {
            paths: parts.into_iter().map(|p| path.with_file_name(p)).collect(),
            incomplete: doubt,
        },
        None => alone(doubt),
    }
}

/// What to say when a directory is passed where a model file was expected.
fn directory_hint(dir: &Path) -> String {
    let mut weights: Vec<String> = std::fs::read_dir(dir)
        .map(|entries| {
            entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    p.extension()
                        .is_some_and(|e| e == "gguf" || e == "safetensors")
                })
                .map(|p| p.display().to_string())
                .collect()
        })
        .unwrap_or_default();
    weights.sort();
    match weights.first() {
        Some(first) => format!(
            "{} is a directory; pass one of its weight files, e.g.\n  {}",
            shown(&dir.to_string_lossy()),
            pasteable(first)
        ),
        None => format!(
            "{} is a directory with no .gguf or .safetensors file in it",
            shown(&dir.to_string_lossy())
        ),
    }
}

/// Choose one model from a repo.
///
/// With no preference, the largest single file at the repo root, on the reasoning that a
/// repo's flagship quantization is usually its biggest one; a repo of split sets only
/// (every safetensors repo past a few GB) gets its largest complete set.
///
/// With a preference, an exact label wins, case-insensitively. Failing that a substring
/// match is accepted only when it is the only one: `Q4` against `IQ4_XS`, `Q4_0` and
/// `Q4_K_M` is a question, and answering it with the smallest silently inspected a
/// different file from the one meant.
fn pick<'a>(models: &'a [Model], quant: Option<&str>) -> Result<&'a Model> {
    if models.is_empty() {
        bail!(
            "no complete model in this repo: only some parts of a split model are listed, \
             which cannot be read as a model"
        );
    }
    let labels = || {
        models
            .iter()
            .map(|m| shown(&m.label))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let Some(want) = quant else {
        // At the repo root if anything is: a subdirectory holds an alternative — gpt-oss's
        // `original/` checkpoint, Unsloth's `BF16/` split — not the model a repo is named for.
        let root: Vec<&Model> = models.iter().filter(|m| !m.path.contains('/')).collect();
        let pool: Vec<&Model> = if root.is_empty() {
            models.iter().collect()
        } else {
            root
        };
        return pool
            .iter()
            .filter(|m| !m.split)
            .max_by_key(|m| m.size)
            .or_else(|| pool.iter().max_by_key(|m| m.size))
            .copied()
            .context("no candidate models");
    };

    let exact: Vec<&Model> = models
        .iter()
        .filter(|m| m.label.eq_ignore_ascii_case(want))
        .collect();
    let matches = if exact.is_empty() {
        let up = want.to_ascii_uppercase();
        models
            .iter()
            .filter(|m| m.label.to_ascii_uppercase().contains(&up))
            .collect()
    } else {
        exact
    };
    match matches.as_slice() {
        [one] => Ok(one),
        [] => bail!(
            "no file matching quantization `{}`. Available: {}",
            shown(want),
            labels()
        ),
        several => bail!(
            "`{}` matches {}; name one",
            shown(want),
            several
                .iter()
                .map(
                    |m| if several.iter().filter(|o| o.label == m.label).count() > 1 {
                        shown(&m.path)
                    } else {
                        shown(&m.label)
                    }
                )
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// [`pick`] over a listing, owning its answer.
    fn choose(files: &[RepoFile], quant: Option<&str>) -> Result<Model> {
        pick(&models(files, &[]), quant).cloned()
    }

    fn f(path: &str, size: u64) -> RepoFile {
        RepoFile {
            path: path.into(),
            size: Some(size),
        }
    }

    #[test]
    fn an_explicit_quant_is_honoured() {
        let files = vec![f("M-Q2_K.gguf", 10), f("M-Q4_K_M.gguf", 20)];
        assert_eq!(
            choose(&files, Some("Q4_K_M")).unwrap().path,
            "M-Q4_K_M.gguf"
        );
    }

    #[test]
    fn a_partial_quant_matches_by_substring() {
        let files = vec![f("M-Q2_K.gguf", 10), f("M-Q4_K_M.gguf", 20)];
        assert_eq!(choose(&files, Some("Q4")).unwrap().path, "M-Q4_K_M.gguf");
    }

    #[test]
    fn quant_matching_is_case_insensitive() {
        let files = vec![f("M-Q4_K_M.gguf", 20)];
        assert_eq!(
            choose(&files, Some("q4_k_m")).unwrap().path,
            "M-Q4_K_M.gguf"
        );
    }

    #[test]
    fn shards_are_never_chosen() {
        // A shard's header describes part of a model; reporting it as the model would be
        // wrong in a way the user cannot see.
        let files = vec![f("M-BF16-00001-of-00002.gguf", 100), f("M-Q4_K_M.gguf", 20)];
        assert_eq!(choose(&files, None).unwrap().path, "M-Q4_K_M.gguf");
    }

    #[test]
    fn a_repo_of_only_shards_is_an_error_not_a_silent_wrong_answer() {
        let files = vec![f("M-BF16-00001-of-00002.gguf", 100)];
        assert!(choose(&files, None).is_err());
    }

    #[test]
    fn an_unknown_quant_lists_what_was_available() {
        let files = vec![f("M-Q2_K.gguf", 10)];
        let err = choose(&files, Some("Q8_0")).unwrap_err().to_string();
        assert!(
            err.contains("Q8_0"),
            "the error should name what was asked for: {err}"
        );
    }

    #[test]
    fn an_ambiguous_partial_quant_asks_rather_than_picking_the_smallest() {
        // Regression: `Q4` silently became IQ4_XS, the smallest of five matches.
        let files = vec![
            f("M-IQ4_XS.gguf", 16),
            f("M-Q4_0.gguf", 17),
            f("M-Q4_K_M.gguf", 18),
        ];
        let err = choose(&files, Some("Q4")).unwrap_err().to_string();
        assert!(err.contains("name one"), "{err}");
        assert!(err.contains("IQ4_XS") && err.contains("Q4_K_M"), "{err}");
    }

    #[test]
    fn the_model_label_of_a_safetensors_repo_matches_without_case() {
        let files = vec![
            f("model-00001-of-00002.safetensors", 5),
            f("model-00002-of-00002.safetensors", 5),
        ];
        let m = choose(&files, Some("MODEL")).unwrap();
        assert_eq!(m.parts.len(), 2, "every part of the set, in order");
        assert_eq!(m.parts[0], "model-00001-of-00002.safetensors");
    }

    #[test]
    fn a_split_safetensors_repo_is_one_readable_model() {
        // Regression: a repo holding only `model-0000x-of-0000N.safetensors` could not be
        // inspected at all — "this repo only contains split shards".
        let files = vec![
            f("model-00002-of-00002.safetensors", 4),
            f("model-00001-of-00002.safetensors", 4),
        ];
        let m = choose(&files, None).unwrap();
        assert!(m.split);
        assert_eq!(m.size, 8);
    }

    #[test]
    fn a_root_level_model_is_preferred_over_one_in_a_subdirectory() {
        // gpt-oss-20b keeps its original-format checkpoint in `original/` beside the
        // transformers one at the root; the root one is what every engine loads.
        let files = vec![
            f("original/model.safetensors", 13),
            f("model-00000-of-00002.safetensors", 4),
            f("model-00001-of-00002.safetensors", 4),
            f("model-00002-of-00002.safetensors", 4),
        ];
        let m = choose(&files, None).unwrap();
        assert_eq!(m.parts.len(), 3, "picked {:?}", m.path);
    }

    #[test]
    fn an_inline_quant_and_a_conflicting_flag_are_refused() {
        let err = RepoRef::parse("org/repo:Q4_K_M", Some("Q8_0"))
            .unwrap_err()
            .to_string();
        assert!(err.contains("name one"), "{err}");
        // The same quantization twice is not a conflict.
        assert_eq!(
            RepoRef::parse("org/repo:q8_0", Some("Q8_0")).unwrap(),
            RepoRef::Repo {
                repo: "org/repo".into(),
                quant: Some("q8_0".into())
            }
        );
    }

    #[test]
    fn references_are_classified_without_touching_the_network() {
        assert!(matches!(
            RepoRef::parse("https://huggingface.co/o/r/blob/main/x.gguf", None).unwrap(),
            RepoRef::HubFile(_)
        ));
        assert_eq!(
            RepoRef::parse("https://huggingface.co/unsloth/Qwen3-30B-A3B-GGUF", None).unwrap(),
            RepoRef::Repo {
                repo: "unsloth/Qwen3-30B-A3B-GGUF".into(),
                quant: None
            }
        );
        assert!(matches!(
            RepoRef::parse("https://example.com/m.gguf", None).unwrap(),
            RepoRef::Url(_)
        ));
        assert!(RepoRef::parse("org/repo/extra", None).is_err());
    }

    #[test]
    fn a_tilde_is_expanded_to_the_home_directory() {
        let home = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE"));
        if let Some(home) = home {
            let want = format!("{}/models/x.gguf", PathBuf::from(home).display());
            assert_eq!(expand_home("~/models/x.gguf"), want);
        }
        assert_eq!(
            expand_home("~user/x"),
            "~user/x",
            "only the caller's own home"
        );
    }

    #[test]
    fn a_directory_is_answered_with_the_weight_files_inside_it() {
        let d = tempfile::tempdir().unwrap();
        std::fs::write(d.path().join("model.safetensors"), b"x").unwrap();
        let err = Source::resolve(d.path().to_str().unwrap(), None)
            .unwrap_err()
            .to_string();
        assert!(err.contains("is a directory"), "{err}");
        assert!(err.contains("model.safetensors"), "{err}");
    }

    /// A safetensors file holding one F32 tensor of `n` elements.
    fn safetensors_file(path: &Path, name: &str, n: u64) {
        let header = format!(
            r#"{{"{name}":{{"dtype":"F32","shape":[{n}],"data_offsets":[0,{}]}}}}"#,
            n * 4
        );
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        bytes.resize(bytes.len() + (n * 4) as usize, 0);
        std::fs::write(path, bytes).unwrap();
    }

    #[test]
    fn a_local_shard_is_read_with_every_other_part_of_its_model() {
        // `sift route model-00001-of-00002.safetensors` sized half the model and routed on
        // it, saying nothing: each shard holds only its own slice of the tensors.
        let d = tempfile::tempdir().unwrap();
        safetensors_file(&d.path().join("model-00001-of-00002.safetensors"), "a", 16);
        safetensors_file(&d.path().join("model-00002-of-00002.safetensors"), "b", 48);
        // A part of some other set beside it is not part of this one.
        safetensors_file(&d.path().join("other-00001-of-00002.safetensors"), "c", 8);

        let second = d.path().join("model-00002-of-00002.safetensors");
        let shape = Source::resolve(second.to_str().unwrap(), None)
            .unwrap()
            .read_shape()
            .unwrap()
            .shape;
        assert_eq!(shape.shard_count, 2);
        assert_eq!(shape.total_tensor_bytes(), (16 + 48) * 4);

        // A set missing a part cannot be read as a whole, so the file stays on its own.
        let lone = d.path().join("other-00001-of-00002.safetensors");
        let shape = Source::resolve(lone.to_str().unwrap(), None)
            .unwrap()
            .read_shape()
            .unwrap()
            .shape;
        assert_eq!(shape.shard_count, 1);
    }

    #[test]
    fn a_hub_shard_is_widened_to_its_complete_set() {
        let files = vec![
            f("Q4_K_M/M-Q4_K_M-00002-of-00003.gguf", 1),
            f("Q4_K_M/M-Q4_K_M-00001-of-00003.gguf", 1),
            f("Q4_K_M/M-Q4_K_M-00003-of-00003.gguf", 1),
            f("M-Q8_0-00001-of-00002.gguf", 1),
            f("M-Q2_K.gguf", 1),
        ];
        assert_eq!(
            parts_of(&files, &[], "Q4_K_M/M-Q4_K_M-00002-of-00003.gguf"),
            Some(vec![
                "Q4_K_M/M-Q4_K_M-00001-of-00003.gguf".to_string(),
                "Q4_K_M/M-Q4_K_M-00002-of-00003.gguf".to_string(),
                "Q4_K_M/M-Q4_K_M-00003-of-00003.gguf".to_string(),
            ])
        );
        assert_eq!(parts_of(&files, &[], "M-Q8_0-00001-of-00002.gguf"), None);
        assert_eq!(parts_of(&files, &[], "M-Q2_K.gguf"), None);
    }

    #[test]
    fn a_bare_word_is_rejected_with_guidance_rather_than_a_network_call() {
        let err = Source::resolve("qwen3", None).unwrap_err().to_string();
        assert!(
            err.contains("org/repo"),
            "should explain the expected form: {err}"
        );
    }

    #[test]
    fn a_hub_blob_url_resolves_to_the_file_at_its_revision() {
        // Regression: the `blob` URL a browser shows was fetched as-is, which returned an
        // HTML page and failed as a 404 from the parser's side.
        let s = Source::resolve(
            "https://huggingface.co/unsloth/Qwen3-30B-A3B-GGUF/blob/main/Qwen3-30B-A3B-Q4_K_M.gguf",
            None,
        )
        .unwrap();
        match s {
            Source::Remote {
                urls, label, repo, ..
            } => {
                assert_eq!(
                    urls[0],
                    "https://huggingface.co/unsloth/Qwen3-30B-A3B-GGUF/resolve/main/Qwen3-30B-A3B-Q4_K_M.gguf"
                );
                assert_eq!(label, "unsloth/Qwen3-30B-A3B-GGUF:Q4_K_M");
                assert_eq!(repo.as_deref(), Some("unsloth/Qwen3-30B-A3B-GGUF"));
            }
            other => panic!("expected a remote source, got {other:?}"),
        }
    }

    #[test]
    fn urls_are_passed_through() {
        let s = Source::resolve("https://example.com/a/model.gguf", None).unwrap();
        assert_eq!(s.label(), "model.gguf");
    }

    #[test]
    fn a_missing_path_is_reported_as_missing_not_asked_of_the_hub() {
        // `/nonexistent/x.gguf` contains a slash, which is all an `org/repo` needs. It must
        // still be answered as a file that is not there, without a network request.
        for reference in [
            "/nonexistent/model.gguf",
            "./missing.gguf",
            "../missing/model.safetensors",
            "~/models/missing.gguf",
            "models/missing.gguf",
            "org/repo.safetensors",
            "C:\\models\\missing.gguf",
            "C:\\x.gguf",
            ".\\missing.gguf",
        ] {
            let err = Source::resolve(reference, None).unwrap_err().to_string();
            assert!(
                err.contains("no such file"),
                "{reference} should be treated as a path: {err}"
            );
        }
    }

    #[test]
    fn a_repo_reference_is_not_mistaken_for_a_path() {
        assert!(!looks_like_path("unsloth/Qwen3-30B-A3B-GGUF"));
        assert!(!looks_like_path("unsloth/Qwen3-30B-A3B-GGUF:Q4_K_M"));
        assert!(!looks_like_path("Qwen/Qwen2.5-0.5B-Instruct"));
        assert!(
            looks_like_path("C:\\models"),
            "a drive path without an extension"
        );
        assert!(!looks_like_path("C:x"), "not a drive path");
    }

    #[test]
    fn an_inline_quant_is_split_off_the_repo() {
        assert_eq!(
            split_quant("unsloth/Qwen3-30B-A3B-GGUF:Q4_K_M"),
            ("unsloth/Qwen3-30B-A3B-GGUF", Some("Q4_K_M"))
        );
        assert_eq!(
            split_quant("unsloth/Qwen3-30B-A3B-GGUF"),
            ("unsloth/Qwen3-30B-A3B-GGUF", None)
        );
    }

    #[test]
    fn a_colon_followed_by_a_slash_is_not_a_quant() {
        // A URL-shaped string reaching here must survive intact.
        assert_eq!(
            split_quant("https://example.com/a/b"),
            ("https://example.com/a/b", None)
        );
        // A trailing colon is dropped rather than sent to the hub as part of the name.
        assert_eq!(split_quant("org/repo:"), ("org/repo", None));
    }

    #[test]
    fn one_part_of_an_incomplete_local_set_is_named_as_such() {
        // `route` recommended an engine, and `plan` a speed, for a third of a model that
        // cannot be loaded.
        let d = tempfile::tempdir().unwrap();
        let part = d.path().join("M-Q8_0-00002-of-00003.gguf");
        std::fs::write(&part, b"x").unwrap();
        let src = Source::resolve(part.to_str().unwrap(), None).unwrap();
        let why = src.require_complete().unwrap_err().to_string();
        assert!(why.contains("part 2 of 3"), "{why}");

        for f in ["M-Q8_0-00001-of-00003.gguf", "M-Q8_0-00003-of-00003.gguf"] {
            std::fs::write(d.path().join(f), b"x").unwrap();
        }
        let src = Source::resolve(part.to_str().unwrap(), None).unwrap();
        assert!(src.require_complete().is_ok());
        let whole = d.path().join("M.gguf");
        std::fs::write(&whole, b"x").unwrap();
        let src = Source::resolve(whole.to_str().unwrap(), None).unwrap();
        assert!(src.require_complete().is_ok());
    }
}
