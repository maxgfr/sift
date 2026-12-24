//! What the built binary makes of names, addresses and files it did not choose: hostile
//! file names, signed URLs, parts of models, downloads that stopped, requests that failed.
//!
//! The models are a few hundred bytes made here, the hub is a server on this machine.

use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::Command;

/// What a run printed and how it ended.
#[derive(Debug)]
struct Ran {
    code: Option<i32>,
    stdout: String,
    stderr: String,
}

impl Ran {
    fn json(&self) -> Value {
        serde_json::from_str(&self.stdout).unwrap_or_else(|e| panic!("{e}: {self:?}"))
    }

    fn everything(&self) -> String {
        format!("{}{}", self.stdout, self.stderr)
    }
}

/// `sift` in a home of its own, with none of the settings of the machine it runs on.
fn sift(home: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_sift"));
    cmd.env("HOME", home).env("USERPROFILE", home);
    for name in [
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
        "HF_TOKEN_PATH",
        "HF_HOME",
        "HF_HUB_CACHE",
        "HUGGINGFACE_HUB_CACHE",
        "XDG_CACHE_HOME",
        "OLLAMA_MODELS",
        "SIFT_NO_CACHE",
        "http_proxy",
        "https_proxy",
        "HTTPS_PROXY",
        "all_proxy",
        "ALL_PROXY",
    ] {
        cmd.env_remove(name);
    }
    cmd
}

/// Run one command at a time: `fit`, `ls`, `route` and `doctor` each fill half a gigabyte to
/// measure the memory, and the tests of this file run at once.
fn run(cmd: &mut Command) -> Ran {
    static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _one = ONE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let out = cmd.output().unwrap();
    Ran {
        code: out.status.code(),
        stdout: String::from_utf8(out.stdout).unwrap(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
    }
}

fn gguf_string(s: &str) -> Vec<u8> {
    [&(s.len() as u64).to_le_bytes()[..], s.as_bytes()].concat()
}

/// A GGUF of a two-layer model, with `split.no` and `split.count` when it is one part.
fn gguf(split: Option<(u16, u16)>) -> Vec<u8> {
    let names = [
        "token_embd.weight",
        "blk.0.attn_q.weight",
        "blk.0.ffn_up.weight",
        "blk.1.attn_q.weight",
        "blk.1.ffn_up.weight",
        "output.weight",
    ];
    gguf_with(split, &names)
}

fn gguf_with(split: Option<(u16, u16)>, tensors: &[&str]) -> Vec<u8> {
    const U16: u32 = 2;
    const U32: u32 = 4;
    const STRING: u32 = 8;
    let mut kv: Vec<(&str, u32, Vec<u8>)> = vec![
        ("general.architecture", STRING, gguf_string("llama")),
        ("llama.block_count", U32, 2u32.to_le_bytes().to_vec()),
        ("llama.context_length", U32, 8192u32.to_le_bytes().to_vec()),
        ("llama.embedding_length", U32, 32u32.to_le_bytes().to_vec()),
        (
            "llama.attention.head_count",
            U32,
            4u32.to_le_bytes().to_vec(),
        ),
    ];
    if let Some((no, count)) = split {
        kv.push(("split.no", U16, no.to_le_bytes().to_vec()));
        kv.push(("split.count", U16, count.to_le_bytes().to_vec()));
    }
    let mut out = b"GGUF".to_vec();
    out.extend(3u32.to_le_bytes());
    out.extend((tensors.len() as u64).to_le_bytes());
    out.extend((kv.len() as u64).to_le_bytes());
    for (key, kind, value) in kv {
        out.extend(gguf_string(key));
        out.extend(kind.to_le_bytes());
        out.extend(value);
    }
    // 32 x 32 values of four bytes each.
    const SIZE: usize = 4096;
    for (i, name) in tensors.iter().enumerate() {
        out.extend(gguf_string(name));
        out.extend(2u32.to_le_bytes());
        out.extend(32u64.to_le_bytes());
        out.extend(32u64.to_le_bytes());
        out.extend(0u32.to_le_bytes());
        out.extend(((i * SIZE) as u64).to_le_bytes());
    }
    out.resize(out.len().next_multiple_of(32) + tensors.len() * SIZE, 0);
    out
}

/// A safetensors file of 4 x 4 F32 tensors.
fn safetensors(tensors: &[&str]) -> Vec<u8> {
    let mut header = serde_json::Map::new();
    for (i, name) in tensors.iter().enumerate() {
        let spec = json!({
            "dtype": "F32", "shape": [4, 4], "data_offsets": [i * 64, (i + 1) * 64]
        });
        header.insert(name.to_string(), spec);
    }
    safetensors_with(&Value::Object(header), tensors.len() * 64)
}

fn safetensors_with(header: &Value, payload: usize) -> Vec<u8> {
    let header = header.to_string();
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend(header.as_bytes());
    out.resize(out.len() + payload, 0);
    out
}

const TENSORS: [&str; 2] = [
    "model.layers.0.self_attn.q_proj.weight",
    "model.layers.1.self_attn.q_proj.weight",
];

fn config() -> Vec<u8> {
    json!({
        "model_type": "llama",
        "architectures": ["LlamaForCausalLM"],
        "num_hidden_layers": 2,
        "hidden_size": 4,
        "num_attention_heads": 1,
        "max_position_embeddings": 8192,
    })
    .to_string()
    .into_bytes()
}

/// An index that splits [`TENSORS`] over two files whose names say nothing.
fn index() -> Vec<u8> {
    json!({"weight_map": {TENSORS[0]: "first.safetensors", TENSORS[1]: "second.safetensors"}})
        .to_string()
        .into_bytes()
}

/// Serve `files` by path, with ranges and validators as a CDN does. Returns the port.
fn serve(files: HashMap<String, Vec<u8>>) -> u16 {
    let server = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = server.local_addr().unwrap().port();
    std::thread::spawn(move || {
        let files = std::sync::Arc::new(files);
        for stream in server.incoming().flatten() {
            let files = files.clone();
            std::thread::spawn(move || answer(stream, &files));
        }
    });
    port
}

fn answer(mut stream: TcpStream, files: &HashMap<String, Vec<u8>>) {
    let mut request = Vec::new();
    let mut chunk = [0u8; 4096];
    while !request.windows(4).any(|w| w == b"\r\n\r\n") {
        match stream.read(&mut chunk) {
            Ok(n) if n > 0 => request.extend(&chunk[..n]),
            _ => return,
        }
    }
    let request = String::from_utf8_lossy(&request).into_owned();
    let target = request.split(' ').nth(1).unwrap_or_default();
    let path = target.split('?').next().unwrap_or_default();
    let header = |name: &str| {
        request.lines().find_map(|l| {
            let (k, v) = l.split_once(':')?;
            k.eq_ignore_ascii_case(name).then(|| v.trim().to_string())
        })
    };
    let (status, extra, body) = match files.get(path) {
        None => ("404 Not Found", String::new(), &b""[..]),
        Some(_) if header("if-none-match").is_some() => {
            ("304 Not Modified", String::new(), &b""[..])
        }
        Some(file) => match header("range") {
            None => ("200 OK", String::new(), &file[..]),
            Some(range) => {
                let (from, to) = range.trim_start_matches("bytes=").split_once('-').unwrap();
                let from: usize = from.parse().unwrap();
                let to = to.parse::<usize>().unwrap().min(file.len() - 1);
                let held = format!("Content-Range: bytes {from}-{to}/{}\r\n", file.len());
                ("206 Partial Content", held, &file[from..=to])
            }
        },
    };
    let head = format!(
        "HTTP/1.1 {status}\r\nConnection: close\r\nETag: \"e1\"\r\n{extra}Content-Length: {}\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(&[head.as_bytes(), body].concat());
}

/// `models/name` in a fresh `~/.sift`, holding `files`.
fn library(files: &[(&str, Vec<u8>)]) -> (tempfile::TempDir, PathBuf) {
    let home = tempfile::tempdir().unwrap();
    let dir = home.path().join(".sift/models");
    std::fs::create_dir_all(&dir).unwrap();
    for (name, bytes) in files {
        std::fs::write(dir.join(name), bytes).unwrap();
    }
    (home, dir)
}

/// Every command that answers with confidence about one model must refuse `file`.
fn assert_refused(home: &Path, file: &Path, says: &str) {
    for command in ["route", "plan"] {
        let ran = run(sift(home).args([command, "--json"]).arg(file));
        assert_eq!(ran.code, Some(1), "{command}: {ran:?}");
        let error = ran.json()["error"].as_str().unwrap_or_default().to_string();
        assert!(error.contains(says), "{command}: {ran:?}");
        let ran = run(sift(home).arg(command).arg(file));
        assert_eq!((ran.code, ran.stdout.as_str()), (Some(1), ""), "{ran:?}");
    }
}

/// `ls` must list `name` as a model that is not whole, with no figure for it.
fn assert_listed_as_incomplete(home: &Path, name: &str, says: &str) {
    let ran = run(sift(home).args(["ls", "--json"]));
    let listed = ran.json();
    let row = listed["models"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["name"] == name)
        .unwrap_or_else(|| panic!("{name} is not in {listed}"));
    assert!(
        row["error"].as_str().is_some_and(|e| e.contains(says)),
        "{row}"
    );
    assert_eq!(row["regime"], Value::Null, "{row}");
    assert_eq!(row["estimated_tokens_per_sec"], Value::Null, "{row}");
    // It was read, and this is what it is: the list is whole.
    assert_eq!(row["incomplete"], row["error"]);
    assert_eq!(listed["complete"], true);
    assert_eq!(ran.code, Some(0));
}

#[test]
fn a_whole_model_is_still_recommended() {
    // What the refusals below are measured against.
    let (home, dir) = library(&[("m.gguf", gguf(None)), ("config.json", config())]);
    std::fs::write(dir.join("s.safetensors"), safetensors(&TENSORS)).unwrap();
    for name in ["m.gguf", "s.safetensors"] {
        let ran = run(sift(home.path())
            .args(["route", "--json"])
            .arg(dir.join(name)));
        assert_eq!(ran.code, Some(0), "{ran:?}");
    }
    let ran = run(sift(home.path()).args(["ls", "--json"]));
    assert_eq!(ran.code, Some(0), "{ran:?}");
    for row in ran.json()["models"].as_array().unwrap() {
        assert_eq!(row["regime"], "fits", "{row}");
    }
}

#[test]
fn a_config_that_cannot_be_read_is_said() {
    let (home, dir) = library(&[
        ("s.safetensors", safetensors(&TENSORS)),
        ("config.json", b"{\"num_hidden_layers\": 1,".to_vec()),
    ]);
    let file = dir.join("s.safetensors");
    let says = "config.json could not be read";
    assert_refused(home.path(), &file, says);
    let ran = run(sift(home.path()).args(["inspect", "--json"]).arg(&file));
    assert_eq!(ran.code, Some(0), "{ran:?}");
    assert!(ran.json()["problem"].as_str().unwrap().contains(says));

    let listed = run(sift(home.path()).args(["ls", "--json"])).json();
    assert_eq!(listed["complete"], false, "{listed}");
    let error = listed["models"][0]["error"].as_str().unwrap();
    assert!(error.contains(says), "{listed}");

    // In the HuggingFace cache it leaves open whether this is a language model at all.
    let cache = home.path().join("hub");
    let snapshot = cache.join("models--org--m/snapshots/aaa");
    std::fs::create_dir_all(&snapshot).unwrap();
    for name in ["s.safetensors", "config.json"] {
        std::fs::rename(dir.join(name), snapshot.join(name)).unwrap();
    }
    let mut ls = sift(home.path());
    let listed = run(ls.args(["ls", "--json"]).env("HF_HUB_CACHE", &cache)).json();
    assert_eq!(listed["complete"], false, "{listed}");

    // A missing one is no error.
    std::fs::remove_file(snapshot.join("config.json")).unwrap();
    let file = snapshot.join("s.safetensors");
    let ran = run(sift(home.path()).arg("route").arg(&file));
    assert_eq!(ran.code, Some(0), "{ran:?}");
}

#[test]
fn a_renamed_shard_is_known_by_its_header() {
    let (home, dir) = library(&[("renamed.gguf", gguf(Some((0, 2))))]);
    let file = dir.join("renamed.gguf");
    assert_refused(home.path(), &file, "part 1 of 2");
    assert_listed_as_incomplete(home.path(), "renamed.gguf", "part 1 of 2");
    // `inspect` still reads it, and says what it is.
    let ran = run(sift(home.path()).args(["inspect", "--json"]).arg(&file));
    assert_eq!(ran.code, Some(0), "{ran:?}");
    assert!(ran.json()["problem"]
        .as_str()
        .unwrap()
        .contains("part 1 of 2"));
}

#[test]
fn a_split_model_that_is_all_there_is_one_model() {
    let part = |no, names: &[&str]| gguf_with(Some((no, 2)), names);
    let (home, dir) = library(&[
        (
            "M-00001-of-00002.gguf",
            part(0, &["token_embd.weight", "blk.0.attn_q.weight"]),
        ),
        (
            "M-00002-of-00002.gguf",
            part(1, &["blk.1.attn_q.weight", "output.weight"]),
        ),
    ]);
    let file = dir.join("M-00002-of-00002.gguf");
    let ran = run(sift(home.path()).args(["route", "--json"]).arg(&file));
    assert_eq!(ran.code, Some(0), "{ran:?}");
    let ran = run(sift(home.path()).args(["ls", "--json"]));
    assert_eq!(ran.json()["models"][0]["regime"], "fits", "{ran:?}");
}

#[test]
fn a_local_index_says_which_files_make_the_model() {
    let (home, dir) = library(&[
        ("first.safetensors", safetensors(&TENSORS[..1])),
        ("model.safetensors.index.json", index()),
        ("config.json", config()),
    ]);
    let first = dir.join("first.safetensors");
    assert_refused(home.path(), &first, "second.safetensors");
    assert_listed_as_incomplete(home.path(), "model.safetensors", "second.safetensors");

    // With the other file there, either name is the whole model.
    std::fs::write(dir.join("second.safetensors"), safetensors(&TENSORS[1..])).unwrap();
    let ran = run(sift(home.path()).args(["inspect", "--json"]).arg(&first));
    assert_eq!(ran.json()["tensor_count"], 2, "{ran:?}");
    assert_eq!(
        run(sift(home.path()).arg("route").arg(&first)).code,
        Some(0)
    );
    let listed = run(sift(home.path()).args(["ls", "--json"])).json();
    assert_eq!(listed["models"].as_array().unwrap().len(), 1, "{listed}");
    assert_eq!(listed["models"][0]["regime"], "fits", "{listed}");

    // An index that cannot be read leaves the question open, and open is not whole.
    std::fs::write(dir.join("model.safetensors.index.json"), "{\"weight_map\":").unwrap();
    assert_refused(home.path(), &first, "could not be read");
    let ran = run(sift(home.path()).args(["ls", "--json"]));
    let listed = ran.json();
    assert_eq!(listed["complete"], false, "{listed}");
    assert!(
        listed["unread"][0]["path"]
            .as_str()
            .unwrap()
            .ends_with("models"),
        "{listed}"
    );
    assert_eq!(ran.code, Some(3), "{ran:?}");
}

#[test]
fn plan_says_which_weights_its_traffic_leaves_out() {
    // The type of one tensor, after its name, its rank and its two dimensions.
    let mut unknown = gguf(None);
    let name = b"blk.1.ffn_up.weight";
    let at = unknown.windows(name.len()).position(|w| w == name).unwrap();
    unknown[at + name.len() + 4 + 16] = 99;
    let (home, dir) = library(&[("m.gguf", unknown)]);
    let file = dir.join("m.gguf");
    let ran = run(sift(home.path()).args(["plan", "--json"]).arg(&file));
    assert_eq!(ran.json()["dropped_tensors"], 1, "{ran:?}");
    let ran = run(sift(home.path()).arg("plan").arg(&file));
    assert!(ran.stdout.contains("unsized tensors  1"), "{ran:?}");
}

#[test]
fn a_file_without_the_weights_it_declares_is_not_a_model() {
    let mut cut = gguf(None);
    cut.truncate(cut.len() - 1);
    let reserved = json!({"model.layers.0.x.weight": {
        "dtype": "F32", "shape": [1073741824], "data_offsets": [0, 4294967296u64]
    }});
    let (home, dir) = library(&[
        ("empty.gguf", gguf_with(None, &[])),
        ("cut.gguf", cut),
        ("header.safetensors", safetensors_with(&reserved, 0)),
    ]);
    for (name, says) in [
        ("empty.gguf", "no weights"),
        ("cut.gguf", "cut short"),
        ("header.safetensors", "cut short"),
    ] {
        assert_refused(home.path(), &dir.join(name), says);
        assert_listed_as_incomplete(home.path(), name, says);
    }
}

#[test]
fn a_file_that_cannot_be_read_makes_the_list_partial() {
    let (home, _) = library(&[("good.gguf", gguf(None)), ("bad.gguf", b"GGUF".to_vec())]);
    let ran = run(sift(home.path()).args(["ls", "--json"]));
    assert_eq!(ran.json()["complete"], false, "{ran:?}");
    assert_eq!(ran.code, Some(3), "{ran:?}");
    let ran = run(sift(home.path()).arg("ls"));
    assert!(ran.stdout.contains("unreadable"), "{ran:?}");
    assert_eq!(ran.code, Some(3), "{ran:?}");
}

#[test]
fn an_empty_ollama_models_is_an_unset_one() {
    let home = tempfile::tempdir().unwrap();
    let store = home.path().join(".ollama/models");
    let manifests = store.join("manifests/registry.ollama.ai/library/m");
    std::fs::create_dir_all(&manifests).unwrap();
    std::fs::create_dir_all(store.join("blobs")).unwrap();
    std::fs::write(store.join("blobs/sha256-ab"), gguf(None)).unwrap();
    let manifest = json!({"layers": [
        {"mediaType": "application/vnd.ollama.image.model", "digest": "sha256:ab", "size": 1}
    ]});
    std::fs::write(manifests.join("latest"), manifest.to_string()).unwrap();
    for set in [None, Some("")] {
        let mut cmd = sift(home.path());
        if let Some(value) = set {
            cmd.env("OLLAMA_MODELS", value);
        }
        let listed = run(cmd.args(["ls", "--json"])).json();
        assert_eq!(
            listed["models"].as_array().unwrap().len(),
            1,
            "{set:?}: {listed}"
        );
    }
}

#[cfg(unix)]
#[test]
fn a_folder_that_cannot_be_read_makes_the_list_partial() {
    use std::os::unix::fs::PermissionsExt;
    let (home, dir) = library(&[("good.gguf", gguf(None))]);
    let closed = dir.join("closed");
    std::fs::create_dir(&closed).unwrap();
    let mode = |m| std::fs::set_permissions(&closed, std::fs::Permissions::from_mode(m)).unwrap();
    mode(0);
    if std::fs::read_dir(&closed).is_ok() {
        return; // root reads everything
    }
    let as_json = run(sift(home.path()).args(["ls", "--json"]));
    let as_text = run(sift(home.path()).arg("ls"));
    mode(0o700);
    let listed = as_json.json();
    assert_eq!(listed["models"][0]["name"], "good.gguf");
    assert_eq!(listed["unread"][0]["path"], closed.to_str().unwrap());
    assert_eq!(listed["complete"], false);
    assert_eq!(as_json.code, Some(3));
    assert!(as_text.stdout.contains("could not read"), "{as_text:?}");
    assert_eq!(as_text.code, Some(3));
}

#[test]
fn a_signed_url_is_neither_shown_nor_stored() {
    let port = serve(HashMap::from([
        ("/m.gguf".to_string(), gguf(None)),
        ("/part.gguf".to_string(), gguf(Some((0, 2)))),
    ]));
    let home = tempfile::tempdir().unwrap();
    for (command, file, code) in [
        ("inspect", "m.gguf", 0),
        ("route", "m.gguf", 0),
        ("plan", "m.gguf", 0),
        ("inspect", "part.gguf", 0),
        ("route", "part.gguf", 1),
        ("inspect", "missing.gguf", 1),
        ("fit", "m.gguf", 1),
        ("route", "M-00001-of-00002.gguf", 1),
    ] {
        for flags in [&["--json"][..], &[]] {
            let url = format!("http://user:DEMOPASS@127.0.0.1:{port}/{file}?X-Sig=DEMOSIG");
            let ran = run(sift(home.path()).arg(command).args(flags).arg(&url));
            assert_eq!(ran.code, Some(code), "{command} {file}: {ran:?}");
            assert!(
                !ran.everything().contains("DEMO"),
                "{command} {file}: {ran:?}"
            );
        }
    }
    // An address nothing answers at, and one the argument parser quotes back.
    let dead = "http://127.0.0.1:1/m.gguf?X-Sig=DEMOSIG";
    for args in [&["inspect", "--json", dead][..], &["ls", "--json", dead]] {
        let ran = run(sift(home.path()).args(args));
        assert!(ran.code != Some(0) && ran.json()["error"].is_string());
        assert!(!ran.everything().contains("DEMO"), "{ran:?}");
    }

    let cache = home.path().join(".sift/cache/headers");
    let files: Vec<_> = std::fs::read_dir(&cache).unwrap().flatten().collect();
    assert_eq!(files.len(), 4, "two models, each a header and its sidecar");
    for f in files {
        assert_private(&f.path());
    }
}

/// `path` holds no secret, and only its owner can read it.
fn assert_private(path: &Path) {
    let held = std::fs::read(path).unwrap();
    let held = String::from_utf8_lossy(&held);
    assert!(!held.contains("DEMO"), "{}: {held}", path.display());
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(path).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o600, "{}", path.display());
    }
}

#[test]
fn secrets_an_older_version_cached_are_removed() {
    let home = tempfile::tempdir().unwrap();
    let cache = home.path().join(".sift/cache/headers");
    std::fs::create_dir_all(&cache).unwrap();
    let sidecar = json!({
        "url": "https://h.invalid/m.gguf?X-Sig=DEMOSIG", "etag": "\"e1\"", "len": 4, "total": 9
    });
    std::fs::write(cache.join("0123456789abcdef.json"), sidecar.to_string()).unwrap();
    std::fs::write(cache.join("0123456789abcdef.bin"), "body").unwrap();
    let ran = run(sift(home.path()).args(["cache", "--json"]));
    assert_eq!(ran.code, Some(0), "{ran:?}");
    let files: Vec<_> = std::fs::read_dir(&cache).unwrap().flatten().collect();
    assert_eq!(files.len(), 2, "the entry is kept");
    for f in files {
        assert_private(&f.path());
    }
}

#[test]
fn with_json_every_error_is_json() {
    let home = tempfile::tempdir().unwrap();
    // Arguments the parser refuses, for every command: exit 2.
    for args in [
        &["route", "--json", "--ctx", "0", "org/test"][..],
        &["fit", "--json", "--ctx", "0", "org/test"],
        &["fit", "--json"],
        &["inspect", "org/test", "--json", "--nope"],
        &["plan", "--json", "--hit-rate", "7", "org/test"],
        &["ls", "--json", "--ctx", "0"],
        &["doctor", "--json", "--nope"],
        &["bench", "--json", "--repeats", "0"],
        &["engines", "--json", "extra"],
        &["cache", "--json", "extra"],
        &["nope", "--json"],
    ] {
        let ran = run(sift(home.path()).args(args));
        assert_eq!(ran.code, Some(2), "{args:?}: {ran:?}");
        let error = ran.json()["error"].as_str().unwrap().to_string();
        assert!(!error.is_empty() && !error.contains("Usage:"), "{error}");
        assert!(ran.stderr.contains("error:"), "{args:?}: {ran:?}");
    }
    // Arguments that parse and name nothing that is there: exit 1.
    for args in [
        &["route", "--json", "/nope/m.gguf"][..],
        &["fit", "--json", "/nope/m.gguf"],
        &["inspect", "--json", "/nope/m.gguf"],
        &["plan", "--json", "/nope/m.gguf"],
        &["bench", "--json", "--lms-port", "1", "--ollama-port", "1"],
        &["route", "--json", "org/te;st"],
    ] {
        let ran = run(sift(home.path()).args(args));
        assert_eq!(ran.code, Some(1), "{args:?}: {ran:?}");
        assert!(ran.json()["error"].is_string(), "{args:?}: {ran:?}");
    }
    // Without it, and after `--`, stdout stays empty.
    for args in [
        &["route", "--ctx", "0", "o/r"][..],
        &["engines", "--", "--json"],
    ] {
        let ran = run(sift(home.path()).args(args));
        assert_eq!((ran.code, ran.stdout.as_str()), (Some(2), ""), "{args:?}");
    }
    assert_eq!(
        run(sift(home.path()).args(["route", "--help"])).code,
        Some(0)
    );
}

/// `sift … 2>&1 | head`, where the reader is gone before the last line.
#[cfg(unix)]
#[test]
fn a_closed_stderr_does_not_abort() {
    let home = tempfile::tempdir().unwrap();
    // The reader is gone by the time the command starts.
    let mut child = Command::new("sh")
        .args(["-c", "sleep 1; exec \"$0\" inspect /nope/m.gguf"])
        .arg(env!("CARGO_BIN_EXE_sift"))
        .env("HOME", home.path())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    drop(child.stderr.take());
    assert_eq!(child.wait().unwrap().code(), Some(141));
}

#[test]
fn a_gguf_is_one_whatever_its_folder_and_its_model_are_called() {
    let (home, dir) = library(&[("model.safetensors.Q4_K_M.gguf", gguf(None))]);
    let folder = dir.join("m.safetensors-gguf");
    std::fs::create_dir(&folder).unwrap();
    std::fs::write(folder.join("m.gguf"), gguf(None)).unwrap();
    let ran = run(sift(home.path()).args(["ls", "--json"]));
    assert_eq!(ran.code, Some(0), "{ran:?}");
    for row in ran.json()["models"].as_array().unwrap() {
        assert_eq!(row["format"], "gguf", "{row}");
    }
    let ran = run(sift(home.path())
        .args(["inspect", "--json"])
        .arg(folder.join("m.gguf")));
    assert_eq!(ran.json()["format"], "gguf", "{ran:?}");
}

#[test]
fn route_sizes_a_model_as_ls_does() {
    let (home, dir) = library(&[("m.gguf", gguf(None))]);
    let listed = run(sift(home.path()).args(["ls", "--json"])).json();
    let ran = run(sift(home.path())
        .args(["route", "--json"])
        .arg(dir.join("m.gguf")));
    assert_eq!(
        ran.json()["size_bytes"],
        listed["models"][0]["size_bytes"],
        "{ran:?}"
    );
}

#[test]
fn inspect_says_that_a_file_is_one_part_by_its_name() {
    let name = "model-00001-of-00002.safetensors";
    let (home, dir) = library(&[(name, safetensors(&TENSORS)), ("config.json", config())]);
    let ran = run(sift(home.path())
        .args(["inspect", "--json"])
        .arg(dir.join(name)));
    assert_eq!(ran.code, Some(0), "{ran:?}");
    let problem = ran.json()["problem"]
        .as_str()
        .unwrap_or_default()
        .to_string();
    assert!(problem.contains("part 1 of 2"), "{ran:?}");
}

#[test]
fn an_index_with_every_file_wins_over_one_that_misses_some() {
    let old = json!({"weight_map": {
        TENSORS[0]: "first.safetensors", TENSORS[1]: "second.safetensors", "x": "gone.safetensors"
    }});
    let (home, _) = library(&[
        ("first.safetensors", safetensors(&TENSORS[..1])),
        ("second.safetensors", safetensors(&TENSORS[1..])),
        ("a.safetensors.index.json", old.to_string().into_bytes()),
        ("b.safetensors.index.json", index()),
        ("config.json", config()),
    ]);
    let listed = run(sift(home.path()).args(["ls", "--json"])).json();
    let models = listed["models"].as_array().unwrap();
    assert_eq!(models.len(), 1, "{listed}");
    assert_eq!(models[0]["regime"], "fits", "{listed}");
}

#[test]
fn lm_studio_settings_that_cannot_be_read_make_the_list_partial() {
    let (home, _) = library(&[("m.gguf", gguf(None))]);
    let settings = home.path().join(".lmstudio/settings.json");
    std::fs::create_dir(settings.parent().unwrap()).unwrap();
    std::fs::write(&settings, "{").unwrap();
    let ran = run(sift(home.path()).args(["ls", "--json"]));
    let listed = ran.json();
    assert_eq!(listed["complete"], false, "{listed}");
    let path = listed["unread"][0]["path"].as_str().unwrap();
    assert!(path.ends_with("settings.json"), "{listed}");
    assert_eq!(ran.code, Some(3), "{ran:?}");
}

/// HuggingFace, played by a server on this machine.
///
/// A `curl` found first in `PATH` sends what is meant for the hub to that server, writes
/// its arguments down, and can fail as curl does.
#[cfg(unix)]
mod hub {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    const CURL: &str = r#"#!/bin/sh
printf '%s\n' "$*" >> "$STUB_LOG"
config=
case "$*" in *'-K -'*) config=$(cat) ;; esac
if [ -n "$STUB_FAIL" ]; then
  case "$* $config" in
    *"$STUB_FAIL"*) echo 'curl: (28) Operation timed out' >&2; exit 28 ;;
  esac
fi
n=$#
while [ "$n" -gt 0 ]; do
  arg=$(printf '%s' "$1" | sed "s#https://huggingface\.co#$STUB_HUB#")
  shift
  set -- "$@" "$arg"
  n=$((n - 1))
done
PATH=$STUB_PATH
printf '%s\n' "$config" | sed "s#https://huggingface\.co#$STUB_HUB#" | curl "$@"
"#;

    struct Hub {
        home: tempfile::TempDir,
        port: u16,
    }

    impl Hub {
        /// `org/test` holding `files` at `main` and at every other revision named.
        fn new(revisions: &[&str], files: &[(&str, Vec<u8>)]) -> Self {
            let siblings: Vec<_> = files
                .iter()
                .map(|(name, bytes)| json!({"rfilename": name, "size": bytes.len()}))
                .collect();
            let listing = json!({ "siblings": siblings }).to_string().into_bytes();
            let mut served = HashMap::from([("/api/models/org/test".to_string(), listing.clone())]);
            for revision in revisions.iter().chain(&["main"]) {
                let revision = encoded(revision);
                served.insert(
                    format!("/api/models/org/test/revision/{revision}"),
                    listing.clone(),
                );
                for (name, bytes) in files {
                    let path = format!("/org/test/resolve/{revision}/{}", encoded(name));
                    served.insert(path, bytes.clone());
                }
            }
            let home = tempfile::tempdir().unwrap();
            for (name, script) in [("curl", CURL), ("hf", "#!/bin/sh\nprintf '[%s]' \"$@\"\n")] {
                let path = home.path().join(name);
                std::fs::write(&path, script).unwrap();
                std::fs::set_permissions(&path, PermissionsExt::from_mode(0o755)).unwrap();
            }
            Hub {
                home,
                port: serve(served),
            }
        }

        /// `PATH` with the two stand-ins first.
        fn path(&self) -> std::ffi::OsString {
            let real = std::env::var_os("PATH").unwrap();
            let dirs = [self.home.path().to_path_buf()];
            std::env::join_paths(dirs.into_iter().chain(std::env::split_paths(&real))).unwrap()
        }

        fn log(&self) -> PathBuf {
            self.home.path().join("curl.log")
        }

        /// Run `sift`, with requests that mention `fail` timing out.
        fn sift(&self, fail: &str, args: &[&str]) -> Ran {
            run(sift(self.home.path())
                .args(args)
                .env("PATH", self.path())
                .env("STUB_PATH", std::env::var_os("PATH").unwrap())
                .env("STUB_LOG", self.log())
                .env("STUB_FAIL", fail)
                .env("STUB_HUB", format!("http://127.0.0.1:{}", self.port)))
        }

        /// What `hf` is called with when `command` is pasted into a shell.
        fn paste(&self, command: &str) -> String {
            let out = Command::new("sh")
                .args(["-c", command])
                .env("PATH", self.path())
                .output()
                .unwrap();
            String::from_utf8_lossy(&out.stdout).into_owned()
        }
    }

    fn encoded(s: &str) -> String {
        s.bytes()
            .map(|b| match b {
                b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'-' | b'_' | b'.' => {
                    (b as char).to_string()
                }
                b => format!("%{b:02X}"),
            })
            .collect()
    }

    /// The download command in what `fit` printed as text.
    fn printed_command(ran: &Ran) -> &str {
        let line = ran.stdout.lines().find(|l| l.contains("download   "));
        let line = line.unwrap_or_else(|| panic!("{ran:?}"));
        line.trim().strip_prefix("download").unwrap().trim()
    }

    #[test]
    fn the_command_to_paste_is_one_command_whatever_the_file_is_called() {
        for name in [
            "café test; echo DEMO.gguf",
            "$(echo DEMO).gguf",
            "a'; echo DEMO; \".gguf",
            "`echo DEMO`\\.gguf",
        ] {
            let hub = Hub::new(&[], &[(name, gguf(None))]);
            let ran = hub.sift("", &["fit", "--json", "org/test"]);
            assert_eq!(ran.code, Some(0), "{ran:?}");
            let answer = ran.json();
            let wanted = format!("[download][org/test][{name}]");
            let command = answer["recommended"]["download_command"].as_str().unwrap();
            assert_eq!(hub.paste(command), wanted, "{command}");
            let ran = hub.sift("", &["fit", "org/test"]);
            assert_eq!(hub.paste(printed_command(&ran)), wanted, "{ran:?}");
        }
    }

    #[test]
    fn a_name_with_control_characters_gets_no_command() {
        let hub = Hub::new(&[], &[("a\u{1b}[2J\nb.gguf", gguf(None))]);
        let ran = hub.sift("", &["fit", "--json", "org/test"]);
        let answer = ran.json();
        assert_eq!(ran.code, Some(0), "{ran:?}");
        assert_eq!(answer["recommended"]["download_command"], Value::Null);
        assert!(answer["recommended"]["download_refused"].is_string());
        let ran = hub.sift("", &["fit", "org/test"]);
        assert!(!ran.everything().contains('\u{1b}'), "{ran:?}");
        assert!(ran.stdout.contains("no command to paste"), "{ran:?}");
    }

    #[test]
    fn the_command_to_paste_keeps_the_revision() {
        for revision in ["v2", "v2; echo DEMO"] {
            let hub = Hub::new(&[revision], &[("M-Q4_0.gguf", gguf(None))]);
            let url = format!(
                "https://huggingface.co/org/test/blob/{}/M-Q4_0.gguf",
                encoded(revision)
            );
            let ran = hub.sift("", &["fit", "--json", &url]);
            assert_eq!(ran.code, Some(0), "{ran:?}");
            let answer = ran.json();
            assert_eq!(answer["revision"], revision);
            let wanted = format!("[download][org/test][--revision][{revision}][M-Q4_0.gguf]");
            let command = answer["recommended"]["download_command"].as_str().unwrap();
            assert_eq!(hub.paste(command), wanted, "{command}");
            let ran = hub.sift("", &["fit", &url]);
            assert_eq!(hub.paste(printed_command(&ran)), wanted, "{ran:?}");
        }
    }

    #[test]
    fn a_part_that_is_not_there_is_not_another_model() {
        let hub = Hub::new(
            &[],
            &[
                ("M-00001-of-00002.gguf", gguf(Some((0, 2)))),
                ("M-00002-of-00002.gguf", gguf(Some((1, 2)))),
            ],
        );
        let url = |name: &str| format!("https://huggingface.co/org/test/blob/main/{name}");
        let ran = hub.sift("", &["fit", "--json", &url("M-00003-of-00003.gguf")]);
        assert_eq!(ran.code, Some(1), "{ran:?}");
        let ran = hub.sift("", &["fit", "--json", &url("M-00002-of-00002.gguf")]);
        assert_eq!(ran.json()["candidates"][0]["shard_count"], 2, "{ran:?}");
    }

    #[test]
    fn every_file_of_the_quantization_asked_for_is_compared() {
        let hub = Hub::new(
            &[],
            &[
                ("Q4_K_M.gguf", gguf(None)),
                ("Other-Q4_K_M.gguf", gguf(None)),
            ],
        );
        let ran = hub.sift("", &["fit", "--json", "org/test:Q4_K_M"]);
        let answer = ran.json();
        assert_eq!(answer["candidates"].as_array().unwrap().len(), 2, "{ran:?}");
    }

    #[test]
    fn a_sweep_that_lost_a_model_says_so() {
        let hub = Hub::new(
            &[],
            &[("M-Q4_0.gguf", gguf(None)), ("M-Q8_0.gguf", gguf(None))],
        );
        let ran = hub.sift("M-Q8_0.gguf", &["fit", "--json", "org/test"]);
        assert_eq!(ran.code, Some(3), "{ran:?}");
        let answer = ran.json();
        assert_eq!(answer["complete"], false);
        assert_eq!(answer["missing"][0]["quant"], "Q8_0");
        assert_eq!(answer["recommended"]["quant"], "Q4_0");
        assert_eq!(answer["recommended"]["provisional"], true);
        let ran = hub.sift("M-Q8_0.gguf", &["fit", "org/test"]);
        assert_eq!(ran.code, Some(3), "{ran:?}");
        assert!(
            ran.stdout
                .contains("1 of 2 quantizations could not be read"),
            "{ran:?}"
        );
        assert!(!ran.stdout.contains("recommended:"), "{ran:?}");

        // With nothing left, there is no answer: an error, not a partial one.
        let ran = hub.sift("/resolve/", &["fit", "--json", "org/test"]);
        assert_eq!(ran.code, Some(1), "{ran:?}");
        assert!(ran.json()["error"].as_str().unwrap().contains("timed out"));
        // And with nothing lost, a whole one.
        let ran = hub.sift("", &["fit", "--json", "org/test"]);
        assert_eq!((ran.code, &ran.json()["complete"]), (Some(0), &json!(true)));
    }

    #[test]
    fn a_shard_under_another_name_is_skipped_and_not_recommended() {
        let hub = Hub::new(
            &[],
            &[
                ("M-Q4_0.gguf", gguf(None)),
                ("M-Q8_0.gguf", gguf(Some((0, 2)))),
            ],
        );
        let ran = hub.sift("", &["fit", "--json", "org/test"]);
        let answer = ran.json();
        assert_eq!(answer["recommended"]["quant"], "Q4_0", "{answer}");
        assert_eq!(answer["skipped"][0]["quant"], "Q8_0", "{answer}");
        assert_eq!(ran.code, Some(0), "it was read, so nothing is missing");
        let ran = hub.sift("", &["route", "--json", "org/test:Q8_0"]);
        assert_eq!(ran.code, Some(1), "{ran:?}");
    }

    #[test]
    fn an_index_or_config_that_was_not_read_leaves_no_recommendation() {
        let hub = Hub::new(
            &[],
            &[
                ("first.safetensors", safetensors(&TENSORS[..1])),
                ("second.safetensors", safetensors(&TENSORS[1..])),
                ("model.safetensors.index.json", index()),
                ("config.json", config()),
            ],
        );
        for fail in ["index.json", "config.json"] {
            for command in ["fit", "route", "plan"] {
                let ran = hub.sift(fail, &[command, "--json", "org/test"]);
                assert_eq!(ran.code, Some(1), "{command} without {fail}: {ran:?}");
                assert!(
                    ran.json()["error"].as_str().unwrap().contains(fail),
                    "{ran:?}"
                );
            }
        }
        for command in ["fit", "route", "plan"] {
            let ran = hub.sift("", &[command, "--json", "org/test"]);
            assert_eq!(ran.code, Some(0), "{command}: {ran:?}");
        }
        // One file of the two, by its address: the model, not the file.
        let url = "https://huggingface.co/org/test/blob/main/first.safetensors";
        let ran = hub.sift("", &["inspect", "--json", url]);
        assert_eq!(ran.json()["tensor_count"], 2, "{ran:?}");
    }

    #[test]
    fn a_config_that_is_not_json_leaves_no_recommendation() {
        let hub = Hub::new(
            &[],
            &[
                ("model.safetensors", safetensors(&TENSORS)),
                ("config.json", b"{\"num_hidden_layers\": 1,".to_vec()),
            ],
        );
        for command in ["fit", "route", "plan"] {
            let ran = hub.sift("", &[command, "--json", "org/test"]);
            assert_eq!(ran.code, Some(1), "{command}: {ran:?}");
            let error = ran.json()["error"].as_str().unwrap().to_string();
            assert!(error.contains("config.json"), "{ran:?}");
        }
    }

    #[test]
    fn a_url_is_not_in_the_arguments_of_curl() {
        let hub = Hub::new(&[], &[]);
        let port = serve(HashMap::from([("/m.gguf".to_string(), gguf(None))]));
        let url = format!("http://127.0.0.1:{port}/m.gguf?X-Sig=DEMOSIG");
        let ran = hub.sift("", &["inspect", "--json", &url]);
        assert_eq!(ran.code, Some(0), "{ran:?}");
        let log = std::fs::read_to_string(hub.log()).unwrap();
        assert!(!log.is_empty() && !log.contains("DEMO"), "{log}");
    }
}
