//! Building `curl` calls: HuggingFace authentication and URL hygiene in one place.
//!
//! Every request `sift` makes goes through `curl` — the hub listing, the `config.json`,
//! the header ranges — and every one of them needs the same two things done the same way:
//! a token for gated repos, sent only to HuggingFace and never on a command line, and URLs
//! that curl does not reinterpret. A URL can be a secret too — a signed one is a password to
//! its file — so it stays off the command line as well, and [`redact`] is how one is shown.

use std::ffi::OsString;
use std::io::{self, Write};
use std::path::PathBuf;
use std::process::{Child, Command, Output, Stdio};

/// The user's HuggingFace token, from wherever the HuggingFace tools keep it.
///
/// `HF_TOKEN`, then the older `HUGGING_FACE_HUB_TOKEN`, then the file `hf auth login`
/// writes, found as `huggingface_hub` finds it: `$HF_TOKEN_PATH`, else `$HF_HOME/token`,
/// where `HF_HOME` defaults to `$XDG_CACHE_HOME/huggingface` and then to
/// `~/.cache/huggingface`.
pub fn token() -> Option<String> {
    token_from(&TokenSources {
        hf_token: std::env::var_os("HF_TOKEN"),
        hub_token: std::env::var_os("HUGGING_FACE_HUB_TOKEN"),
        token_path: std::env::var_os("HF_TOKEN_PATH"),
        hf_home: std::env::var_os("HF_HOME"),
        xdg_cache_home: std::env::var_os("XDG_CACHE_HOME"),
        home: std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")),
    })
}

/// The environment [`token`] reads, gathered so the lookup order is testable without the
/// process environment.
#[derive(Debug, Default)]
struct TokenSources {
    hf_token: Option<OsString>,
    hub_token: Option<OsString>,
    token_path: Option<OsString>,
    hf_home: Option<OsString>,
    xdg_cache_home: Option<OsString>,
    home: Option<OsString>,
}

/// [`token`] from explicit inputs.
fn token_from(env: &TokenSources) -> Option<String> {
    let clean = |s: String| {
        let t = s.trim().to_string();
        (!t.is_empty()).then_some(t)
    };
    let text = |v: &Option<OsString>| v.clone().and_then(|v| v.into_string().ok());
    if let Some(t) = text(&env.hf_token).and_then(clean) {
        return Some(t);
    }
    if let Some(t) = text(&env.hub_token).and_then(clean) {
        return Some(t);
    }
    // An empty variable is an unset one, as the XDG specification has it.
    let set = |v: &Option<OsString>| v.clone().filter(|v| !v.is_empty());
    // `huggingface_hub` expands a leading `~` in both of these.
    let expand = |v: OsString| -> Option<PathBuf> {
        let s = v.to_string_lossy();
        match s.strip_prefix('~') {
            Some(rest) if rest.is_empty() || rest.starts_with(['/', '\\']) => {
                Some(PathBuf::from(env.home.clone()?).join(rest.trim_start_matches(['/', '\\'])))
            }
            _ => Some(PathBuf::from(v)),
        }
    };
    let file = match set(&env.token_path) {
        Some(p) => expand(p)?,
        None => {
            let hf_home = match set(&env.hf_home) {
                Some(h) => expand(h)?,
                None => match set(&env.xdg_cache_home) {
                    Some(c) => PathBuf::from(c).join("huggingface"),
                    None => PathBuf::from(env.home.clone()?).join(".cache/huggingface"),
                },
            };
            hf_home.join("token")
        }
    };
    std::fs::read_to_string(file).ok().and_then(clean)
}

/// Whether `url` points at HuggingFace itself, the only host a token is sent to.
///
/// Matched on the host exactly, so `huggingface.co.example.com` and a path that merely
/// mentions the name do not qualify.
pub fn is_huggingface(url: &str) -> bool {
    let Some(rest) = url.strip_prefix("https://") else {
        return false;
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or_default();
    let host = authority.rsplit('@').next().unwrap_or_default();
    let host = host.split(':').next().unwrap_or_default();
    host == "huggingface.co" || host.ends_with(".huggingface.co")
}

/// What stands in for the part of a URL that is not shown.
const REDACTED: &str = "[redacted]";

/// A URL fit to show or to store: its credentials, query and fragment replaced.
///
/// A signed URL carries its signature in the query, and `https://user:password@host` its
/// password in the authority. Which query parameters are secret depends on the server, so
/// none is kept. A URL with nothing to hide comes back unchanged.
pub fn redact_url(url: &str) -> String {
    let Some((scheme, rest)) = url.split_once("://") else {
        return url.to_string();
    };
    let (head, tail) = rest.split_at(rest.find(['?', '#']).unwrap_or(rest.len()));
    let (authority, path) = head.split_at(head.find('/').unwrap_or(head.len()));
    let mut out = format!("{scheme}://");
    match authority.rsplit_once('@') {
        Some((_, host)) => out.extend([REDACTED, "@", host]),
        None => out.push_str(authority),
    }
    out.push_str(path);
    if tail.len() > 1 {
        out.extend([&tail[..1], REDACTED]);
    } else {
        out.push_str(tail);
    }
    out
}

/// `text` with every URL in it passed through [`redact_url`].
///
/// For messages written elsewhere, such as curl's or the argument parser's. A URL ends at
/// the next white space: closing on a quote or a bracket would leave the rest of a query
/// that holds one in the open.
pub fn redact(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for word in text.split_inclusive(char::is_whitespace) {
        let url = word.trim_end();
        // Already redacted: a second pass must not eat the punctuation that follows.
        let done = url
            .split_once(&format!("?{REDACTED}"))
            .is_some_and(|(_, after)| !after.contains(char::is_alphanumeric));
        if !url.contains("://") || done {
            out.push_str(word);
            continue;
        }
        out.push_str(&redact_url(url));
        out.push_str(&word[url.len()..]);
    }
    out
}

/// Percent-encode a path, keeping `/` as the separator.
///
/// HuggingFace file names can hold spaces, `#`, `?` and brackets. Unencoded, the first
/// two end the path early and curl reads the last as a glob range.
pub fn encode_path(path: &str) -> String {
    encode(path, true)
}

/// Percent-encode one path segment, `/` included.
///
/// For a revision: a pull request's is `refs/pr/1` and a branch can be `feature/x`, and
/// the hub resolves them only as one segment, `refs%2Fpr%2F1`. With its slashes kept, the
/// URL names a different path and the hub answers 404.
pub fn encode_segment(segment: &str) -> String {
    encode(segment, false)
}

fn encode(s: &str, keep_slash: bool) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char)
            }
            b'/' if keep_slash => out.push('/'),
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

/// A `curl` invocation for one URL, with authentication when the URL is HuggingFace's.
///
/// The URL and the token travel on stdin as a config file (`-K -`), never in argv, where any
/// user on the machine could read them from the process table.
pub struct Curl {
    cmd: Command,
    config: String,
    authenticated: bool,
}

/// One `name = "value"` line of a curl config file.
fn config_line(name: &str, value: &str) -> String {
    let mut line = format!("{name} = \"");
    for c in value.chars() {
        match c {
            '"' | '\\' => line.extend(['\\', c]),
            '\n' => line.push_str("\\n"),
            '\r' => line.push_str("\\r"),
            c => line.push(c),
        }
    }
    line + "\"\n"
}

impl Curl {
    /// `curl -sS --globoff` for `url`, with `args` before it.
    ///
    /// `--globoff` because a URL is data here: `[` and `{` in a file name are characters,
    /// not curl's range syntax.
    pub fn new<I, S>(url: &str, args: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<std::ffi::OsStr>,
    {
        let mut cmd = Command::new("curl");
        cmd.args(["-sS", "--globoff"]).args(args).args(["-K", "-"]);
        let token = is_huggingface(url).then(token).flatten();
        let mut config = config_line("url", url);
        if let Some(t) = &token {
            config += &config_line("header", &format!("Authorization: Bearer {t}"));
        }
        Self {
            cmd,
            config,
            authenticated: token.is_some(),
        }
    }

    /// Whether a token is being sent.
    pub fn authenticated(&self) -> bool {
        self.authenticated
    }

    /// Start curl with stdout and stderr piped.
    pub fn spawn(mut self) -> io::Result<Child> {
        self.cmd
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut child = self
            .cmd
            .spawn()
            .map_err(|e| io::Error::other(format!("running curl: {e}")))?;
        if let Some(mut stdin) = child.stdin.take() {
            match stdin.write_all(self.config.as_bytes()) {
                // curl left before it read its config: what it has to say is on its stderr.
                Err(e) if e.kind() == io::ErrorKind::BrokenPipe => {}
                written => written?,
            }
        }
        Ok(child)
    }

    /// Run curl to completion.
    pub fn output(self) -> io::Result<Output> {
        self.spawn()?.wait_with_output()
    }
}

/// What to tell someone whose request was refused.
///
/// The hub answers 401 for a repo that does not exist as well as for one that is gated, so
/// the message names both — and says whether a token was sent, since "set HF_TOKEN" is
/// useless advice to someone whose token was just rejected.
pub fn refusal_hint(status: u16, authenticated: bool) -> Option<String> {
    match (status, authenticated) {
        (401 | 403, false) => Some(
            "no such repo on HuggingFace, or it is private or gated: accept its terms on \
             huggingface.co and set HF_TOKEN (or run `hf auth login`)"
                .to_string(),
        ),
        (401 | 403, true) => Some(
            "no such repo on HuggingFace, or your token does not grant access to it: \
             accept its terms on huggingface.co with the account the token belongs to"
                .to_string(),
        ),
        (404, _) => Some("no such repo or file on HuggingFace".to_string()),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_token_is_looked_up_in_the_order_the_hf_tools_use() {
        let d = tempfile::tempdir().expect("temp dir");
        std::fs::write(d.path().join("token"), "hf_file\n").expect("write");
        let env = |hf_token: Option<&str>, hub_token: Option<&str>| TokenSources {
            hf_token: hf_token.map(Into::into),
            hub_token: hub_token.map(Into::into),
            hf_home: Some(d.path().as_os_str().to_owned()),
            home: Some("/nonexistent".into()),
            ..Default::default()
        };

        assert_eq!(
            token_from(&env(Some("hf_env"), Some("hf_old"))),
            Some("hf_env".into())
        );
        assert_eq!(
            token_from(&env(None, Some("hf_old"))),
            Some("hf_old".into())
        );
        assert_eq!(token_from(&env(None, None)), Some("hf_file".into()));
        assert_eq!(
            token_from(&TokenSources {
                hf_token: Some("  ".into()),
                home: Some("/nonexistent".into()),
                ..Default::default()
            }),
            None
        );
    }

    #[test]
    fn the_default_token_file_lives_under_the_cache_directory() {
        let d = tempfile::tempdir().expect("temp dir");
        let dir = d.path().join(".cache/huggingface");
        std::fs::create_dir_all(&dir).expect("mkdir");
        std::fs::write(dir.join("token"), "hf_default").expect("write");
        assert_eq!(
            token_from(&TokenSources {
                home: Some(d.path().as_os_str().to_owned()),
                ..Default::default()
            }),
            Some("hf_default".into())
        );
    }

    #[test]
    fn the_token_file_is_found_where_huggingface_hub_writes_it() {
        // With `XDG_CACHE_HOME` set, `hf auth login` writes `$XDG_CACHE_HOME/huggingface/
        // token`; with `HF_TOKEN_PATH` set, it writes there. Looking only under
        // `~/.cache/huggingface` sent no token, and a gated repo answered 401 or 403 to a
        // user who was logged in.
        let d = tempfile::tempdir().expect("temp dir");
        let home = d.path().join("home");
        let xdg = d.path().join("xdg");
        std::fs::create_dir_all(xdg.join("huggingface")).expect("mkdir");
        std::fs::write(xdg.join("huggingface/token"), "hf_xdg").expect("write");
        std::fs::write(d.path().join("elsewhere"), "hf_path").expect("write");
        let base = || TokenSources {
            xdg_cache_home: Some(xdg.as_os_str().to_owned()),
            home: Some(home.as_os_str().to_owned()),
            ..Default::default()
        };

        assert_eq!(token_from(&base()), Some("hf_xdg".into()));
        assert_eq!(
            token_from(&TokenSources {
                token_path: Some(d.path().join("elsewhere").into_os_string()),
                ..base()
            }),
            Some("hf_path".into()),
            "HF_TOKEN_PATH names the file outright"
        );
        // HF_HOME, when set, wins over XDG_CACHE_HOME, and a leading `~` is the home.
        std::fs::create_dir_all(home.join("hfh")).expect("mkdir");
        std::fs::write(home.join("hfh/token"), "hf_home").expect("write");
        assert_eq!(
            token_from(&TokenSources {
                hf_home: Some("~/hfh".into()),
                ..base()
            }),
            Some("hf_home".into())
        );
        // An empty XDG_CACHE_HOME is unset, not the current directory.
        assert_eq!(
            token_from(&TokenSources {
                xdg_cache_home: Some("".into()),
                ..base()
            }),
            None
        );
    }

    #[test]
    fn a_token_goes_to_huggingface_and_nowhere_else() {
        assert!(is_huggingface("https://huggingface.co/api/models/x/y"));
        assert!(is_huggingface("https://cdn-lfs.huggingface.co/repos/x"));
        assert!(!is_huggingface("https://huggingface.co.evil.example/x"));
        assert!(!is_huggingface("https://example.com/huggingface.co/x"));
        assert!(
            !is_huggingface("http://huggingface.co/x"),
            "never over plain HTTP"
        );
        assert!(!is_huggingface("https://huggingface.co@evil.example/x"));
    }

    #[test]
    fn paths_are_percent_encoded_but_keep_their_slashes() {
        assert_eq!(
            encode_path("Q4_K_M/model-Q4_K_M.gguf"),
            "Q4_K_M/model-Q4_K_M.gguf"
        );
        assert_eq!(encode_path("a b#c?[1].gguf"), "a%20b%23c%3F%5B1%5D.gguf");
    }

    #[test]
    fn a_url_is_shown_without_what_makes_it_secret() {
        for (url, shown) in [
            ("https://h.example/m.gguf", "https://h.example/m.gguf"),
            (
                "https://h.example/a@b/m.gguf",
                "https://h.example/a@b/m.gguf",
            ),
            (
                "https://h.example/m.gguf?X-Sig=DEMO/a?b",
                "https://h.example/m.gguf?[redacted]",
            ),
            (
                "https://u:p@w@h.example:8/m.gguf#t=1",
                "https://[redacted]@h.example:8/m.gguf#[redacted]",
            ),
            ("https://h.example?k=DEMO", "https://h.example?[redacted]"),
            ("org/repo:Q4", "org/repo:Q4"),
        ] {
            assert_eq!(redact_url(url), shown);
            assert_eq!(redact_url(shown), shown, "redacting twice changes nothing");
        }
        assert_eq!(
            redact("reading https://h/x?k=\"DEMO\" failed,\nsee https://hf.co/docs"),
            "reading https://h/x?[redacted] failed,\nsee https://hf.co/docs"
        );
        let once = redact("fetching https://h/x?[redacted]: HTTP 403");
        assert_eq!(once, "fetching https://h/x?[redacted]: HTTP 403");
    }

    #[test]
    fn a_config_value_cannot_end_its_own_line() {
        assert_eq!(
            config_line("url", "https://h/a\"b\\c\nheader = x"),
            "url = \"https://h/a\\\"b\\\\c\\nheader = x\"\n"
        );
    }

    #[test]
    fn a_401_says_what_to_do_depending_on_whether_a_token_was_sent() {
        assert!(refusal_hint(401, false).unwrap().contains("HF_TOKEN"));
        assert!(!refusal_hint(401, true).unwrap().contains("set HF_TOKEN"));
        assert_eq!(refusal_hint(500, false), None);
    }
}
