//! The built binary, run as a user's shell runs it.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::process::{Command, Stdio};

fn sift(home: &std::path::Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_sift"));
    cmd.env("HOME", home).env("USERPROFILE", home);
    cmd
}

#[test]
fn a_reader_that_leaves_is_not_a_crash() {
    // `sift ls | head` ended in a panic message and, in a release build, an abort.
    let home = tempfile::tempdir().unwrap();
    let mut child = sift(home.path())
        .arg("engines")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    // Closed before the first line in practice; `engines` probes paths before it prints.
    drop(child.stdout.take());
    let mut stderr = String::new();
    child
        .stderr
        .take()
        .unwrap()
        .read_to_string(&mut stderr)
        .unwrap();
    child.wait().unwrap();
    assert_eq!(stderr, "");
}

#[cfg(unix)]
#[test]
fn a_full_disk_is_not_taken_for_a_reader_that_left() {
    // `sift ls --json > models.json` on a full disk left a truncated file and not a word.
    let home = tempfile::tempdir().unwrap();
    let out = Command::new("sh")
        .args([
            "-c",
            "trap '' XFSZ; ulimit -f 0; exec \"$0\" engines > \"$HOME/out\"",
        ])
        .arg(env!("CARGO_BIN_EXE_sift"))
        .env("HOME", home.path())
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.starts_with("error: failed printing to stdout"),
        "{stderr}"
    );
    assert_eq!(out.status.code(), Some(1));
}

#[test]
fn the_deprecated_name_of_the_huggingface_cache_still_counts() {
    let home = tempfile::tempdir().unwrap();
    let cache = home.path().join("cache");
    let snapshot = cache.join("models--org--M-GGUF/snapshots/aaa");
    std::fs::create_dir_all(&snapshot).unwrap();
    std::fs::write(snapshot.join("M-Q4_K_M.gguf"), "x").unwrap();
    let out = sift(home.path())
        .args(["ls", "--json"])
        .env_remove("HF_HUB_CACHE")
        .env("HUGGINGFACE_HUB_CACHE", &cache)
        .env("HF_HOME", home.path().join("elsewhere"))
        .output()
        .unwrap();
    let listed = String::from_utf8_lossy(&out.stdout);
    assert!(listed.contains("M-Q4_K_M.gguf"), "{listed}");
}

#[test]
fn a_proxy_does_not_hide_a_local_engine() {
    // With `http_proxy` set, curl asked the proxy for 127.0.0.1 and `bench` reported that
    // no engine was serving.
    let server = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = server.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for stream in server.incoming() {
            let mut stream = stream.unwrap();
            let mut request = [0u8; 8192];
            let n = stream.read(&mut request).unwrap();
            let body = if request[..n].starts_with(b"POST") {
                r#"{"model":"m:1b","eval_count":100,"eval_duration":2000000000}"#
            } else {
                r#"{"models":[{"name":"m:1b"}]}"#
            };
            let head = format!(
                "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: {}\r\n\r\n",
                body.len()
            );
            stream.write_all((head + body).as_bytes()).unwrap();
        }
    });
    let home = tempfile::tempdir().unwrap();
    let out = sift(home.path())
        .args(["bench", "--json", "--repeats", "1", "--lms-port", "1"])
        .args(["--ollama-port", &port.to_string()])
        .env("http_proxy", "http://127.0.0.1:9")
        .env_remove("no_proxy")
        .env_remove("NO_PROXY")
        .output()
        .unwrap();
    let json: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(json["median_tokens_per_sec"], 50.0, "{json}");
}
