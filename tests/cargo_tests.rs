//! Updates a program that was installed with cargo, with the real cargo and a repository on this computer.

use axum::{extract::Path as UrlPath, http::StatusCode, response::Redirect, routing::get, Router};
use base64::prelude::*;
use ring::signature::{Ed25519KeyPair, KeyPair};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use yume_engine::update::Updater;

fn run(program: &str, args: &[&str], dir: &Path) -> String {
    let output = Command::new(program).args(args).current_dir(dir).output().unwrap();
    assert!(output.status.success(), "{program} {args:?}: {}", String::from_utf8_lossy(&output.stderr));
    String::from_utf8_lossy(&output.stdout).trim().to_string()
}

/// Commits a small program that calls itself yumed, and returns the commit.
fn commit(repository: &Path, version: &str, main: &str) -> String {
    std::fs::create_dir_all(repository.join("src")).unwrap();
    let write = |name: &str, text: String| std::fs::write(repository.join(name), text).unwrap();
    write("Cargo.toml", format!("[package]\nname = \"yumed\"\nversion = \"{version}\"\nedition = \"2021\"\n"));
    write("Cargo.lock", format!("version = 3\n\n[[package]]\nname = \"yumed\"\nversion = \"{version}\"\n"));
    write("src/main.rs", main.into());
    run("git", &["add", "-A"], repository);
    run("git", &["-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false", "commit", "-qm", version], repository);
    run("git", &["rev-parse", "HEAD"], repository)
}

const MAIN: &str = r#"fn main() {
    if std::env::args().nth(1).is_none() { std::thread::sleep(std::time::Duration::from_secs(60)); }
    println!("yumed {}", env!("CARGO_PKG_VERSION"));
}"#;

#[tokio::test]
async fn cargo_updates_what_cargo_installed() {
    let dir = tempfile::tempdir().unwrap();
    // Keeps the computer's own cargo folder clean. This is the only test in this program.
    std::env::set_var("CARGO_HOME", dir.path().join("cargo-home"));
    let repository = dir.path().join("repository");
    std::fs::create_dir(&repository).unwrap();
    run("git", &["init", "-q"], &repository);
    let url = format!("file://{}{}", if cfg!(windows) { "/" } else { "" }, repository.display().to_string().replace('\\', "/"));
    commit(&repository, "0.0.1", MAIN);
    let root = dir.path().join("root");
    run("cargo", &["install", "--locked", "--git", &url, "--root", root.to_str().unwrap()], dir.path());
    let exe = root.join("bin").join(if cfg!(windows) { "yumed.exe" } else { "yumed" });
    let version = || run(exe.to_str().unwrap(), &["--version"], dir.path());
    assert_eq!(version(), "yumed 0.0.1");

    let commits = HashMap::from([
        ("0.0.2", commit(&repository, "0.0.2", "fn main() { this is no program }")),
        ("0.0.3", commit(&repository, "0.0.3", MAIN)),
        ("0.0.4", "f".repeat(40)),
        ("0.0.5", "--config=x".into()),
    ]);
    // Newer than what was signed. It must not be built.
    commit(&repository, "0.0.9", MAIN);
    let key = Ed25519KeyPair::from_seed_unchecked(&[1; 32]).unwrap();
    let files = Arc::new(Mutex::new(HashMap::<String, Vec<u8>>::new()));
    let publish = |version: &str, commit: &str, key: &Ed25519KeyPair| {
        let sums = format!("{}  yumed-source-commit.txt\n", hex::encode(Sha256::digest(format!("{commit}\n"))));
        let signature = BASE64_STANDARD.encode(key.sign(format!("yumed {version}\n{sums}").as_bytes()));
        let mut files = files.lock().unwrap();
        files.insert(format!("v{version}/yumed-source-commit.txt"), format!("{commit}\n").into());
        files.insert(format!("v{version}/SHA256SUMS"), sums.into());
        files.insert(format!("v{version}/SHA256SUMS.sig"), signature.into());
    };
    commits.iter().for_each(|(version, commit)| publish(version, commit, &key));
    let shared = Arc::clone(&files);
    let app = Router::new()
        .route("/latest", get(|| async { Redirect::temporary("/releases/tag/v0.0.3") }))
        .route("/download/:version/:name", get(move |UrlPath((version, name)): UrlPath<(String, String)>| async move {
            shared.lock().unwrap().get(&format!("{version}/{name}")).cloned().ok_or(StatusCode::NOT_FOUND)
        }));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let releases = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let build_dir = dir.path().join("build");
    let updater = |repository: &str| Updater {
        releases: releases.clone(), public_key: key.public_key().as_ref().to_vec(), exe: exe.clone(),
        current: "0.0.1".into(), repository: repository.into(), build_dir: build_dir.clone(),
    };
    assert!(updater(&url).uses_cargo());

    let other_key = Ed25519KeyPair::from_seed_unchecked(&[2; 32]).unwrap();
    publish("0.0.6", &commits["0.0.3"], &other_key);
    for (version_to_install, reason) in [
        ("0.0.2", "could not build"), ("0.0.4", "could not build"), ("0.0.5", "no valid commit"), ("0.0.6", "signature"), ("0.0.7", "404"),
    ] {
        let error = format!("{:#}", updater(&url).install(version_to_install).await.unwrap_err());
        assert!(error.contains(reason), "{version_to_install}: {error}");
        assert!(version() == "yumed 0.0.1" && !build_dir.exists());
    }
    // The commit of another version under this number
    publish("0.0.8", &commits["0.0.3"], &key);
    assert!(updater(&url).install("0.0.8").await.unwrap_err().to_string().contains("built yumed 0.0.3 instead"));
    let error = updater("https://example.com/yumed").install("0.0.3").await.unwrap_err().to_string();
    assert!(error.contains("was built from git+file"), "{error}");
    assert_eq!(version(), "yumed 0.0.1");

    // Also while it runs
    let mut running = Command::new(&exe).stdout(Stdio::null()).spawn().unwrap();
    updater(&url).install("0.0.3").await.unwrap();
    assert!(running.try_wait().unwrap().is_none());
    running.kill().unwrap();
    running.wait().unwrap();
    assert!(version() == "yumed 0.0.3" && !build_dir.exists());
    let list = std::fs::read_to_string(root.join(".crates.toml")).unwrap();
    assert!(list.contains("yumed 0.0.3 (git+file") && !list.contains("0.0.1"), "{list}");
    // The command from the instructions still works afterwards
    run("cargo", &["install", "--locked", "--git", &url, "--root", root.to_str().unwrap()], dir.path());
    assert_eq!(version(), "yumed 0.0.9");
}
