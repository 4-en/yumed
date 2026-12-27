//! Updates from a server on this computer, with a key of their own.

use axum::{extract::Path as UrlPath, http::StatusCode, response::Redirect, routing::get, Router};
use base64::prelude::*;
use ring::signature::{Ed25519KeyPair, KeyPair};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use yume_engine::node_manager::NodeManager;
use yume_engine::update::{parse_version, Updater, CURRENT};

type Files = Arc<Mutex<HashMap<String, Vec<u8>>>>;

/// Offers `latest`, and the files under "v1.2.3/name"
async fn releases(latest: &str) -> (String, Files) {
    let files = Files::default();
    let (shared, target) = (Arc::clone(&files), format!("/somewhere/releases/tag/v{latest}"));
    let app = Router::new()
        .route("/latest", get(move || async move { Redirect::temporary(&target) }))
        .route("/download/:version/:name", get(move |UrlPath((version, name)): UrlPath<(String, String)>| async move {
            shared.lock().unwrap().get(&format!("{version}/{name}")).cloned().ok_or(StatusCode::NOT_FOUND)
        }));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    (url, files)
}

fn archive(program: &[u8]) -> (String, Vec<u8>) {
    let target = format!("{}-{}", std::env::consts::ARCH, match std::env::consts::OS {
        "linux" => "unknown-linux-gnu.tar.gz",
        "macos" => "apple-darwin.tar.gz",
        _ => "pc-windows-msvc.zip",
    });
    let data = if cfg!(windows) {
        let mut zip = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
        zip.start_file("yumed.exe", zip::write::SimpleFileOptions::default()).unwrap();
        std::io::Write::write_all(&mut zip, program).unwrap();
        zip.finish().unwrap().into_inner()
    } else {
        let mut tar = tar::Builder::new(flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast()));
        for (name, data) in [("./README.md", &b"hi"[..]), ("./yumed", program)] {
            let mut header = tar::Header::new_gnu();
            header.set_size(data.len() as u64);
            header.set_mode(0o755);
            tar.append_data(&mut header, name, data).unwrap();
        }
        tar.into_inner().unwrap().finish().unwrap()
    };
    (format!("yumed-{target}"), data)
}

fn publish(files: &Files, key: &Ed25519KeyPair, version: &str, program: &[u8]) {
    let (name, data) = archive(program);
    let sums = format!("{}  {name}\n", hex::encode(Sha256::digest(&data)));
    let signature = BASE64_STANDARD.encode(key.sign(format!("yumed {version}\n{sums}").as_bytes()));
    let mut files = files.lock().unwrap();
    files.insert(format!("v{version}/{name}"), data);
    files.insert(format!("v{version}/SHA256SUMS"), sums.into());
    files.insert(format!("v{version}/SHA256SUMS.sig"), format!("{signature}\n").into());
}

fn key(n: u8) -> Ed25519KeyPair {
    Ed25519KeyPair::from_seed_unchecked(&[n; 32]).unwrap()
}

fn updater(url: &str, exe: &Path) -> Updater {
    let public_key = key(1).public_key().as_ref().to_vec();
    Updater { releases: url.into(), public_key, exe: exe.into(), current: "0.0.1".into() }
}

fn leftovers(dir: &Path) -> Vec<String> {
    let mut names: Vec<_> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
    names.retain(|name| name.contains("new"));
    names
}

#[tokio::test]
async fn installs_a_signed_release() {
    let dir = tempfile::tempdir().unwrap();
    let exe = dir.path().join(if cfg!(windows) { "yumed.exe" } else { "yumed" });
    std::fs::write(&exe, "old").unwrap();
    let program = std::fs::read(env!("CARGO_BIN_EXE_yumed")).unwrap();
    let (url, files) = releases(CURRENT).await;
    publish(&files, &key(1), CURRENT, &program);
    let updater = updater(&url, &exe);
    assert_eq!(updater.check().await.unwrap().as_deref(), Some(CURRENT));
    updater.install(CURRENT).await.unwrap();
    assert!(std::fs::read(&exe).unwrap() == program);
    let output = std::process::Command::new(&exe).arg("--version").output().unwrap();
    assert_eq!(String::from_utf8_lossy(&output.stdout).trim(), format!("yumed {CURRENT}"));
    assert!(leftovers(dir.path()).is_empty());
    let same = Updater { current: CURRENT.into(), ..updater };
    assert_eq!(same.check().await.unwrap(), None);
    assert!(same.install(CURRENT).await.unwrap_err().to_string().contains("not newer"));
}

#[tokio::test]
async fn refuses_anything_else() {
    let dir = tempfile::tempdir().unwrap();
    let exe = dir.path().join("yumed");
    std::fs::write(&exe, "old").unwrap();
    let program = *b"not a program";
    let (url, files) = releases("0.9.0").await;
    let updater = updater(&url, &exe);
    let refuses = |version: &'static str, reason: &'static str| {
        let (updater, exe, dir) = (&updater, &exe, dir.path());
        async move {
            let error = format!("{:#}", updater.install(version).await.unwrap_err());
            assert!(error.contains(reason), "{error}");
            assert_eq!(std::fs::read_to_string(exe).unwrap(), "old");
            assert!(leftovers(dir).is_empty());
        }
    };
    let copy = |from: &str, to: &str| {
        let mut files = files.lock().unwrap();
        let copies: Vec<_> = files.iter().filter_map(|(k, v)| Some((format!("{to}/{}", k.strip_prefix(&format!("{from}/"))?), v.clone()))).collect();
        files.extend(copies);
    };

    refuses("0.9.0", "404").await;
    publish(&files, &key(2), "0.9.0", &program);
    refuses("0.9.0", "signature of yumed 0.9.0 is wrong").await;
    // An old release under a new number
    publish(&files, &key(1), "0.8.0", &program);
    copy("v0.8.0", "v0.9.0");
    refuses("0.9.0", "signature").await;
    // Signed, but not for this system
    publish(&files, &key(1), "0.9.0", &program);
    refuses("0.9.0", "does not run").await;
    let archive = archive(b"").0;
    files.lock().unwrap().insert(format!("v0.9.0/{archive}"), b"changed".to_vec());
    refuses("0.9.0", "damaged").await;
    files.lock().unwrap().remove("v0.9.0/SHA256SUMS.sig");
    refuses("0.9.0", "signature of yumed 0.9.0 is missing").await;

    let cargo = Updater { exe: "/home/me/.cargo/bin/yumed".into(), ..updater };
    assert!(cargo.install("0.9.0").await.unwrap_err().to_string().contains("cargo install"));
}

#[tokio::test]
async fn updates_by_itself_only_if_that_is_wanted() {
    let dir = tempfile::tempdir().unwrap();
    let (url, files) = releases("0.9.0").await;
    publish(&files, &key(1), "0.9.0", b"not a program");
    let mut manager = NodeManager::new(dir.path().into(), true, None);
    manager.updater = Some(updater(&url, &dir.path().join("yumed")));
    let manager = Arc::new(manager);
    // The attempt fails, which shows that there was one
    let _ = tokio::time::timeout(Duration::from_secs(1), manager.keep_updated(Duration::ZERO)).await;
    let info = manager.check_update(Duration::from_secs(60)).await;
    assert_eq!((info.latest.as_deref(), info.auto, info.error), (Some("0.9.0"), false, None));
    manager.set_auto_update(true).unwrap();
    let running = Arc::clone(&manager);
    tokio::spawn(async move { running.keep_updated(Duration::ZERO).await });
    // Can take a while on a busy computer
    for _ in 0..300 {
        let info = manager.check_update(Duration::from_secs(60)).await;
        if let Some(error) = info.error {
            assert!(info.auto && error.contains("does not run"), "{error}");
            return;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    panic!("there was no attempt");
}

#[test]
fn versions() {
    assert!(parse_version("0.10.0") > parse_version("0.9.9"));
    assert_eq!(parse_version("1.2.3"), Some((1, 2, 3)));
    for wrong in ["", "1.2", "1.2.3.4", "1.2.3-beta", "+1.2.3", "v1.2.3", "a.b.c", "1..3"] {
        assert_eq!(parse_version(wrong), None, "{wrong}");
    }
}
