//! Replaces this program with a newer release. Releases are signed with a key that is not on GitHub, so nobody
//! who gets access to the repository there can put a program onto the computers of all users.

use crate::cargo_install::{Built, CargoInstall};
use anyhow::{anyhow, bail, Context, Result};
use base64::prelude::*;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::time::Duration;

/// Both can be set when building, for forks and tests
const RELEASES: &str = match option_env!("YUMED_RELEASES") {
    Some(url) => url,
    None => "https://github.com/4-en/yumed/releases",
};
/// For copies that were installed with cargo
const REPOSITORY: &str = match option_env!("YUMED_REPOSITORY") {
    Some(url) => url,
    None => "https://github.com/4-en/yumed",
};
/// In each release, with the commit it was made from
const SOURCE_FILE: &str = "yumed-source-commit.txt";
/// Ed25519. The private key is only on the computer that signs releases, see scripts/sign-release.sh.
const PUBLIC_KEY: &str = match option_env!("YUMED_PUBLIC_KEY") {
    Some(key) => key,
    None => "FQiODl0Qx4MT/qO7/gPaASwiPWbT/ookF69CV5mL8Kg=",
};
/// Releases have about 5 MB
const MAX_BYTES: usize = 100 * 1024 * 1024;

pub const CURRENT: &str = env!("CARGO_PKG_VERSION");

type Version = (u64, u64, u64);

/// Only plain versions like 1.2.3
pub fn parse_version(text: &str) -> Option<Version> {
    let mut parts = text.split('.').map(|part| part.parse().ok().filter(|_| part.bytes().all(|b| b.is_ascii_digit())));
    let version = (parts.next()??, parts.next()??, parts.next()??);
    parts.next().is_none().then_some(version)
}

/// The download for this system
fn archive_name() -> Result<&'static str> {
    Ok(match (std::env::consts::OS, std::env::consts::ARCH) {
        ("linux", "x86_64") => "yumed-x86_64-unknown-linux-gnu.tar.gz",
        ("linux", "aarch64") => "yumed-aarch64-unknown-linux-gnu.tar.gz",
        ("macos", "aarch64") => "yumed-aarch64-apple-darwin.tar.gz",
        ("windows", "x86_64") => "yumed-x86_64-pc-windows-msvc.zip",
        _ => bail!("There is no download for this system. Install yumed with cargo instead"),
    })
}

pub struct Updater {
    pub releases: String,
    pub public_key: Vec<u8>,
    /// The program to replace
    pub exe: PathBuf,
    pub current: String,
    pub repository: String,
    /// For compiling a new version. Deleted afterwards.
    pub build_dir: PathBuf,
}

/// A checked new version that only has to be put in place
pub enum Ready {
    Download { archive: Vec<u8>, version: String },
    Built(CargoInstall, Built),
}

impl Updater {
    pub fn new(exe: PathBuf, work_dir: &Path) -> Self {
        Self {
            releases: RELEASES.to_string(),
            public_key: BASE64_STANDARD.decode(PUBLIC_KEY).unwrap_or_default(),
            exe,
            current: CURRENT.to_string(),
            repository: REPOSITORY.to_string(),
            build_dir: work_dir.join("update-build"),
        }
    }

    /// Removes what an update left that was cut off.
    pub fn clean(&self) {
        let _ = std::fs::remove_dir_all(&self.build_dir);
    }

    /// Whether cargo has to compile new versions, which takes minutes
    pub fn uses_cargo(&self) -> bool {
        CargoInstall::find(&self.exe).is_some()
    }

    fn client(redirects: reqwest::redirect::Policy) -> Result<reqwest::Client> {
        Ok(reqwest::Client::builder()
            .user_agent(concat!("yumed/", env!("CARGO_PKG_VERSION")))
            .connect_timeout(Duration::from_secs(20))
            .read_timeout(Duration::from_secs(60))
            .redirect(redirects)
            .build()?)
    }

    /// The version of the newest release, if it is newer than this one.
    pub async fn check(&self) -> Result<Option<String>> {
        // GitHub redirects this to the page of the release. Unlike its API, that has no strict limits.
        let url = format!("{}/latest", self.releases);
        let answer = Self::client(reqwest::redirect::Policy::none())?.get(&url).send().await?.error_for_status()?;
        let target = answer.headers().get("location").and_then(|l| l.to_str().ok());
        let latest = target.and_then(|t| t.rsplit_once("/tag/v")).map(|(_, version)| version);
        let latest = latest.filter(|v| parse_version(v).is_some()).ok_or_else(|| anyhow!("Could not find the newest version"))?;
        Ok((parse_version(latest) > parse_version(&self.current)).then(|| latest.to_string()))
    }

    async fn download(&self, version: &str, name: &str) -> Result<Vec<u8>> {
        let url = format!("{}/download/v{version}/{name}", self.releases);
        let mut answer = Self::client(reqwest::redirect::Policy::limited(10))?.get(&url).send().await?.error_for_status()?;
        let mut data = Vec::new();
        while let Some(chunk) = answer.chunk().await? {
            data.extend_from_slice(&chunk);
            if data.len() > MAX_BYTES {
                bail!("The download is too large");
            }
        }
        Ok(data)
    }

    /// Puts a version in the place of this program, which has to be started again.
    pub async fn install(&self, version: &str) -> Result<()> {
        self.apply(self.prepare(version).await?).await
    }

    /// Downloads a version and checks it, or compiles it if this one was installed with cargo.
    pub async fn prepare(&self, version: &str) -> Result<Ready> {
        // Otherwise an old release with a known problem could be passed off as new
        if parse_version(version) <= parse_version(&self.current) {
            bail!("yumed {version} is not newer");
        }
        let cargo = CargoInstall::find(&self.exe);
        let name = if cargo.is_some() { SOURCE_FILE } else { archive_name()? };
        let sums = self.download(version, "SHA256SUMS").await?;
        let signature = self.download(version, "SHA256SUMS.sig").await
            .with_context(|| format!("The signature of yumed {version} is missing"))?;
        self.verify(version, &sums, &signature)?;
        let archive = self.download(version, name).await
            .with_context(|| format!("The download of yumed {version} failed"))?;
        let hash = hex::encode(Sha256::digest(&archive));
        let is_listed = String::from_utf8_lossy(&sums).lines().any(|line| line.split_whitespace().eq([hash.as_str(), name]));
        if !is_listed {
            bail!("The download of yumed {version} is damaged");
        }
        let Some(cargo) = cargo else { return Ok(Ready::Download { archive, version: version.to_string() }) };
        let commit = String::from_utf8_lossy(&archive).trim().to_string();
        let built = cargo.build(&self.repository, &commit, version, &self.build_dir).await;
        if built.is_err() {
            self.clean();
        }
        Ok(Ready::Built(cargo, built?))
    }

    pub async fn apply(&self, ready: Ready) -> Result<()> {
        match ready {
            Ready::Download { archive, version } => {
                let exe = self.exe.clone();
                tokio::task::spawn_blocking(move || replace(&exe, &unpack(&archive)?, &version)).await?
            }
            Ready::Built(cargo, built) => cargo.replace(&self.repository, &built, &self.build_dir).await,
        }
    }

    /// The version is signed too, so that an old release cannot get a new number.
    fn verify(&self, version: &str, sums: &[u8], signature: &[u8]) -> Result<()> {
        let signature = BASE64_STANDARD.decode(signature.trim_ascii()).unwrap_or_default();
        let message = [format!("yumed {version}\n").as_bytes(), sums].concat();
        ring::signature::UnparsedPublicKey::new(&ring::signature::ED25519, &self.public_key)
            .verify(&message, &signature)
            .map_err(|_| anyhow!("The signature of yumed {version} is wrong, so it was not installed"))
    }
}

/// Finds the program in the archive.
fn unpack(archive: &[u8]) -> Result<Vec<u8>> {
    use std::io::{Cursor, Read};
    let mut program = Vec::new();
    if cfg!(windows) {
        zip::ZipArchive::new(Cursor::new(archive))?.by_name("yumed.exe")?.read_to_end(&mut program)?;
        return Ok(program);
    }
    for entry in tar::Archive::new(flate2::read::GzDecoder::new(archive)).entries()? {
        let mut entry = entry?;
        if entry.path()?.file_name() == Some("yumed".as_ref()) && entry.header().entry_type().is_file() {
            entry.read_to_end(&mut program)?;
            return Ok(program);
        }
    }
    bail!("The download does not contain yumed")
}

fn replace(exe: &Path, program: &[u8], version: &str) -> Result<()> {
    let dir = exe.parent().ok_or_else(|| anyhow!("The folder of yumed is not known"))?;
    let new = dir.join(if cfg!(windows) { "yumed.new.exe" } else { ".yumed.new" });
    let result = (|| {
        std::fs::write(&new, program).with_context(|| format!("yumed may not change its folder {}", dir.display()))?;
        #[cfg(unix)]
        std::fs::set_permissions(&new, std::os::unix::fs::PermissionsExt::from_mode(0o755))?;
        // For example if this system is too old for it
        if version_of(&new)? != version {
            bail!("yumed {version} does not run on this computer");
        }
        if cfg!(windows) {
            // A running program can be renamed there, but not replaced
            let old = old_exe(exe);
            let _ = std::fs::remove_file(&old);
            std::fs::rename(exe, &old)?;
            if let Err(e) = std::fs::rename(&new, exe) {
                std::fs::rename(&old, exe)?;
                return Err(e.into());
            }
        } else {
            std::fs::rename(&new, exe)?;
        }
        Ok(())
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&new);
    }
    result
}

pub fn old_exe(exe: &Path) -> PathBuf {
    exe.with_file_name("yumed.old.exe")
}

pub(crate) fn version_of(program: &Path) -> Result<String> {
    for attempt in 0.. {
        match std::process::Command::new(program).arg("--version").stdin(std::process::Stdio::null()).output() {
            // Another thread that starts a program right now can still have the new file open
            Err(e) if e.kind() == std::io::ErrorKind::ExecutableFileBusy && attempt < 20 => {
                std::thread::sleep(Duration::from_millis(50));
            }
            output => {
                let output = output.context("The new version does not run on this computer")?;
                return Ok(String::from_utf8_lossy(&output.stdout).trim().trim_start_matches("yumed ").to_string());
            }
        }
    }
    unreachable!()
}

/// Continues as the new version. Only returns if that fails.
#[cfg(unix)]
pub fn restart(command: &[String]) -> anyhow::Error {
    use std::os::unix::process::CommandExt;
    // Keeps the process ID, so that systemd, launchd or a terminal do not notice
    std::process::Command::new(&command[0]).args(&command[1..]).exec().into()
}

#[cfg(not(unix))]
pub fn restart(command: &[String]) -> anyhow::Error {
    // Waits until this one has ended
    match std::process::Command::new(&command[0]).args(&command[1..]).arg("--after-update").spawn() {
        Ok(_) => std::process::exit(0),
        Err(e) => e.into(),
    }
}
