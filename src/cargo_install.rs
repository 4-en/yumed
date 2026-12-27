//! Updates a yumed that was installed with cargo, again with cargo. So it is still built on this computer, and
//! cargo knows which version it is. Which commit to build comes from the signed release, see `update`.

use crate::update::{old_exe, version_of};
use anyhow::{anyhow, bail, Context, Result};
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::Command;

/// Where people install cargo, or CMake and compilers for it. Services on macOS do not search all of these.
const FOLDERS: &[&str] = &["/opt/homebrew/bin", "/usr/local/bin", "/opt/local/bin", "/usr/bin", "/bin"];
const CARGO: &str = if cfg!(windows) { "cargo.exe" } else { "cargo" };

#[derive(Debug, Clone, PartialEq)]
pub struct CargoInstall {
    /// Contains `bin/yumed`, usually ~/.cargo
    root: PathBuf,
    /// Where cargo got the source code
    source: String,
}

/// Compiled, and ready to replace the old one
pub struct Built {
    cargo: PathBuf,
    commit: String,
}

/// The source in a line of cargo's list, such as `"yumed 0.6.1 (git+https://...#hash)" = ["yumed"]`
fn source_in(list: &str) -> Option<String> {
    list.lines().find_map(|line| {
        let (_, source) = line.trim().strip_prefix("\"yumed ")?.split_once('(')?;
        Some(source.split_once(")\"")?.0.to_string())
    })
}

impl CargoInstall {
    /// Nothing if this program was installed in another way.
    pub fn find(exe: &Path) -> Option<Self> {
        let bin = exe.parent().filter(|dir| dir.ends_with("bin"))?;
        let root = bin.parent()?.to_path_buf();
        let list = std::fs::read_to_string(root.join(".crates.toml")).unwrap_or_default();
        match source_in(&list) {
            Some(source) => Some(Self { root, source }),
            // Put there in another way, but nothing else belongs into that folder
            None => bin.ends_with(".cargo/bin").then(|| Self { root, source: "an unknown source".into() }),
        }
    }

    /// Changes of the owner's own must not get lost.
    fn check_source(&self, repository: &str) -> Result<()> {
        let plain = |url: &str| url.trim_end_matches('/').trim_end_matches(".git").to_string();
        let from = self.source.strip_prefix("git+").and_then(|url| url.split(['?', '#']).next());
        if from.map(plain) != Some(plain(repository)) {
            bail!("yumed was built from {}. Update it there, or replace it with: cargo install --locked --git {repository}", self.source);
        }
        Ok(())
    }

    /// Compiles the new version, which takes minutes. Nothing is replaced yet.
    pub async fn build(&self, repository: &str, commit: &str, version: &str, dir: &Path) -> Result<Built> {
        self.check_source(repository)?;
        if commit.len() != 40 || !commit.bytes().all(|b| b.is_ascii_hexdigit()) {
            bail!("The release names no valid commit");
        }
        let built = Built { cargo: self.find_cargo()?, commit: commit.to_string() };
        // From an attempt that was cut off
        let _ = std::fs::remove_dir_all(dir);
        std::fs::create_dir_all(dir)?;
        let trial = dir.join("root");
        self.install(repository, &built, &trial, dir).await?;
        let program = trial.join("bin").join(self.name());
        let found = tokio::task::spawn_blocking(move || version_of(&program)).await??;
        if found != version {
            bail!("cargo built yumed {found} instead of {version}");
        }
        Ok(built)
    }

    fn name(&self) -> &'static str {
        if cfg!(windows) { "yumed.exe" } else { "yumed" }
    }

    /// Lets cargo replace the program. Quick, because everything is compiled already.
    pub async fn replace(&self, repository: &str, built: &Built, dir: &Path) -> Result<()> {
        let exe = self.root.join("bin").join(self.name());
        let old = old_exe(&exe);
        if cfg!(windows) {
            // A running program can be renamed there, but not replaced
            let _ = std::fs::remove_file(&old);
            std::fs::rename(&exe, &old)?;
        }
        let result = self.install(repository, built, &self.root, dir).await;
        if cfg!(windows) && result.is_err() && !exe.exists() {
            std::fs::rename(&old, &exe)?;
        }
        let _ = std::fs::remove_dir_all(dir);
        result
    }

    async fn install(&self, repository: &str, built: &Built, root: &Path, dir: &Path) -> Result<()> {
        let mut args: Vec<OsString> = ["install", "--locked", "--force", "--git", repository, "--rev", &built.commit, "--root"]
            .iter().map(OsString::from).collect();
        args.extend([root.into(), "--target-dir".into(), dir.join("target").into(), "yumed".into()]);
        // It must not slow down what the owner does, or models that answer
        let mut command = if cfg!(unix) { Command::new("nice") } else { Command::new(&built.cargo) };
        if cfg!(unix) {
            command.args(["-n", "19"]).arg(&built.cargo);
        }
        #[cfg(windows)]
        command.creation_flags(0x0000_4000 | 0x0800_0000); // below normal priority, no window
        let mut child = command
            .args(args)
            .current_dir(dir) // without the settings of a project
            .env("PATH", self.search_path(&built.cargo)?)
            .env("CARGO_TERM_COLOR", "never")
            .env("CARGO_TERM_PROGRESS_WHEN", "never")
            .env("GIT_TERMINAL_PROMPT", "0")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .context("cargo could not be started")?;
        let mut lines = BufReader::new(child.stderr.take().ok_or_else(|| anyhow!("cargo has no output"))?).lines();
        let mut last: Vec<String> = Vec::new();
        while let Ok(Some(line)) = lines.next_line().await {
            tracing::debug!("cargo: {line}");
            // What it compiled does not explain an error
            if !line.trim_start().starts_with("Compiling ") && !line.trim().is_empty() {
                last.push(line);
                last.drain(..last.len().saturating_sub(12));
            }
        }
        if !child.wait().await?.success() {
            bail!("cargo could not build yumed:\n{}", last.join("\n"));
        }
        Ok(())
    }

    fn folders(&self) -> Vec<PathBuf> {
        let home = std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" }).map(PathBuf::from);
        let own = std::env::var_os("CARGO_HOME").map(PathBuf::from).or(home.map(|home| home.join(".cargo")));
        let mut folders: Vec<PathBuf> = own.into_iter().map(|home| home.join("bin")).collect();
        folders.extend(std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()));
        folders.extend(FOLDERS.iter().filter(|_| cfg!(unix)).map(PathBuf::from));
        folders
    }

    fn find_cargo(&self) -> Result<PathBuf> {
        let mut programs = self.folders().into_iter().map(|dir| dir.join(CARGO));
        programs.find(|path| path.is_file()).ok_or_else(|| {
            anyhow!("yumed was installed with cargo, which was not found anymore. Install Rust from https://rustup.rs")
        })
    }

    fn search_path(&self, cargo: &Path) -> Result<OsString> {
        let first = cargo.parent().map(Path::to_path_buf);
        Ok(std::env::join_paths(first.into_iter().chain(self.folders()))?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const REPOSITORY: &str = "https://github.com/4-en/yumed";

    #[test]
    fn knows_where_it_came_from() {
        let list = "[v1]\n\"other 1.0.0 (registry+https://x)\" = [\"yumed\"]\n\"yumed 0.6.1 (git+https://github.com/4-en/yumed#abc)\" = [\"yumed\"]\n";
        let dir = tempfile::tempdir().unwrap();
        let exe = dir.path().join("bin/yumed");
        assert_eq!(CargoInstall::find(&exe), None);
        std::fs::write(dir.path().join(".crates.toml"), list).unwrap();
        let found = CargoInstall::find(&exe).unwrap();
        assert_eq!((found.root.as_path(), found.source.as_str()), (dir.path(), "git+https://github.com/4-en/yumed#abc"));
        assert!(CargoInstall::find(&dir.path().join("other/yumed")).is_none());
        // Copied there by hand
        assert!(CargoInstall::find(Path::new("/nowhere/.cargo/bin/yumed")).is_some());
        assert!(CargoInstall::find(Path::new("/nowhere/.local/bin/yumed")).is_none());
    }

    #[test]
    fn keeps_what_others_built() {
        let is_ours = |source: &str| CargoInstall { root: "/x".into(), source: source.into() }.check_source(REPOSITORY).is_ok();
        for ours in ["git+https://github.com/4-en/yumed#a", "git+https://github.com/4-en/yumed.git?rev=a#a", "git+https://github.com/4-en/yumed/?tag=v1#a"] {
            assert!(is_ours(ours), "{ours}");
        }
        for other in ["git+https://github.com/me/yumed#a", "path+file:///home/me/yumed", "git+https://github.com/4-en/yumed-fork#a", "an unknown source", ""] {
            assert!(!is_ours(other), "{other}");
        }
    }
}
