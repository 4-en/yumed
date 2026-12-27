//! Lets the owner use their own builds of llama.cpp and stable-diffusion.cpp instead of the downloaded ones.
//! They are used where they are and never changed.

use crate::sidecar::Sidecar;
use anyhow::{anyhow, bail, Context, Result};
use std::path::{Path, PathBuf};

/// These are set by yumed. Others could make the server reachable from outside, or unreachable for yumed.
const RESERVED: [&str; 6] = ["--host", "--port", "--model", "-m", "--api-key", "--api-key-file"];

/// The full path of a program that was given by its path, or just by its name if it is in the search path.
pub fn find(program: &Path) -> Result<PathBuf> {
    let is_name = program.components().count() == 1;
    let in_path = || std::env::split_paths(&std::env::var_os("PATH")?).map(|dir| dir.join(program)).find(|p| p.is_file());
    let path = if program.is_file() { Some(program.to_path_buf()) } else { is_name.then(in_path).flatten() };
    let path = path.ok_or_else(|| anyhow!("There is no program at {}", program.display()))?;
    // Links are kept, because Homebrew for example changes where they lead with each version
    Ok(std::path::absolute(path)?)
}

/// Runs the program with one argument and returns what it prints.
pub fn run(program: &Path, argument: &str) -> Result<String> {
    let mut cmd = tokio::process::Command::new(program);
    Sidecar::use_own_libraries(&mut cmd, program);
    let output = cmd.as_std_mut().arg(argument).stdin(std::process::Stdio::null()).output()
        .with_context(|| format!("{} could not be started", program.display()))?;
    let text = format!("{}{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
    if !output.status.success() {
        bail!("{} does not run on this system: {}", program.display(), text.trim());
    }
    Ok(text)
}

/// Fails with the reason if the chosen program is missing or does not start. There is no silent change to another one.
pub fn check(program: &Path) -> Result<()> {
    if !program.is_file() {
        bail!("There is no program at {} anymore. Choose another one, or \"default\" for the one of yumed", program.display());
    }
    run(program, "--version").map(|_| ())
}

/// Splits options for llama-server at spaces.
pub fn parse_args(text: &str) -> Result<Vec<String>> {
    let args: Vec<String> = text.split_whitespace().map(String::from).collect();
    if let Some(arg) = args.iter().find(|arg| RESERVED.contains(&arg.split('=').next().unwrap_or(arg))) {
        bail!("{arg} is set by yumed and cannot be changed");
    }
    Ok(args)
}
