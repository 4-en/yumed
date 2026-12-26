//! Starts yumed in the background together with the computer.
//!
//! Linux: a systemd user service. macOS: a launch agent. Windows: a "Run" entry in the registry.
//! None of them need administrator rights.

use anyhow::{anyhow, bail, Context, Result};
use std::path::PathBuf;
use std::process::{Command, Stdio};

/// How yumed is started. The arguments are the ones that differ from the defaults.
#[derive(Clone, Debug)]
pub struct Autostart {
    pub exe: PathBuf,
    pub args: Vec<String>,
}

fn run(program: &str, args: &[&str]) -> Result<String> {
    let out = Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .output()
        .with_context(|| format!("{program} is not available"))?;
    if !out.status.success() {
        bail!("{program} {}: {}", args.join(" "), String::from_utf8_lossy(&out.stderr).trim());
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

/// A quoted argument for ExecStart in a systemd unit.
pub fn systemd_quote(arg: &str) -> String {
    let escaped = arg.replace('\\', "\\\\").replace('"', "\\\"").replace('%', "%%").replace('$', "$$");
    format!("\"{escaped}\"")
}

pub fn xml_escape(text: &str) -> String {
    text.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;")
}

/// A quoted argument for a Windows command line.
pub fn windows_quote(arg: &str) -> String {
    let mut out = String::from("\"");
    let mut backslashes = 0;
    for c in arg.chars() {
        if c == '"' {
            out.push_str(&"\\".repeat(backslashes + 1));
        }
        backslashes = if c == '\\' { backslashes + 1 } else { 0 };
        out.push(c);
    }
    out.push_str(&"\\".repeat(backslashes));
    out.push('"');
    out
}

impl Autostart {
    /// Call this early: on Linux the path is no longer correct once the program was replaced.
    pub fn new(args: Vec<String>) -> Result<Self> {
        Ok(Self { exe: std::env::current_exe()?, args })
    }

    /// The program and its arguments
    pub fn command(&self) -> Vec<String> {
        let mut command = vec![self.exe.to_string_lossy().into_owned(), "--service".to_string()];
        command.extend(self.args.iter().cloned());
        command
    }

    pub fn systemd_unit(&self) -> String {
        let command: Vec<String> = self.command().iter().map(|a| systemd_quote(a)).collect();
        format!(
            "[Unit]\nDescription=yumed, runs AI models for yume.host\n\n\
             [Service]\nExecStart={}\nRestart=on-failure\nRestartSec=10\n\n\
             [Install]\nWantedBy=default.target\n",
            command.join(" ")
        )
    }

    pub fn launch_agent(&self) -> String {
        let command: String =
            self.command().iter().map(|a| format!("    <string>{}</string>\n", xml_escape(a))).collect();
        format!(
            "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
             <!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n\
             <plist version=\"1.0\">\n<dict>\n  <key>Label</key>\n  <string>{LABEL}</string>\n\
             \x20 <key>ProgramArguments</key>\n  <array>\n{command}  </array>\n\
             \x20 <key>RunAtLoad</key>\n  <true/>\n\
             \x20 <key>KeepAlive</key>\n  <dict>\n    <key>SuccessfulExit</key>\n    <false/>\n  </dict>\n\
             </dict>\n</plist>\n"
        )
    }

    /// PowerShell starts it, because a console program would otherwise open a window at login.
    pub fn windows_command(&self) -> String {
        let quote = |s: &str| format!("'{}'", s.replace('\'', "''"));
        let command = self.command();
        let args: Vec<String> = command[1..].iter().map(|a| windows_quote(a)).collect();
        let script = format!(
            "Start-Process -WindowStyle Hidden -FilePath {} -ArgumentList {}",
            quote(&command[0]),
            quote(&args.join(" "))
        );
        // Encoded, so that no quoting rules of the registry or PowerShell apply
        use base64::prelude::*;
        let utf16: Vec<u8> = script.encode_utf16().flat_map(u16::to_le_bytes).collect();
        format!(
            "powershell.exe -NoProfile -WindowStyle Hidden -EncodedCommand {}",
            BASE64_STANDARD.encode(utf16)
        )
    }
}

const LABEL: &str = "host.yume.yumed";

#[cfg(unix)]
fn home() -> Result<PathBuf> {
    std::env::var_os("HOME").filter(|h| !h.is_empty()).map(PathBuf::from).ok_or_else(|| anyhow!("HOME is not set"))
}

#[cfg(unix)]
fn write(path: &std::path::Path, content: &str) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, content).with_context(|| format!("Could not write {}", path.display()))
}

#[cfg(target_os = "linux")]
mod system {
    use super::*;
    const UNIT: &str = "yumed.service";

    fn unit_path() -> Result<PathBuf> {
        let config = match std::env::var_os("XDG_CONFIG_HOME").filter(|d| !d.is_empty()) {
            Some(dir) => PathBuf::from(dir),
            None => home()?.join(".config"),
        };
        Ok(config.join("systemd/user").join(UNIT))
    }

    impl Autostart {
        pub fn is_enabled(&self) -> bool {
            unit_path().is_ok_and(|p| p.exists()) && run("systemctl", &["--user", "is-enabled", UNIT]).is_ok()
        }

        /// Returns a note for the user if there is something to know.
        pub fn enable(&self) -> Result<Option<String>> {
            run("systemctl", &["--user", "show-environment"])
                .context("Starting automatically needs systemd, which is not available for this user")?;
            write(&unit_path()?, &self.systemd_unit())?;
            run("systemctl", &["--user", "daemon-reload"])?;
            run("systemctl", &["--user", "enable", UNIT])?;
            // Starts the service with the computer rather than at login
            let user = std::env::var("USER").or_else(|_| run("id", &["-un"])).unwrap_or_default();
            let already = !user.trim().is_empty() && PathBuf::from("/var/lib/systemd/linger").join(user.trim()).exists();
            Ok(match run("loginctl", &["--no-ask-password", "enable-linger"]) {
                Ok(_) => None,
                Err(_) if already => None,
                Err(_) => Some(
                    "yumed starts when you log in. To start it before that, run: sudo loginctl enable-linger $USER".into(),
                ),
            })
        }

        pub fn disable(&self) -> Result<()> {
            let path = unit_path()?;
            if path.exists() {
                // Lets a running yumed continue. Lingering stays, since other programs may need it.
                run("systemctl", &["--user", "disable", UNIT])?;
                std::fs::remove_file(&path)?;
                run("systemctl", &["--user", "daemon-reload"])?;
            }
            Ok(())
        }

        pub fn start_now(&self) -> Result<()> {
            run("systemctl", &["--user", "restart", UNIT]).map(drop)
        }
    }
}

#[cfg(target_os = "macos")]
mod system {
    use super::*;

    fn agent_path() -> Result<PathBuf> {
        Ok(home()?.join("Library/LaunchAgents").join(format!("{LABEL}.plist")))
    }

    fn domain() -> Result<String> {
        Ok(format!("gui/{}", run("id", &["-u"])?.trim()))
    }

    impl Autostart {
        pub fn is_enabled(&self) -> bool {
            agent_path().is_ok_and(|p| p.exists())
        }

        pub fn enable(&self) -> Result<Option<String>> {
            write(&agent_path()?, &self.launch_agent())?;
            Ok(Some("yumed starts when you log in.".into()))
        }

        pub fn disable(&self) -> Result<()> {
            // Lets a running yumed continue
            match std::fs::remove_file(agent_path()?) {
                Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e.into()),
                _ => Ok(()),
            }
        }

        pub fn start_now(&self) -> Result<()> {
            let domain = domain()?;
            // Fails if it was not loaded yet
            let _ = run("launchctl", &["bootout", &format!("{domain}/{LABEL}")]);
            run("launchctl", &["bootstrap", &domain, &agent_path()?.to_string_lossy()]).map(drop)
        }
    }
}

#[cfg(windows)]
mod system {
    use super::*;
    const KEY: &str = r"HKCU\Software\Microsoft\Windows\CurrentVersion\Run";

    impl Autostart {
        pub fn is_enabled(&self) -> bool {
            run("reg", &["query", KEY, "/v", LABEL]).is_ok()
        }

        pub fn enable(&self) -> Result<Option<String>> {
            run("reg", &["add", KEY, "/v", LABEL, "/t", "REG_SZ", "/d", &self.windows_command(), "/f"])?;
            Ok(Some("yumed starts when you log in.".into()))
        }

        pub fn disable(&self) -> Result<()> {
            if self.is_enabled() {
                run("reg", &["delete", KEY, "/v", LABEL, "/f"])?;
            }
            Ok(())
        }

        pub fn start_now(&self) -> Result<()> {
            let command = self.windows_command();
            let args: Vec<&str> = command.split(' ').skip(1).collect();
            // The output is not captured: yumed would inherit it, and this would wait for it
            let status = Command::new("powershell.exe")
                .args(args)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()?;
            if !status.success() {
                bail!("yumed could not be started in the background");
            }
            Ok(())
        }
    }
}

#[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
mod system {
    use super::*;
    impl Autostart {
        pub fn is_enabled(&self) -> bool {
            false
        }
        pub fn enable(&self) -> Result<Option<String>> {
            bail!("Starting automatically is not supported on this system")
        }
        pub fn disable(&self) -> Result<()> {
            Ok(())
        }
        pub fn start_now(&self) -> Result<()> {
            bail!("Starting automatically is not supported on this system")
        }
    }
}
