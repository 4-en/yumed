//! Notices when the owner uses the computer, so that models can be paused by themselves. Only on Linux for now.
//! What it finds stays on this computer: the server only learns that the models are paused.

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::process::Command;
use std::time::Duration;
use tokio::time::Instant;

pub const IS_SUPPORTED: bool = cfg!(target_os = "linux");
pub const CHECK_INTERVAL: Duration = Duration::from_secs(5);
/// Models stay paused for this long afterwards, for example if a game is restarted
pub const GRACE: Duration = Duration::from_secs(120);

const MAX_PROGRAMS: usize = 50;
const MAX_NAME: usize = 100;

#[derive(Serialize, Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    #[default]
    Off,
    /// While a game runs that was started by Steam, or one of the chosen programs
    Games,
    /// While someone is signed in and the screen is not locked
    InUse,
}

#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq, Eq)]
pub struct AutoPause {
    #[serde(default)]
    pub mode: Mode,
    /// File names of programs that count as games, such as "game.exe"
    #[serde(default)]
    pub programs: Vec<String>,
}

impl AutoPause {
    /// Also accepts whole paths. Only their last part matters.
    pub fn checked(self) -> Result<Self> {
        let mut programs: Vec<String> = Vec::new();
        for program in &self.programs {
            let name = file_name(program.trim()).trim();
            if name.is_empty() {
                continue;
            }
            if name.chars().count() > MAX_NAME {
                bail!("The name of a program is too long");
            }
            if !programs.iter().any(|p| p.eq_ignore_ascii_case(name)) {
                programs.push(name.to_string());
            }
        }
        if programs.len() > MAX_PROGRAMS {
            bail!("At most {MAX_PROGRAMS} programs are possible");
        }
        Ok(Self { mode: self.mode, programs })
    }

    /// Whether the owner needs the computer now. Takes some milliseconds.
    pub fn is_needed(&self) -> bool {
        match self.mode {
            Mode::Off => false,
            Mode::Games => is_game_running(Path::new("/proc"), &self.programs),
            Mode::InUse => is_screen_unlocked(),
        }
    }
}

/// Windows programs in Wine have paths like Z:\games\game.exe
fn file_name(path: &str) -> &str {
    path.rsplit(['/', '\\']).next().unwrap_or(path)
}

fn is_game_running(proc: &Path, programs: &[String]) -> bool {
    let Ok(entries) = std::fs::read_dir(proc) else { return false };
    entries.flatten().any(|entry| {
        let is_process = entry.file_name().to_string_lossy().bytes().all(|b| b.is_ascii_digit());
        // Fails for processes that ended a moment ago
        is_process && std::fs::read(entry.path().join("cmdline")).is_ok_and(|command| is_game(&command, programs))
    })
}

/// `command` is the program and its arguments, separated by zeros.
fn is_game(command: &[u8], programs: &[String]) -> bool {
    let arguments: Vec<_> = command.split(|b| *b == 0).map(String::from_utf8_lossy).collect();
    // Steam starts every game with a program of its own, which runs until the game and all of its parts have ended:
    // .../reaper SteamLaunch AppId=570 -- ...
    if arguments.windows(2).any(|pair| pair[0] == "SteamLaunch" && pair[1].starts_with("AppId=")) {
        return true;
    }
    programs.iter().any(|program| program.eq_ignore_ascii_case(file_name(&arguments[0])))
}

/// False if that is not known, so that models keep working.
fn is_screen_unlocked() -> bool {
    let ask = |arguments: &[&str]| {
        let output = Command::new("loginctl").args(arguments).output().ok().filter(|o| o.status.success())?;
        Some(String::from_utf8_lossy(&output.stdout).trim().to_string())
    };
    let Some(user) = user_id() else { return false };
    // yumed itself runs in the background and has no session with a screen
    let Some(session) = ask(&["show-user", &user, "--property=Display", "--value"]).filter(|s| !s.is_empty()) else {
        return false;
    };
    ask(&["show-session", &session, "--property=Active", "--property=LockedHint"]).is_some_and(|text| is_unlocked(&text))
}

fn is_unlocked(properties: &str) -> bool {
    let has = |line| properties.lines().any(|l| l.trim() == line);
    has("Active=yes") && has("LockedHint=no")
}

fn user_id() -> Option<String> {
    #[cfg(unix)]
    return std::fs::metadata("/proc/self").ok().map(|m| std::os::unix::fs::MetadataExt::uid(&m).to_string());
    #[cfg(not(unix))]
    None
}

/// Turns what is noticed into a pause that does not flicker.
#[derive(Default, Debug)]
pub struct Watcher {
    needed_at: Option<Instant>,
    is_paused: bool,
    /// The owner wants the models although the computer is in use, until that ends
    is_overruled: bool,
}

impl Watcher {
    pub fn update(&mut self, is_needed: bool, now: Instant) -> bool {
        if is_needed {
            self.needed_at = Some(now);
            self.is_paused = !self.is_overruled;
        } else {
            self.is_overruled = false;
            if self.needed_at.is_none_or(|at| now.duration_since(at) >= GRACE) {
                self.is_paused = false;
            }
        }
        self.is_paused
    }

    pub fn overrule(&mut self) {
        if self.is_paused {
            (self.is_paused, self.is_overruled) = (false, true);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognizes_games() {
        let programs = ["Game.exe".to_string(), "supertux2".to_string()];
        let is_game = |arguments: &[&str]| is_game((arguments.join("\0") + "\0").as_bytes(), &programs);
        let steam = "/home/me/.local/share/Steam/ubuntu12_32/reaper";
        assert!(is_game(&[steam, "SteamLaunch", "AppId=570", "--", "/games/dota"]));
        assert!(is_game(&["Z:\\games\\game.exe", "-windowed"]));
        assert!(is_game(&["/usr/bin/supertux2"]));
        for other in [&["/usr/bin/steam"][..], &["grep", "SteamLaunch AppId=570"], &["vim", "supertux2"], &["supertux2-editor"], &[""]] {
            assert!(!is_game(other), "{other:?}");
        }

        let dir = tempfile::tempdir().unwrap();
        for (name, command) in [("1", "init"), ("self", "supertux2"), ("22", "bash")] {
            std::fs::create_dir(dir.path().join(name)).unwrap();
            std::fs::write(dir.path().join(name).join("cmdline"), command).unwrap();
        }
        std::fs::create_dir(dir.path().join("23")).unwrap();
        assert!(!is_game_running(dir.path(), &programs));
        std::fs::write(dir.path().join("22/cmdline"), "supertux2\0").unwrap();
        assert!(is_game_running(dir.path(), &programs));
    }

    #[test]
    fn recognizes_an_unlocked_screen() {
        assert!(is_unlocked("Active=yes\nLockedHint=no\n"));
        for text in ["Active=yes\nLockedHint=yes", "Active=no\nLockedHint=no", "Active=yes", ""] {
            assert!(!is_unlocked(text), "{text}");
        }
    }

    #[test]
    fn settings_are_checked() {
        let check = |programs: &[&str]| AutoPause { mode: Mode::Games, programs: programs.iter().map(|p| p.to_string()).collect() }.checked();
        let names = check(&[" /opt/a/game ", "", "C:\\x\\B.exe", "b.EXE", "/"]).unwrap().programs;
        assert_eq!(names, ["game", "B.exe"]);
        assert!(check(&["x".repeat(101).as_str()]).is_err());
        let many: Vec<_> = (0..51).map(|n| n.to_string()).collect();
        assert!(check(&many.iter().map(String::as_str).collect::<Vec<_>>()).is_err());
    }

    #[test]
    fn a_short_break_does_not_end_the_pause() {
        let start = Instant::now();
        let at = |seconds| start + Duration::from_secs(seconds);
        let mut watcher = Watcher::default();
        assert!(!watcher.update(false, at(0)));
        assert!(watcher.update(true, at(5)));
        assert!(watcher.update(false, at(100)));
        assert!(watcher.update(true, at(105)));
        assert!(watcher.update(false, at(224)));
        assert!(!watcher.update(false, at(225)));
        // Overruled until the game ends, but not for the next one
        assert!(watcher.update(true, at(300)));
        watcher.overrule();
        assert!(!watcher.update(true, at(305)));
        assert!(!watcher.update(false, at(310)));
        assert!(watcher.update(true, at(315)));
        // Also during the short time after it
        assert!(watcher.update(false, at(320)));
        watcher.overrule();
        assert!(!watcher.update(false, at(325)));
        assert!(watcher.update(true, at(330)));
    }
}
