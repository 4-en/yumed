//! Keeps encrypted files for the owner of a storage node.
//!
//! This part is deliberately simple: it stores chunks of bytes under random-looking names, and one small
//! "head" that says where the user's index is. The apps encrypt everything before it gets here, so file
//! names, folders and exact sizes are unknown to this computer. Because chunks never change and do not
//! say where they belong, they could later be spread or copied over several nodes. See docs/storage.md.

use crate::hardware::free_disk_bytes;
use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub const NODE_TYPE: &str = "storage";
pub const GB: u64 = 1024 * 1024 * 1024;
/// The apps use at most 512 KiB, plus what the encryption adds
const MAX_CHUNK: usize = 1024 * 1024;
const MAX_HEAD: usize = 16 * 1024;
/// Never filled up, because a full disk breaks other programs
const KEEP_FREE: u64 = 2 * GB;
const LIST_PAGE: usize = 10_000;

/// What the user chose for a storage node. Known only to this computer.
#[derive(Serialize, Deserialize, Debug, Clone, Default, PartialEq, Eq)]
pub struct StorageOptions {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dir: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit_gb: Option<u64>,
}

/// Leaves much of the disk free. The owner can choose more.
pub fn suggested_limit_gb(free: u64) -> u64 {
    (free / 2 / GB).clamp(1, 50)
}

#[derive(Deserialize, Debug)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum Operation {
    Stat,
    Put { id: String },
    Get { id: String },
    Delete { ids: Vec<String> },
    /// The names of chunks that are at least this many seconds old, in order
    List { min_age: u64, after: Option<String> },
    GetHead,
    /// Only works if `version` follows the current one, so that two devices cannot overwrite each other
    PutHead { version: u64 },
}

pub struct Storage {
    root: PathBuf,
    limit: AtomicU64,
    /// Held during every change
    state: Mutex<State>,
}

struct State {
    used: u64,
    free: Option<(Instant, u64)>,
}

/// An answer that the app can react to, as opposed to a failure of the disk.
fn refusal(code: &str, message: &str) -> Value {
    json!({ "error": code, "message": message })
}

fn is_valid_id(id: &str) -> bool {
    id.len() == 32 && id.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

impl Storage {
    /// `is_new` is false if this storage was used before. If its folder is gone then, the drive is probably
    /// not connected, and an empty storage in its place would look like all files were lost.
    pub fn open(dir: &Path, node_id: &str, limit: u64, is_new: bool) -> Result<Self> {
        let root = dir.join(node_id);
        let chunks = root.join("chunks");
        if is_new {
            std::fs::create_dir_all(&chunks).with_context(|| format!("Could not create {}", chunks.display()))?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o700))?;
            }
        } else if !chunks.is_dir() {
            bail!("The storage folder {} is missing. Is its drive connected?", root.display());
        }

        let mut used = 0;
        for shard in std::fs::read_dir(&chunks)? {
            let shard = shard?.path();
            if !shard.is_dir() {
                continue;
            }
            for file in std::fs::read_dir(&shard)? {
                let file = file?;
                if file.file_name().to_str().is_some_and(is_valid_id) {
                    used += file.metadata()?.len();
                } else {
                    // Left over from a write that was interrupted
                    let _ = std::fs::remove_file(file.path());
                }
            }
        }
        Ok(Self { root, limit: AtomicU64::new(limit), state: Mutex::new(State { used, free: None }) })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn set_limit(&self, limit: u64) {
        self.limit.store(limit, Ordering::SeqCst);
    }

    /// Runs an operation without blocking other requests. Returns the answer and its data.
    pub async fn run(self: &Arc<Self>, operation: Operation, data: Vec<u8>) -> (Value, Vec<u8>) {
        let storage = Arc::clone(self);
        let result = tokio::task::spawn_blocking(move || storage.run_blocking(operation, &data)).await;
        match result.map_err(|e| anyhow!(e)).and_then(|r| r) {
            Ok(answer) => answer,
            Err(e) => {
                tracing::error!("Storage failed: {e:#}");
                (refusal("failed", "The storage node could not read or write its disk."), Vec::new())
            }
        }
    }

    pub fn run_blocking(&self, operation: Operation, data: &[u8]) -> Result<(Value, Vec<u8>)> {
        let answer = match operation {
            Operation::Stat => self.stat(),
            Operation::Put { id } => self.put(&id, data)?,
            Operation::Get { id } => return self.get(&id),
            Operation::Delete { ids } => self.delete(&ids)?,
            Operation::List { min_age, after } => self.list(Duration::from_secs(min_age), after.as_deref())?,
            Operation::GetHead => {
                let (version, head) = self.head()?;
                return Ok((json!({ "version": version }), head));
            }
            Operation::PutHead { version } => self.put_head(version, data)?,
        };
        Ok((answer, Vec::new()))
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn chunk_path(&self, id: &str) -> PathBuf {
        self.root.join("chunks").join(&id[..2]).join(id)
    }

    /// How many more bytes fit, by the limit and by the disk.
    fn available(&self, state: &mut State) -> u64 {
        // Asking the system is slow
        let free = match state.free {
            Some((at, free)) if at.elapsed() < Duration::from_secs(10) => free,
            _ => {
                let free = free_disk_bytes(&self.root).unwrap_or(u64::MAX);
                state.free = Some((Instant::now(), free));
                free
            }
        };
        let by_limit = self.limit.load(Ordering::SeqCst).saturating_sub(state.used);
        by_limit.min(free.saturating_sub(KEEP_FREE))
    }

    fn stat(&self) -> Value {
        let mut state = self.lock();
        let available = self.available(&mut state);
        json!({ "used": state.used, "available": available })
    }

    fn put(&self, id: &str, data: &[u8]) -> Result<Value> {
        if !is_valid_id(id) || data.is_empty() || data.len() > MAX_CHUNK {
            return Ok(refusal("invalid", "The storage node does not accept this data."));
        }
        let path = self.chunk_path(id);
        let mut state = self.lock();
        if path.exists() {
            // Sent again because the first answer was lost
            let same = std::fs::read(&path)? == data;
            return Ok(if same { json!({}) } else { refusal("exists", "This name is already in use.") });
        }
        let size = data.len() as u64;
        if self.available(&mut state) < size {
            return Ok(refusal("full", "The storage node is full."));
        }
        let shard = path.parent().context("no parent")?;
        // Not create_dir_all: if the drive is gone, nothing must be written in its place
        match std::fs::create_dir(shard) {
            Err(e) if e.kind() != std::io::ErrorKind::AlreadyExists => return Err(e.into()),
            _ => {}
        }
        write_safely(&path, data)?;
        state.used += size;
        if let Some((_, free)) = &mut state.free {
            *free = free.saturating_sub(size);
        }
        Ok(json!({}))
    }

    fn get(&self, id: &str) -> Result<(Value, Vec<u8>)> {
        if !is_valid_id(id) {
            return Ok((refusal("invalid", "This is not a valid name."), Vec::new()));
        }
        match std::fs::read(self.chunk_path(id)) {
            Ok(data) => Ok((json!({}), data)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                Ok((refusal("missing", "The storage node does not have this part of the file."), Vec::new()))
            }
            Err(e) => Err(e.into()),
        }
    }

    fn delete(&self, ids: &[String]) -> Result<Value> {
        let mut state = self.lock();
        let mut freed = 0;
        for id in ids.iter().filter(|id| is_valid_id(id)) {
            let path = self.chunk_path(id);
            let Ok(info) = path.metadata() else { continue };
            std::fs::remove_file(&path)?;
            freed += info.len();
            state.used = state.used.saturating_sub(info.len());
        }
        state.free = None;
        Ok(json!({ "freed": freed }))
    }

    fn list(&self, min_age: Duration, after: Option<&str>) -> Result<Value> {
        let after = after.unwrap_or("");
        let names = |dir: &Path| -> Result<Vec<String>> {
            let mut names = Vec::new();
            for entry in std::fs::read_dir(dir)? {
                names.extend(entry?.file_name().into_string().ok());
            }
            names.sort();
            Ok(names)
        };
        let mut ids: Vec<String> = Vec::new();
        for shard in names(&self.root.join("chunks"))? {
            if shard.len() != 2 || after.get(..2).is_some_and(|first| shard.as_str() < first) {
                continue;
            }
            let dir = self.root.join("chunks").join(&shard);
            for id in names(&dir)?.into_iter().filter(|id| is_valid_id(id) && id.as_str() > after) {
                let modified = dir.join(&id).metadata().and_then(|m| m.modified());
                let is_old = modified.is_ok_and(|m| m.elapsed().is_ok_and(|age| age >= min_age));
                if is_old {
                    ids.push(id);
                }
                if ids.len() == LIST_PAGE {
                    return Ok(json!({ "ids": ids, "more": true }));
                }
            }
        }
        Ok(json!({ "ids": ids, "more": false }))
    }

    /// The version and the content. Version 0 means that nothing was stored yet.
    fn head(&self) -> Result<(u64, Vec<u8>)> {
        match std::fs::read(self.root.join("head")) {
            Ok(content) if content.len() >= 8 => {
                let (version, head) = content.split_at(8);
                Ok((u64::from_be_bytes(version.try_into()?), head.to_vec()))
            }
            Ok(_) => bail!("The head file is damaged"),
            // Only if the storage itself is still there
            Err(e) if e.kind() == std::io::ErrorKind::NotFound && self.root.join("chunks").is_dir() => {
                Ok((0, Vec::new()))
            }
            Err(e) => Err(e.into()),
        }
    }

    fn put_head(&self, version: u64, data: &[u8]) -> Result<Value> {
        if data.is_empty() || data.len() > MAX_HEAD {
            return Ok(refusal("invalid", "The storage node does not accept this data."));
        }
        let _state = self.lock();
        let (current, _) = self.head()?;
        if current.checked_add(1) != Some(version) {
            return Ok(refusal("conflict", "The files were changed on another device."));
        }
        write_safely(&self.root.join("head"), &[&version.to_be_bytes(), data].concat())?;
        Ok(json!({}))
    }
}

/// After a power cut, the file is either complete or the way it was before.
fn write_safely(path: &Path, data: &[u8]) -> Result<()> {
    let temporary = path.with_extension("tmp");
    let write = || -> std::io::Result<()> {
        let mut file = std::fs::File::create(&temporary)?;
        file.write_all(data)?;
        file.sync_all()?;
        std::fs::rename(&temporary, path)?;
        #[cfg(unix)]
        if let Some(dir) = path.parent() {
            std::fs::File::open(dir)?.sync_all()?;
        }
        Ok(())
    };
    write().map_err(|e| {
        let _ = std::fs::remove_file(&temporary);
        anyhow!(e).context(format!("Could not write {}", path.display()))
    })
}
