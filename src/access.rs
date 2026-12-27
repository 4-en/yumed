//! Lets this computer ask nodes for other programs. The web app creates the access, see docs/local-api.md.
//!
//! The relay says which nodes there are, but not which keys to trust: that comes from the user's browser,
//! encrypted with a secret that the relay does not know.

use crate::e2ee::{decode, encode, hash_public_key, seal_request, unix_now, write_private_file, ReplyOpener};
use crate::events::Events;
use crate::completions::{self, refuse, Refused};
use crate::engine::Place;
use crate::llama_manager::{LlamaManager, ReplyPart};
use crate::relay_client::note_request;
use aes_gcm::{aead::{Aead, Payload}, Aes256Gcm, KeyInit, Nonce};
use anyhow::{anyhow, bail, Context, Result};
use rand::RngCore;
use reqwest::{Client, RequestBuilder, Response, StatusCode};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::mpsc;
use tokio::task::AbortHandle;

/// The status that programs get if the server does not answer
const UNREACHABLE: u16 = 504;
const PREFIX: &str = "yu1_";
/// The relay takes 4,000,000 characters of base64
const MAX_REQUEST_BYTES: usize = 2_990_000;

/// What the command from the web app contains
#[derive(Deserialize)]
struct Command {
    id: String,
    key: String,
    secret: String,
    relay: String,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Access {
    id: String,
    /// For the relay
    key: String,
    /// Decrypts the list of trusted nodes
    secret: String,
    relay: String,
    /// Of that list. An older one is not accepted again.
    #[serde(default)]
    version: u64,
    /// What programs on this computer have to send
    pub local_key: String,
    /// The last list, for nodes on this computer while Yume cannot be reached
    #[serde(default)]
    known: Vec<KnownNode>,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
struct KnownNode {
    id: String,
    model: String,
    name: String,
}

#[derive(Deserialize)]
struct TrustedNode {
    /// Hash of its public key
    key: String,
    /// Whether it belongs to the user, as their browser knows it
    #[serde(default)]
    own: bool,
}

#[derive(Deserialize)]
struct ReportedNode {
    id: String,
    name: String,
    owner_username: String,
    is_online: bool,
    supports_api: bool,
    public_key: Option<String>,
}

#[derive(Deserialize)]
struct Reported {
    version: u64,
    encrypted_nodes: Option<String>,
    nodes: Vec<ReportedNode>,
}

/// A node that may be asked
#[derive(Debug, Clone)]
pub struct Node {
    pub id: String,
    /// What programs call it
    pub model: String,
    pub name: String,
    /// Or why it cannot be used now
    public_key: Result<String, String>,
}

impl Node {
    pub fn problem(&self) -> Option<&str> {
        self.public_key.as_ref().err().map(String::as_str)
    }
}

/// What the parts of a name have in common that all programs accept
fn slug(name: &str) -> String {
    let name: String = name.to_lowercase().chars().map(|c| if c.is_alphanumeric() || c == '.' { c } else { '-' }).collect();
    let name = name.split('-').filter(|part| !part.is_empty()).collect::<Vec<_>>().join("-");
    if name.is_empty() { "node".to_string() } else { name }
}

impl Access {
    fn path(work_dir: &Path) -> PathBuf {
        work_dir.join("api.json")
    }

    /// Reads what the web app shows. A new one keeps the key for programs, so that they need no change.
    pub fn from_command(text: &str, work_dir: &Path) -> Result<Self> {
        let invalid = || anyhow!("This is not a complete command from the web app. Copy it again.");
        let data = text.trim().strip_prefix(PREFIX).ok_or_else(invalid)?;
        let command: Command = serde_json::from_slice(&decode(data).map_err(|_| invalid())?).map_err(|_| invalid())?;
        if decode(&command.secret)?.len() != 32 {
            return Err(invalid());
        }
        let local_key = match Self::load(work_dir) {
            Ok(Some(known)) => known.local_key,
            _ => {
                let mut key = [0u8; 24];
                rand::thread_rng().fill_bytes(&mut key);
                format!("sk-yume-{}", encode(&key))
            }
        };
        let relay = command.relay.trim_end_matches('/').to_string();
        Ok(Self { id: command.id, key: command.key, secret: command.secret, relay, version: 0, local_key, known: Vec::new() })
    }

    pub fn load(work_dir: &Path) -> Result<Option<Self>> {
        match std::fs::read(Self::path(work_dir)) {
            Ok(data) => Ok(Some(serde_json::from_slice(&data).context("api.json is damaged. Set up the access again")?)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    pub fn save(&self, work_dir: &Path) -> Result<()> {
        Ok(write_private_file(&Self::path(work_dir), &serde_json::to_vec_pretty(self)?)?)
    }

    /// Whether there was one
    pub fn remove(work_dir: &Path) -> Result<bool> {
        match std::fs::remove_file(Self::path(work_dir)) {
            Ok(()) => Ok(true),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
            Err(e) => Err(e.into()),
        }
    }

    fn url(&self, path: &str) -> String {
        // "ws" becomes "http", and "wss" becomes "https"
        let base = self.relay.strip_prefix("ws").map_or(self.relay.clone(), |rest| format!("http{rest}"));
        format!("{base}/api/access/{path}")
    }

    async fn send(&self, request: RequestBuilder) -> Result<Response> {
        let client = concat!("api/", env!("CARGO_PKG_VERSION"));
        let response = request.bearer_auth(&self.key).header("X-Yume-Client", client).send().await;
        let response = response.map_err(|e| refuse(UNREACHABLE, format!("Yume could not be reached: {}", e.without_url())))?;
        let status = response.status();
        if status.is_success() {
            return Ok(response);
        }
        if status == StatusCode::UNAUTHORIZED {
            return Err(refuse(502, "This computer is no longer connected to Yume. Create a new command in the web app, under Nodes, Other programs"));
        }
        let answer: Value = response.json().await.unwrap_or_default();
        if !answer["detail"].is_string() && status.is_server_error() {
            // From something in front of the server, for example while it is updated
            return Err(refuse(UNREACHABLE, format!("Yume could not be reached: status {status}")));
        }
        let message = answer["detail"].as_str().map_or_else(|| format!("Yume answered with status {status}"), String::from);
        Err(refuse(if status == StatusCode::SERVICE_UNAVAILABLE { 503 } else { 502 }, message))
    }

    /// The nodes that the user's browser trusts. Remembers the version, so that the relay cannot go back.
    fn trusted(&self, reported: &Reported) -> Result<HashMap<String, TrustedNode>> {
        if reported.version < self.version {
            bail!("The server sent an old list of your nodes");
        }
        let Some(blob) = &reported.encrypted_nodes else { return Ok(HashMap::new()) };
        let invalid = || anyhow!("The list of your nodes could not be decrypted");
        let (iv, data) = blob.split_once('.').ok_or_else(invalid)?;
        let (iv, data) = (decode(iv)?, decode(data)?);
        let cipher = Aes256Gcm::new_from_slice(&decode(&self.secret)?)?;
        let aad = format!("yume/api-nodes/v1\0{}\0{}", self.id, reported.version);
        if iv.len() != 12 {
            return Err(invalid());
        }
        let plaintext = cipher.decrypt(Nonce::from_slice(&iv), Payload { msg: &data, aad: aad.as_bytes() });
        Ok(serde_json::from_slice(&plaintext.map_err(|_| invalid())?)?)
    }

    fn read(&self, reported: Reported) -> Result<Vec<Node>> {
        let trusted = self.trusted(&reported)?;
        let mut nodes: Vec<Node> = Vec::new();
        for node in reported.nodes {
            // The others show up once the user opened the web app
            let Some(known) = trusted.get(&node.id) else { continue };
            // Otherwise someone else's node could take the place of one's own, just by its name
            let mut model = match known.own {
                true => slug(&node.name),
                false => format!("{}/{}", slug(&node.owner_username), slug(&node.name)),
            };
            if nodes.iter().any(|n| n.model == model) {
                model = format!("{model}-{}", node.id.chars().take(8).collect::<String>());
            }
            let public_key = match node.public_key {
                _ if !node.is_online => Err("This node is offline".to_string()),
                Some(key) if hash_public_key(&key).is_ok_and(|hash| hash == known.key) => match node.supports_api {
                    true => Ok(key),
                    false => Err("This node needs a newer version of yumed".to_string()),
                },
                _ => Err("The key of this node has changed. Open the Nodes page of the web app, which checks it".to_string()),
            };
            nodes.push(Node { id: node.id, model, name: node.name, public_key });
        }
        Ok(nodes)
    }

    /// Whether the last list had this node, by what programs call it or its ID
    pub fn find_known(&self, model: &str) -> Option<&str> {
        self.known.iter().find(|n| n.model == model || n.id == model).map(|n| n.id.as_str())
    }

    /// The nodes that may be asked, as far as the server says within `patience`. If it does not answer, the last
    /// ones, of which only those on this computer can be used then.
    pub async fn nodes(&self, http: &Client, work_dir: &Path, patience: Duration) -> Result<Vec<Node>> {
        let request = http.get(self.url("nodes")).timeout(patience);
        let response = match self.send(request).await {
            Ok(response) => response,
            Err(e) => {
                let is_unreachable = e.downcast_ref::<Refused>().is_some_and(|r| r.status == UNREACHABLE);
                if !is_unreachable || self.known.is_empty() {
                    return Err(e);
                }
                let last = |n: &KnownNode| Node {
                    id: n.id.clone(), model: n.model.clone(), name: n.name.clone(), public_key: Err(e.to_string()),
                };
                return Ok(self.known.iter().map(last).collect());
            }
        };
        let reported: Reported = response.json().await.map_err(|_| refuse(502, "Yume sent something unexpected"))?;
        let version = reported.version;
        let nodes = self.read(reported).map_err(|e| refuse(502, e.to_string()))?;
        let known: Vec<_> =
            nodes.iter().map(|n| KnownNode { id: n.id.clone(), model: n.model.clone(), name: n.name.clone() }).collect();
        if version > self.version || known != self.known {
            // Unless the user set up another access meanwhile, or another request was faster
            let current = Self::load(work_dir)?.filter(|current| current.id == self.id && current.version <= version);
            if let Some(mut current) = current {
                (current.version, current.known) = (version, known);
                current.save(work_dir)?;
            }
        }
        Ok(nodes)
    }

    /// Sends a program's request to a node, encrypted.
    pub async fn ask(&self, http: &Client, node: &Node, completion: Value) -> Result<Reply> {
        let public_key = node.public_key.as_ref().map_err(|problem| refuse(503, problem.clone()))?;
        // Without messages, which nodes expect in every request
        let request = json!({ "messages": [], "completion": completion });
        if request.to_string().len() > MAX_REQUEST_BYTES {
            return Err(refuse(413, "The request is too large. All messages and pictures together can have about 3 MB"));
        }
        let (envelope, opener) = seal_request(&node.id, public_key, request, unix_now())?;
        note_request();
        let request = http.post(self.url("stream")).json(&json!({ "engine_id": node.id, "envelope": envelope }));
        Ok(Reply::Relayed { events: Events::new(self.send(request).await?), opener })
    }
}

/// The answer of a node, piece by piece. Dropping it stops the model.
pub enum Reply {
    Relayed { events: Events, opener: ReplyOpener },
    /// From a model on this computer. `None` is the end.
    Direct { pieces: mpsc::Receiver<Result<Option<Value>>>, _work: AbortOnDrop },
}

pub struct AbortOnDrop(AbortHandle);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}

impl Reply {
    /// Asks a model on this computer without the relay. It takes its turn like any other request.
    pub fn direct(manager: Arc<LlamaManager>, place: Place, completion: Value) -> Self {
        note_request();
        let (sender, pieces) = mpsc::channel(256);
        let work = tokio::spawn(async move {
            let answer = async {
                let _turn = place.turn().await?;
                completions::stream(&manager, &completion, |part| async {
                    if let ReplyPart::Chunk(chunk) = part {
                        sender.send(Ok(Some(chunk))).await.map_err(|_| anyhow!("Nobody waits for this anymore"))?;
                    }
                    Ok(())
                })
                .await
            };
            let end = match answer.await {
                Ok(_) => Ok(None),
                Err(e) if e.is::<Refused>() => Err(e),
                Err(e) => Err(place.explain(e)),
            };
            let _ = sender.send(end).await;
        });
        Self::Direct { pieces, _work: AbortOnDrop(work.abort_handle()) }
    }

    /// The next pieces, or nothing at the end. Nothing is lost if this is dropped while it waits.
    pub async fn next(&mut self) -> Result<Option<Vec<Value>>> {
        let (events, opener) = match self {
            Self::Relayed { events, opener } => (events, opener),
            Self::Direct { pieces, .. } => {
                note_request();
                return match pieces.recv().await {
                    Some(piece) => Ok(piece?.map(|chunk| vec![chunk])),
                    None => Err(anyhow!("The answer was cut off before it was complete")),
                };
            }
        };
        while let Some(event) = events.next().await? {
            note_request();
            match event["type"].as_str() {
                Some("system_error") => {
                    let message = event["error"].as_str().unwrap_or("unknown error");
                    return Err(refuse(502, format!("Message from the server: {message}")));
                }
                // Only the node can say that the answer is complete
                Some("chunk") => {
                    let mut part = opener.open(&event)?;
                    if let Some(message) = part["error"].as_str() {
                        let status = part["status"].as_u64().filter(|s| (400..600).contains(s)).unwrap_or(502);
                        return Err(refuse(status as u16, message));
                    }
                    if part["done"] == true {
                        return Ok(None);
                    }
                    if let Value::Array(chunks) = part["chunks"].take() {
                        return Ok(Some(chunks));
                    }
                }
                _ => {}
            }
        }
        Err(anyhow!("The answer was cut off before it was complete"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::e2ee::NodeIdentity;

    fn access() -> Access {
        Access {
            id: "access-1".into(), key: "yk_x".into(), secret: encode(&[7; 32]), relay: "wss://api.example".into(),
            version: 2, local_key: "sk".into(), known: Vec::new(),
        }
    }

    fn encrypted(access: &Access, version: u64, nodes: Value) -> String {
        let cipher = Aes256Gcm::new_from_slice(&decode(&access.secret).unwrap()).unwrap();
        let aad = format!("yume/api-nodes/v1\0{}\0{version}", access.id);
        let data = cipher.encrypt(Nonce::from_slice(&[1; 12]), Payload { msg: nodes.to_string().as_bytes(), aad: aad.as_bytes() });
        format!("{}.{}", encode(&[1; 12]), encode(&data.unwrap()))
    }

    fn node(id: &str, name: &str, key: &str) -> Value {
        json!({ "id": id, "name": name, "owner_username": "Bob", "is_online": true, "supports_api": true,
                "public_key": key })
    }

    fn read(access: &Access, version: u64, blob: &str, nodes: Value) -> Result<Vec<Node>> {
        access.read(serde_json::from_value(json!({ "version": version, "encrypted_nodes": blob, "nodes": nodes })).unwrap())
    }

    #[test]
    fn trusts_only_what_the_browser_confirmed() {
        let access = access();
        let key = NodeIdentity::from_private_key(&[5; 32], "a").unwrap().public_key();
        let other = NodeIdentity::from_private_key(&[6; 32], "a").unwrap().public_key();
        let hash = hash_public_key(&key).unwrap();
        let blob = encrypted(&access, 2, json!({
            "a": { "key": hash, "own": true }, "aaaaaaaa-b": { "key": hash, "own": true }, "c": { "key": hash }, "d": { "key": hash, "own": true },
        }));
        let nodes = read(&access, 2, &blob, json!([
            node("a", "My Gemma 3 (12B)", &key), node("aaaaaaaa-b", "my gemma 3 12b", &key), node("c", "My Gemma 3 (12B)", &key),
            node("d", "Changed", &other), node("unknown", "Unknown", &key),
        ])).unwrap();
        let models: Vec<_> = nodes.iter().map(|n| (n.model.as_str(), n.problem().is_none())).collect();
        // A node of someone else never takes the name of an own one
        assert_eq!(models, [("my-gemma-3-12b", true), ("my-gemma-3-12b-aaaaaaaa", true), ("bob/my-gemma-3-12b", true), ("changed", false)]);
        assert!(nodes[3].problem().unwrap().contains("key of this node has changed"));

        // The relay can neither go back, nor use another list, nor make one up
        assert!(read(&access, 1, &encrypted(&access, 1, json!({})), json!([])).is_err());
        assert!(read(&access, 3, &blob, json!([])).is_err());
        let mut stranger = access.clone();
        stranger.secret = encode(&[8; 32]);
        assert!(read(&access, 2, &encrypted(&stranger, 2, json!({})), json!([])).is_err());
        for damaged in ["", ".", "eA.eA", "x"] {
            assert!(read(&access, 2, damaged, json!([])).is_err());
        }
    }

    #[test]
    fn keeps_the_local_key() {
        let dir = tempfile::tempdir().unwrap();
        let command = |id: &str| {
            let data = json!({ "id": id, "key": "yk_x", "secret": encode(&[7; 32]), "relay": "ws://localhost:1/" });
            format!("{PREFIX}{}", encode(data.to_string().as_bytes()))
        };
        assert!(Access::load(dir.path()).unwrap().is_none());
        let first = Access::from_command(&command("1"), dir.path()).unwrap();
        assert_eq!(first.url("nodes"), "http://localhost:1/api/access/nodes");
        assert_eq!(access().url("nodes"), "https://api.example/api/access/nodes");
        first.save(dir.path()).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(std::fs::metadata(Access::path(dir.path())).unwrap().permissions().mode() & 0o777, 0o600);
        }
        assert_eq!(Access::from_command(&command("2"), dir.path()).unwrap().local_key, first.local_key);
        assert!(first.local_key.len() > 30);
        assert!(Access::remove(dir.path()).unwrap() && !Access::remove(dir.path()).unwrap());
        for wrong in ["", "ym1_abc", "yu1_", "yu1_e30", "off"] {
            assert!(Access::from_command(wrong, dir.path()).is_err(), "{wrong}");
        }
    }
}
