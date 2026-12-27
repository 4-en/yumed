//! End-to-end encryption between the browser and this node. The README describes the protocol.
//!
//! Requests use HPKE (RFC 9180) to the node's long-term key. Replies use a key derived from the
//! same HPKE context plus a fresh random nonce, as in Oblivious HTTP (RFC 9458). The web app
//! has its own implementation; testdata/e2ee-v1.json is checked by both.

use crate::sd_manager::{Image, Options, Progress};
use crate::storage::Operation;
use crate::tools::ToolUse;
use aes_gcm::{aead::Aead as _, Aes256Gcm, KeyInit, Nonce};
use anyhow::{anyhow, bail, Context, Result};
use base64::prelude::*;
use hkdf::Hkdf;
use hmac::{Hmac, Mac};
use hpke::{
    aead::AesGcm256, kdf::HkdfSha256, kem::DhP256HkdfSha256, setup_receiver, setup_sender, Deserializable,
    Kem as KemTrait, OpModeR, OpModeS, Serializable,
};
use rand::RngCore;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

type Kem = DhP256HkdfSha256;
type PrivateKey = <Kem as KemTrait>::PrivateKey;

pub const PROTOCOL_VERSION: u8 = 1;
/// How far a browser's clock may be off, in seconds.
pub const MAX_CLOCK_SKEW: i64 = 10 * 60;
/// Replies are padded to a multiple of this, because token lengths can reveal the text.
const REPLY_PADDING: usize = 256;
/// Pieces of an image are padded to a multiple of this.
const IMAGE_PADDING: usize = 64 * 1024;
/// Small enough that replies on the same connection don't have to wait long
const IMAGE_PIECE: usize = 190_000;
/// Requests are padded to a multiple of this.
const REQUEST_PADDING: usize = 1024;
const MAX_REMEMBERED_REQUESTS: usize = 100_000;

pub fn encode(bytes: &[u8]) -> String {
    BASE64_URL_SAFE_NO_PAD.encode(bytes)
}

pub fn decode(text: &str) -> Result<Vec<u8>> {
    BASE64_URL_SAFE_NO_PAD
        .decode(text)
        .map_err(|_| anyhow!("Invalid base64url data"))
}

pub fn unix_now() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs() as i64)
}

/// Writes a file that only the current user can read.
pub fn write_private_file(path: &Path, contents: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
        options.mode(0o600);
        // `mode` only applies to new files, so tighten one that already exists first
        if path.exists() {
            std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))?;
        }
    }
    let mut file = options.open(path)?;
    file.write_all(contents)?;
    file.sync_all()
}

/// Checks that a pairing secret from a connect string has the expected form.
pub fn parse_pairing_secret(secret: &str) -> Result<Vec<u8>> {
    let bytes = decode(secret)?;
    if bytes.len() != 32 {
        bail!("Invalid pairing secret");
    }
    Ok(bytes)
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct Envelope {
    pub v: u8,
    /// Short ID of the node key it was encrypted to, for a clear error after a key change
    pub kid: String,
    pub enc: String,
    pub ct: String,
}

#[derive(Deserialize)]
pub struct RequestBody {
    ts: i64,
    pub messages: Vec<Value>,
    /// Names of the tools that the model may use
    #[serde(default)]
    pub tools: Vec<String>,
    /// Details about them, see `tools::definitions`
    #[serde(default)]
    pub tool_options: Value,
    /// Asks for an image instead of a reply, see `ImageRequest`
    #[serde(default)]
    pub image: Option<Value>,
    /// Asks for a video, see `VideoRequest`
    #[serde(default)]
    pub video: Option<Value>,
    /// Asks what an image or video node can do, see `Options`
    #[serde(default)]
    pub image_options: bool,
    /// A random ID for an image or video, see `jobs`. Without one of them, it asks for the job with this ID.
    #[serde(default)]
    pub job: Option<String>,
    /// Stops the job, or forgets its result
    #[serde(default)]
    pub forget: bool,
    /// The request of another program instead of the messages, see `completions`
    #[serde(default)]
    pub completion: Option<Value>,
}

#[derive(Deserialize)]
struct StorageHeader {
    ts: i64,
    access: String,
    #[serde(flatten)]
    operation: Operation,
}

/// Puts data behind a JSON header: base64 inside of JSON would make it a third larger. Chunks have only a
/// few sizes, so only the header needs padding.
fn frame(header: &Value, data: &[u8]) -> Vec<u8> {
    let mut header = header.to_string().into_bytes();
    header.resize((header.len() + 4).next_multiple_of(REPLY_PADDING) - 4, b' ');
    [&(header.len() as u32).to_be_bytes(), header.as_slice(), data].concat()
}

fn unframe(plaintext: &[u8]) -> Result<(&[u8], &[u8])> {
    let malformed = || anyhow!("Malformed encrypted request");
    let (length, rest) = plaintext.split_first_chunk::<4>().ok_or_else(malformed)?;
    rest.split_at_checked(u32::from_be_bytes(*length) as usize).ok_or_else(malformed)
}

/// A node's long-term key pair.
pub struct NodeIdentity {
    node_id: String,
    private_key: PrivateKey,
    public_key: Vec<u8>,
    /// Hashes of recently accepted requests and when they were made
    seen: Mutex<HashMap<[u8; 32], i64>>,
}

impl NodeIdentity {
    pub fn load_or_create(node_dir: &Path, node_id: &str) -> Result<Self> {
        let path = node_dir.join("identity.key");
        if path.exists() {
            let text = std::fs::read_to_string(&path)
                .with_context(|| format!("Could not read node key {}", path.display()))?;
            // Never replace an unreadable key silently: that would look like an attack to browsers
            return Self::from_private_key(&decode(text.trim())?, node_id)
                .with_context(|| format!("Node key {} is damaged", path.display()));
        }
        let (private_key, _) = Kem::gen_keypair();
        write_private_file(&path, encode(&private_key.to_bytes()).as_bytes())?;
        Self::from_private_key(&private_key.to_bytes(), node_id)
    }

    pub fn from_private_key(bytes: &[u8], node_id: &str) -> Result<Self> {
        let private_key =
            PrivateKey::from_bytes(bytes).map_err(|e| anyhow!("Invalid private key: {e}"))?;
        let public_key = Kem::sk_to_pk(&private_key).to_bytes().to_vec();
        Ok(Self {
            node_id: node_id.to_string(),
            private_key,
            public_key,
            seen: Mutex::new(HashMap::new()),
        })
    }

    pub fn public_key(&self) -> String {
        encode(&self.public_key)
    }

    fn key_id(&self) -> String {
        encode(&Sha256::digest(&self.public_key)[..8])
    }

    /// For comparing by eye with the one shown in the web app.
    pub fn fingerprint(&self) -> String {
        let hex = hex::encode(&Sha256::digest(&self.public_key)[..16]);
        let groups: Vec<&str> = (0..hex.len()).step_by(4).map(|i| &hex[i..i + 4]).collect();
        groups.join(" ")
    }

    /// Proves to the browser that created `pairing_secret` that this key belongs to its node.
    pub fn pairing_proof(&self, pairing_secret: &str) -> Result<String> {
        let mut mac = <Hmac<Sha256> as Mac>::new_from_slice(&parse_pairing_secret(pairing_secret)?)?;
        mac.update(b"yume/e2ee/v1 node-key\0");
        mac.update(self.node_id.as_bytes());
        mac.update(b"\0");
        mac.update(&self.public_key);
        Ok(encode(&mac.finalize().into_bytes()))
    }

    /// The message a node introduces itself with after connecting to the relay.
    pub fn hello(&self, pairing_secret: Option<&str>) -> Value {
        json!({
            "type": "hello",
            "v": PROTOCOL_VERSION,
            "public_key": self.public_key(),
            "key_proof": pairing_secret.and_then(|s| self.pairing_proof(s).ok()),
        })
    }

    /// Decrypts a request. Returns its content and what is needed to encrypt the reply.
    pub fn open_request(&self, envelope: &Envelope, now: i64) -> Result<(RequestBody, ReplySealer)> {
        let mut nonce = [0u8; 32];
        rand::thread_rng().fill_bytes(&mut nonce);
        self.open_request_with_nonce(envelope, now, nonce)
    }

    /// Decrypts a request to a storage node: the operation and its data. Unlike a chat, it can destroy
    /// something, so it must prove that it comes from someone who knows the pairing secret. Otherwise the
    /// relay, which knows the public key, could make up requests of its own.
    pub fn open_storage_request(
        &self,
        envelope: &Envelope,
        now: i64,
        pairing_secret: Option<&str>,
    ) -> Result<(Operation, Vec<u8>, ReplySealer)> {
        let mut nonce = [0u8; 32];
        rand::thread_rng().fill_bytes(&mut nonce);
        let secret = pairing_secret
            .ok_or_else(|| anyhow!("This storage node is not paired. Start it with the command on its node page."))?;
        let ((header, data), sealer) = self.open(envelope, "yume/storage/v1", now, nonce, |plaintext| {
            let (header, data) = unframe(plaintext)?;
            let header: StorageHeader = serde_json::from_slice(header).context("Malformed encrypted request")?;
            Ok((header.ts, (header, data.to_vec())))
        })?;
        let mut mac = <Hmac<Sha256> as Mac>::new_from_slice(&parse_pairing_secret(secret)?)?;
        mac.update(b"yume/storage/v1 access\0");
        mac.update(self.node_id.as_bytes());
        mac.verify_slice(&decode(&header.access)?)
            .map_err(|_| anyhow!("Only the owner can use this storage node."))?;
        Ok((header.operation, data, sealer))
    }

    /// Only for test vectors. Reusing a nonce for the same request breaks the encryption.
    #[doc(hidden)]
    pub fn open_request_with_nonce(
        &self,
        envelope: &Envelope,
        now: i64,
        reply_nonce: [u8; 32],
    ) -> Result<(RequestBody, ReplySealer)> {
        self.open(envelope, "yume/e2ee/v1", now, reply_nonce, |plaintext| {
            let body: RequestBody = serde_json::from_slice(plaintext).context("Malformed encrypted request")?;
            Ok((body.ts, body))
        })
    }

    /// `protocol` keeps different kinds of requests apart. `parse` returns when the request was made and
    /// its content.
    fn open<T>(
        &self,
        envelope: &Envelope,
        protocol: &str,
        now: i64,
        reply_nonce: [u8; 32],
        parse: impl Fn(&[u8]) -> Result<(i64, T)>,
    ) -> Result<(T, ReplySealer)> {
        if envelope.v != PROTOCOL_VERSION {
            bail!("Unsupported encryption version. Please update yumed and reload the web app.");
        }
        if envelope.kid != self.key_id() {
            bail!("The request was encrypted for a different node key. Please reload the web app.");
        }

        let enc = decode(&envelope.enc)?;
        let encapped_key = <Kem as KemTrait>::EncappedKey::from_bytes(&enc)
            .map_err(|_| anyhow!("Invalid encrypted request"))?;
        let info = format!("{protocol} request\0{}", self.node_id);

        let mut context = setup_receiver::<AesGcm256, HkdfSha256, Kem>(
            &OpModeR::Base,
            &self.private_key,
            &encapped_key,
            info.as_bytes(),
        )
        .map_err(|_| anyhow!("Could not decrypt the request"))?;
        let plaintext = context
            .open(&decode(&envelope.ct)?, b"")
            .map_err(|_| anyhow!("Could not decrypt the request"))?;
        let (ts, body) = parse(&plaintext)?;
        self.reject_replay(&enc, ts, now)?;

        let mut secret = [0u8; 32];
        context
            .export(format!("{protocol} reply").as_bytes(), &mut secret)
            .map_err(|_| anyhow!("Could not derive the reply key"))?;
        Ok((body, ReplySealer::new(&secret, &enc, reply_nonce)?))
    }

    fn reject_replay(&self, enc: &[u8], ts: i64, now: i64) -> Result<()> {
        if ts.abs_diff(now) > MAX_CLOCK_SKEW as u64 {
            bail!("The request is too old, or a clock is wrong. Check the time on this device and on the node.");
        }
        let mut seen = self.seen.lock().unwrap_or_else(|e| e.into_inner());
        seen.retain(|_, seen_ts| seen_ts.abs_diff(now) <= MAX_CLOCK_SKEW as u64);
        if seen.len() >= MAX_REMEMBERED_REQUESTS {
            bail!("Too many requests. Please try again later.");
        }
        if seen.insert(Sha256::digest(enc).into(), ts).is_some() {
            bail!("This request was already processed.");
        }
        Ok(())
    }
}

fn reply_key(secret: &[u8; 32], enc: &[u8], reply_nonce: &[u8]) -> Result<(Aes256Gcm, [u8; 12])> {
    let salt = [enc, reply_nonce].concat();
    let hkdf = Hkdf::<Sha256>::new(Some(&salt), secret);
    let (mut key, mut base_nonce) = ([0u8; 32], [0u8; 12]);
    hkdf.expand(b"key", &mut key).map_err(|e| anyhow!("{e}"))?;
    hkdf.expand(b"nonce", &mut base_nonce).map_err(|e| anyhow!("{e}"))?;
    Ok((Aes256Gcm::new_from_slice(&key)?, base_nonce))
}

fn nonce_at(mut nonce: [u8; 12], counter: u64) -> [u8; 12] {
    for (byte, count) in nonce[4..].iter_mut().zip(counter.to_be_bytes()) {
        *byte ^= count;
    }
    nonce
}

/// What the web app remembers about a trusted key.
pub fn hash_public_key(public_key: &str) -> Result<String> {
    Ok(encode(&Sha256::digest(decode(public_key)?)))
}

/// Encrypts a request to a node, like the web app. The caller must have checked that this is the node's key.
pub fn seal_request(node_id: &str, public_key: &str, mut request: Value, now: i64) -> Result<(Envelope, ReplyOpener)> {
    let raw_key = decode(public_key)?;
    let key = <Kem as KemTrait>::PublicKey::from_bytes(&raw_key).map_err(|e| anyhow!("Invalid node key: {e}"))?;
    let info = format!("yume/e2ee/v1 request\0{node_id}");
    let failed = |_| anyhow!("Could not encrypt the request");
    let (enc, mut context) = setup_sender::<AesGcm256, HkdfSha256, Kem>(&OpModeS::Base, &key, info.as_bytes())
        .map_err(failed)?;
    request["ts"] = json!(now);
    let mut plaintext = request.to_string().into_bytes();
    plaintext.resize(plaintext.len().next_multiple_of(REQUEST_PADDING), b' ');
    let ct = context.seal(&plaintext, b"").map_err(failed)?;
    let mut secret = [0u8; 32];
    context.export(b"yume/e2ee/v1 reply", &mut secret).map_err(failed)?;
    let enc = enc.to_bytes().to_vec();
    let kid = encode(&Sha256::digest(&raw_key)[..8]);
    let envelope = Envelope { v: PROTOCOL_VERSION, kid, enc: encode(&enc), ct: encode(&ct) };
    Ok((envelope, ReplyOpener { secret, enc, key: None, counter: 0 }))
}

/// Decrypts the parts of one reply. Any missing, reordered or altered part makes it fail.
pub struct ReplyOpener {
    secret: [u8; 32],
    enc: Vec<u8>,
    /// Known once the first part arrived
    key: Option<(Aes256Gcm, [u8; 12])>,
    counter: u64,
}

impl ReplyOpener {
    /// `chunk` is a message from the relay.
    pub fn open(&mut self, chunk: &Value) -> Result<Value> {
        let altered = || anyhow!("Part of the reply was altered or lost on the way.");
        if self.key.is_none() {
            let nonce = decode(chunk["nonce"].as_str().ok_or_else(altered)?)?;
            self.key = Some(reply_key(&self.secret, &self.enc, &nonce)?);
        }
        let (cipher, base_nonce) = self.key.as_ref().ok_or_else(altered)?;
        let ct = decode(chunk["ct"].as_str().ok_or_else(altered)?)?;
        let nonce = nonce_at(*base_nonce, self.counter);
        let plaintext = cipher.decrypt(Nonce::from_slice(&nonce), ct.as_slice()).map_err(|_| altered())?;
        self.counter += 1;
        serde_json::from_slice(&plaintext).map_err(|_| altered())
    }
}

/// Encrypts the parts of one reply, in order.
pub struct ReplySealer {
    cipher: Aes256Gcm,
    base_nonce: [u8; 12],
    reply_nonce: [u8; 32],
    counter: u64,
}

impl ReplySealer {
    fn new(secret: &[u8; 32], enc: &[u8], reply_nonce: [u8; 32]) -> Result<Self> {
        let (cipher, base_nonce) = reply_key(secret, enc, &reply_nonce)?;
        Ok(Self { cipher, base_nonce, reply_nonce, counter: 0 })
    }

    /// Returns the next relay message. The counter in the nonce fixes each part's position.
    fn seal(&mut self, client_id: &str, part: &Value) -> Result<Value> {
        self.seal_padded(client_id, part, REPLY_PADDING)
    }

    fn seal_padded(&mut self, client_id: &str, part: &Value, padding: usize) -> Result<Value> {
        let mut plaintext = part.to_string().into_bytes();
        // Trailing spaces are valid JSON, so the padding needs no format of its own
        plaintext.resize(plaintext.len().next_multiple_of(padding), b' ');
        self.seal_bytes(client_id, &plaintext)
    }

    /// The answer of a storage node.
    pub fn storage(&mut self, client_id: &str, answer: &Value, data: &[u8]) -> Result<Value> {
        self.seal_bytes(client_id, &frame(answer, data))
    }

    fn seal_bytes(&mut self, client_id: &str, plaintext: &[u8]) -> Result<Value> {
        let nonce = nonce_at(self.base_nonce, self.counter);
        let ct = self
            .cipher
            .encrypt(Nonce::from_slice(&nonce), plaintext)
            .map_err(|_| anyhow!("Encryption failed"))?;

        let mut message = json!({ "client_id": client_id, "type": "chunk", "ct": encode(&ct) });
        if self.counter == 0 {
            message["nonce"] = json!(encode(&self.reply_nonce));
        }
        self.counter += 1;
        Ok(message)
    }

    pub fn text(&mut self, client_id: &str, text: &str) -> Result<Value> {
        self.seal(client_id, &json!({ "text": text }))
    }

    pub fn tool(&mut self, client_id: &str, tool: &ToolUse) -> Result<Value> {
        self.seal(client_id, &json!({ "tool": tool }))
    }

    /// `is_kept`: whether the browser can come back for the result
    pub fn progress(&mut self, client_id: &str, progress: &Progress, is_kept: bool) -> Result<Value> {
        let mut part = json!({ "progress": progress });
        if is_kept {
            part["progress"]["kept"] = json!(true);
        }
        self.seal(client_id, &part)
    }

    pub fn options(&mut self, client_id: &str, options: &Options) -> Result<Value> {
        self.seal(client_id, &json!({ "options": options }))
    }

    /// An image or video in several messages, to be put together in this order.
    pub fn image<'a>(&'a mut self, client_id: &'a str, image: &'a Image) -> impl Iterator<Item = Result<Value>> + 'a {
        image.data.chunks(IMAGE_PIECE).map(move |piece| {
            let part = json!({ "image": {
                "format": image.format, "seed": image.seed, "size": image.data.len(), "data": BASE64_STANDARD.encode(piece)
            } });
            self.seal_padded(client_id, &part, IMAGE_PADDING)
        })
    }

    /// Pieces of an answer for another program
    pub fn chunks(&mut self, client_id: &str, chunks: &[Value]) -> Result<Value> {
        self.seal(client_id, &json!({ "chunks": chunks }))
    }

    /// `status`: for other programs, the HTTP status that suits it
    pub fn error(&mut self, client_id: &str, error: &str, status: Option<u16>) -> Result<Value> {
        let mut part = json!({ "error": error });
        if let Some(status) = status {
            part["status"] = json!(status);
        }
        self.seal(client_id, &part)
    }

    /// Marks the end inside the encryption, so that a reply cut off by the relay is noticed.
    pub fn done(&mut self, client_id: &str) -> Result<Value> {
        self.seal(client_id, &json!({ "done": true }))
    }
}
