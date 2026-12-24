//! End-to-end encryption between the browser and this node. The README describes the protocol.
//!
//! Requests use HPKE (RFC 9180) to the node's long-term key. Replies use a key derived from the
//! same HPKE context plus a fresh random nonce, as in Oblivious HTTP (RFC 9458). The web app
//! has its own implementation; testdata/e2ee-v1.json is checked by both.

use crate::tools::ToolUse;
use aes_gcm::{aead::Aead as _, Aes256Gcm, KeyInit, Nonce};
use anyhow::{anyhow, bail, Context, Result};
use base64::prelude::*;
use hkdf::Hkdf;
use hmac::{Hmac, Mac};
use hpke::{
    aead::AesGcm256, kdf::HkdfSha256, kem::DhP256HkdfSha256, setup_receiver, Deserializable,
    Kem as KemTrait, OpModeR, Serializable,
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

    /// Only for test vectors. Reusing a nonce for the same request breaks the encryption.
    #[doc(hidden)]
    pub fn open_request_with_nonce(
        &self,
        envelope: &Envelope,
        now: i64,
        reply_nonce: [u8; 32],
    ) -> Result<(RequestBody, ReplySealer)> {
        if envelope.v != PROTOCOL_VERSION {
            bail!("Unsupported encryption version. Please update yumed and reload the web app.");
        }
        if envelope.kid != self.key_id() {
            bail!("The request was encrypted for a different node key. Please reload the web app.");
        }

        let enc = decode(&envelope.enc)?;
        let encapped_key = <Kem as KemTrait>::EncappedKey::from_bytes(&enc)
            .map_err(|_| anyhow!("Invalid encrypted request"))?;
        let mut info = b"yume/e2ee/v1 request\0".to_vec();
        info.extend_from_slice(self.node_id.as_bytes());

        let mut context = setup_receiver::<AesGcm256, HkdfSha256, Kem>(
            &OpModeR::Base,
            &self.private_key,
            &encapped_key,
            &info,
        )
        .map_err(|_| anyhow!("Could not decrypt the request"))?;
        let plaintext = context
            .open(&decode(&envelope.ct)?, b"")
            .map_err(|_| anyhow!("Could not decrypt the request"))?;
        let body: RequestBody =
            serde_json::from_slice(&plaintext).context("Malformed encrypted request")?;

        self.reject_replay(&enc, body.ts, now)?;

        let mut secret = [0u8; 32];
        context
            .export(b"yume/e2ee/v1 reply", &mut secret)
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

/// Encrypts the parts of one reply, in order.
pub struct ReplySealer {
    cipher: Aes256Gcm,
    base_nonce: [u8; 12],
    reply_nonce: [u8; 32],
    counter: u64,
}

impl ReplySealer {
    fn new(secret: &[u8; 32], enc: &[u8], reply_nonce: [u8; 32]) -> Result<Self> {
        let salt = [enc, &reply_nonce].concat();
        let hkdf = Hkdf::<Sha256>::new(Some(&salt), secret);
        let (mut key, mut base_nonce) = ([0u8; 32], [0u8; 12]);
        hkdf.expand(b"key", &mut key).map_err(|e| anyhow!("{e}"))?;
        hkdf.expand(b"nonce", &mut base_nonce).map_err(|e| anyhow!("{e}"))?;
        Ok(Self {
            cipher: Aes256Gcm::new_from_slice(&key)?,
            base_nonce,
            reply_nonce,
            counter: 0,
        })
    }

    /// Returns the next relay message. The counter in the nonce fixes each part's position.
    fn seal(&mut self, client_id: &str, part: &Value) -> Result<Value> {
        let mut plaintext = part.to_string().into_bytes();
        // Trailing spaces are valid JSON, so the padding needs no format of its own
        plaintext.resize(plaintext.len().next_multiple_of(REPLY_PADDING), b' ');

        let mut nonce = self.base_nonce;
        for (byte, count) in nonce[4..].iter_mut().zip(self.counter.to_be_bytes()) {
            *byte ^= count;
        }
        let ct = self
            .cipher
            .encrypt(Nonce::from_slice(&nonce), plaintext.as_slice())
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

    pub fn error(&mut self, client_id: &str, error: &str) -> Result<Value> {
        self.seal(client_id, &json!({ "error": error }))
    }

    /// Marks the end inside the encryption, so that a reply cut off by the relay is noticed.
    pub fn done(&mut self, client_id: &str) -> Result<Value> {
        self.seal(client_id, &json!({ "done": true }))
    }
}
