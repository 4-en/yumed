use serde_json::{json, Value};
use yume_engine::e2ee::*;

fn vectors() -> Value {
    serde_json::from_str(include_str!("../testdata/e2ee-v1.json")).unwrap()
}

fn setup() -> (Value, NodeIdentity, Envelope, i64) {
    let v = vectors();
    let key = decode(v["private_key"].as_str().unwrap()).unwrap();
    let node = NodeIdentity::from_private_key(&key, v["node_id"].as_str().unwrap()).unwrap();
    let envelope = serde_json::from_value(v["request"]["envelope"].clone()).unwrap();
    let now = v["request"]["now"].as_i64().unwrap();
    (v, node, envelope, now)
}

fn error_of<T>(result: anyhow::Result<T>) -> String {
    result.err().expect("should have been rejected").to_string()
}

/// Changes one bit of base64url data.
fn flip(text: &str, index: usize) -> String {
    let mut bytes = decode(text).unwrap();
    bytes[index] ^= 1;
    encode(&bytes)
}

#[test]
fn matches_shared_vectors() {
    let (v, node, envelope, now) = setup();
    let secret = v["pairing_secret"].as_str().unwrap();
    assert_eq!(node.public_key(), v["public_key"]);
    assert_eq!(node.fingerprint(), v["fingerprint"]);
    assert_eq!(node.pairing_proof(secret).unwrap(), v["key_proof"]);

    let nonce = decode(v["reply"]["nonce"].as_str().unwrap()).unwrap().try_into().unwrap();
    let (request, mut reply) = node.open_request_with_nonce(&envelope, now, nonce).unwrap();
    assert_eq!(Value::from(request.messages), v["request"]["messages"]);
    assert!(request.tools.is_empty());

    let parts = v["reply"]["parts"].as_array().unwrap();
    let sealed = [
        reply.text("c", parts[0]["text"].as_str().unwrap()).unwrap(),
        reply.text("c", parts[1]["text"].as_str().unwrap()).unwrap(),
        reply.error("c", parts[2]["error"].as_str().unwrap(), None).unwrap(),
        reply.done("c").unwrap(),
    ];
    for (i, chunk) in sealed.iter().enumerate() {
        assert_eq!(chunk["ct"], v["reply"]["chunks"][i], "chunk {i}");
        assert_eq!(chunk.get("nonce").is_some(), i == 0);
    }
    assert_eq!(sealed[0]["nonce"], v["reply"]["nonce"]);
}

#[test]
fn rejects_altered_requests() {
    let (_, node, good, now) = setup();
    let last = decode(&good.ct).unwrap().len() - 1;
    let altered = [
        Envelope { ct: flip(&good.ct, 0), ..good.clone() },
        Envelope { ct: flip(&good.ct, last), ..good.clone() },
        Envelope { ct: encode(&decode(&good.ct).unwrap()[..last]), ..good.clone() },
        Envelope { enc: flip(&good.enc, 40), ..good.clone() },
        Envelope { enc: String::new(), ..good.clone() },
        Envelope { ct: "not base64!".into(), ..good.clone() },
    ];
    for envelope in altered {
        assert!(node.open_request(&envelope, now).is_err());
    }
    assert!(error_of(node.open_request(&Envelope { v: 2, ..good.clone() }, now)).contains("version"));
    // None of the failures may count as the first use of the request
    assert!(node.open_request(&good, now).is_ok());
}

#[test]
fn rejects_requests_for_another_node() {
    let (v, _, envelope, now) = setup();
    let key = decode(v["private_key"].as_str().unwrap()).unwrap();
    // Same key, different node ID
    let renamed = NodeIdentity::from_private_key(&key, "other-node").unwrap();
    assert!(error_of(renamed.open_request(&envelope, now)).contains("decrypt"));

    let dir = tempfile::tempdir().unwrap();
    let other = NodeIdentity::load_or_create(dir.path(), v["node_id"].as_str().unwrap()).unwrap();
    assert!(error_of(other.open_request(&envelope, now)).contains("different node key"));
}

#[test]
fn rejects_replays_and_old_requests() {
    let (_, node, envelope, now) = setup();
    assert!(node.open_request(&envelope, now).is_ok());
    // Still remembered at the last moment at which its timestamp is accepted
    for later in [now, now + MAX_CLOCK_SKEW] {
        assert!(error_of(node.open_request(&envelope, later)).contains("already processed"));
    }
    for off in [now + MAX_CLOCK_SKEW + 1, now - MAX_CLOCK_SKEW - 1, i64::MIN, i64::MAX] {
        assert!(error_of(node.open_request(&envelope, off)).contains("too old"));
    }
}

#[test]
fn replies_never_reuse_a_key_and_hide_their_length() {
    let (_, node, envelope, now) = setup();
    let (_, fresh, _, _) = setup();
    let (_, mut a) = node.open_request(&envelope, now).unwrap();
    let (_, mut b) = fresh.open_request(&envelope, now).unwrap();
    let (first, again) = (a.text("c", "hi").unwrap(), b.text("c", "hi").unwrap());
    assert_ne!(first["nonce"], again["nonce"]);
    assert_ne!(first["ct"], again["ct"]);

    let longer = a.text("c", "a somewhat longer text").unwrap();
    let size = |m: &Value| decode(m["ct"].as_str().unwrap()).unwrap().len();
    assert_eq!(size(&first), size(&longer));
}

#[test]
fn key_is_kept_and_private() {
    let dir = tempfile::tempdir().unwrap();
    let first = NodeIdentity::load_or_create(dir.path(), "n").unwrap();
    let second = NodeIdentity::load_or_create(dir.path(), "n").unwrap();
    assert_eq!(first.public_key(), second.public_key());

    let path = dir.path().join("identity.key");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(std::fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o600);
    }
    // A damaged key must be reported, not silently replaced
    std::fs::write(&path, "garbage").unwrap();
    assert!(NodeIdentity::load_or_create(dir.path(), "n").is_err());
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "garbage");
}

#[test]
fn hello_contains_a_proof_only_when_paired() {
    let (v, node, _, _) = setup();
    assert_eq!(node.hello(None)["key_proof"], json!(null));
    assert_eq!(node.hello(Some("short"))["key_proof"], json!(null));
    assert_eq!(node.hello(v["pairing_secret"].as_str())["key_proof"], v["key_proof"]);
}

/// A relay as the node sees it: what it says first, after pairing, and to a plain-text request.
#[tokio::test]
async fn node_talks_to_the_relay_only_encrypted() {
    use futures_util::{SinkExt, StreamExt};
    use tokio_tungstenite::tungstenite::Message;
    use yume_engine::local_server::ConnectPayload;
    use yume_engine::node_manager::NodeManager;

    let v = vectors();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let relay = format!("ws://{}", listener.local_addr().unwrap());
    let dir = tempfile::tempdir().unwrap();
    let manager = NodeManager::new(dir.path().to_path_buf(), true, None);
    let payload = |secret: Option<&str>| ConnectPayload {
        node_id: v["node_id"].as_str().unwrap().into(),
        token: "t".into(),
        relay_url: Some(relay.clone()),
        model_source: None,
        model_name: None,
        node_type: None,
        pairing_secret: secret.map(Into::into),
        storage: None,
    };
    assert!(manager.connect(payload(Some("too-short"))).await.is_err());
    manager.connect(payload(None)).await.unwrap();

    let (stream, _) = listener.accept().await.unwrap();
    let mut ws = tokio_tungstenite::accept_async(stream).await.unwrap();
    macro_rules! next {
        () => {{
            loop {
                let msg = tokio::time::timeout(std::time::Duration::from_secs(5), ws.next()).await;
                let msg: Value = serde_json::from_str(msg.unwrap().unwrap().unwrap().to_text().unwrap()).unwrap();
                // Only says whether the model is loaded
                if msg["type"] != "status" {
                    break msg;
                }
            }
        }};
    }
    let hello = next!();
    assert_eq!((&hello["type"], &hello["key_proof"]), (&json!("hello"), &json!(null)));

    // Pairing while connected is announced at once, with the same key
    manager.connect(payload(v["pairing_secret"].as_str())).await.unwrap();
    let paired = next!();
    assert_eq!(paired["public_key"], hello["public_key"]);
    assert!(paired["key_proof"].is_string());

    let plain = json!({"client_id": "c", "prompt": "SECRET", "messages": [{"role": "user", "content": "SECRET"}]});
    ws.send(Message::Text(plain.to_string().into())).await.unwrap();
    let answer = next!();
    assert_eq!(answer["type"], "system_error");
    assert!(answer["error"].as_str().unwrap().contains("only accepts encrypted"));

    // The secret survives a restart but is not shown by the local API
    let nodes = manager.get_configured_nodes().await;
    assert_eq!(nodes[0].pairing_secret.as_deref(), v["pairing_secret"].as_str());
    manager.stop_all().await;
}

/// The other side of the encryption, which yumed needs for other programs.
#[test]
fn yumed_can_also_ask_nodes() {
    let node = NodeIdentity::from_private_key(&[9; 32], "node-1").unwrap();
    let ask = |id: &str| seal_request(id, &node.public_key(), json!({ "messages": [], "completion": { "x": "ü" } }), 1000).unwrap();
    let (envelope, mut opener) = ask("node-1");
    assert_eq!(decode(&envelope.ct).unwrap().len() % 1024, 16); // padded, plus the tag
    let (body, mut reply) = node.open_request(&envelope, 1000).unwrap();
    assert_eq!(body.completion, Some(json!({ "x": "ü" })));
    let parts = [reply.chunks("c", &[json!(1), json!(2)]).unwrap(), reply.error("c", "no", Some(400)).unwrap(), reply.done("c").unwrap()];
    assert_eq!(opener.open(&parts[0]).unwrap(), json!({ "chunks": [1, 2] }));
    // Skipping a part is noticed
    assert!(opener.open(&parts[2]).is_err());
    assert_eq!(opener.open(&parts[1]).unwrap(), json!({ "error": "no", "status": 400 }));
    assert_eq!(opener.open(&parts[2]).unwrap(), json!({ "done": true }));
    // For this node only, and only once
    assert!(node.open_request(&envelope, 1000).is_err());
    assert!(node.open_request(&ask("node-2").0, 1000).is_err());
}
