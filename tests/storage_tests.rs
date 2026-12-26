use hpke::{aead::AesGcm256, kdf::HkdfSha256, kem::DhP256HkdfSha256, Deserializable, Kem, OpModeS, Serializable};
use hmac::{Hmac, Mac};
use serde_json::{json, Value};
use yume_engine::e2ee::{decode, encode, Envelope, NodeIdentity};
use yume_engine::local_server::ConnectPayload;
use yume_engine::node_manager::NodeManager;
use yume_engine::storage::*;

fn id(n: u8) -> String {
    format!("{n:02x}").repeat(16)
}

fn run(storage: &Storage, operation: Value, data: &[u8]) -> (Value, Vec<u8>) {
    storage.run_blocking(serde_json::from_value(operation).unwrap(), data).unwrap()
}

#[test]
fn keeps_chunks_within_the_limit() {
    let dir = tempfile::tempdir().unwrap();
    let storage = Storage::open(dir.path(), "node", 1000, true).unwrap();
    let put = |n: u8, size: usize| run(&storage, json!({ "op": "put", "id": id(n) }), &vec![n; size]).0;

    assert_eq!(put(1, 600), json!({}));
    assert_eq!(put(1, 600), json!({}), "sending again is fine");
    assert_eq!(put(1, 601)["error"], "exists");
    assert_eq!(put(2, 401)["error"], "full");
    assert_eq!(put(2, 400), json!({}));
    assert_eq!(run(&storage, json!({ "op": "get", "id": id(1) }), b""), (json!({}), vec![1; 600]));
    assert_eq!(run(&storage, json!({ "op": "stat" }), b"").0, json!({ "used": 1000, "available": 0 }));

    let list = |after: Option<String>| run(&storage, json!({ "op": "list", "min_age": 0, "after": after }), b"").0;
    assert_eq!(list(None), json!({ "ids": [id(1), id(2)], "more": false }));
    assert_eq!(list(Some(id(1)))["ids"], json!([id(2)]));
    assert_eq!(run(&storage, json!({ "op": "list", "min_age": 60, "after": null }), b"").0["ids"], json!([]));

    assert_eq!(run(&storage, json!({ "op": "delete", "ids": [id(1), id(9)] }), b"").0["freed"], 600);
    assert_eq!(run(&storage, json!({ "op": "get", "id": id(1) }), b"").0["error"], "missing");

    // The same after a restart, without what an interrupted write left behind
    std::fs::write(dir.path().join("node/chunks/02/rest.tmp"), "x").unwrap();
    let storage = Storage::open(dir.path(), "node", 1000, false).unwrap();
    assert_eq!(run(&storage, json!({ "op": "stat" }), b"").0["used"], 400);
    assert!(!dir.path().join("node/chunks/02/rest.tmp").exists());
}

#[test]
fn names_cannot_leave_the_folder() {
    let dir = tempfile::tempdir().unwrap();
    let storage = Storage::open(dir.path(), "node", 1000, true).unwrap();
    for bad in ["../../../../../../etc/passwd", "", "AA", &"Z".repeat(32), &"../".repeat(11)[..32]] {
        assert_eq!(run(&storage, json!({ "op": "put", "id": bad }), b"x").0["error"], "invalid");
        assert_eq!(run(&storage, json!({ "op": "get", "id": bad }), b"").0["error"], "invalid");
        assert_eq!(run(&storage, json!({ "op": "delete", "ids": [bad] }), b"").0["freed"], 0);
    }
}

#[test]
fn head_only_moves_forward_one_by_one() {
    let dir = tempfile::tempdir().unwrap();
    let storage = Storage::open(dir.path(), "node", 1000, true).unwrap();
    let put = |version: u64, data: &[u8]| run(&storage, json!({ "op": "put_head", "version": version }), data).0;
    let get = || run(&storage, json!({ "op": "get_head" }), b"");
    assert_eq!(get(), (json!({ "version": 0 }), vec![]));
    assert_eq!(put(1, b"one"), json!({}));
    for version in [0, 1, 3] {
        assert_eq!(put(version, b"other")["error"], "conflict");
    }
    assert_eq!(put(2, b"two"), json!({}));
    assert_eq!(get(), (json!({ "version": 2 }), b"two".to_vec()));
}

#[test]
fn a_missing_drive_does_not_look_like_an_empty_one() {
    let dir = tempfile::tempdir().unwrap();
    let storage = Storage::open(dir.path(), "node", 1000, true).unwrap();
    std::fs::remove_dir_all(dir.path().join("node")).unwrap();
    assert!(storage.run_blocking(Operation::GetHead, b"").is_err());
    assert!(storage.run_blocking(Operation::Put { id: id(1) }, b"x").is_err());
    let error = Storage::open(dir.path(), "node", 1000, false).err().unwrap();
    assert!(error.to_string().contains("missing"), "{error}");
}

type HpkeKem = DhP256HkdfSha256;

fn seal(node: &NodeIdentity, protocol: &str, secret: &str, now: i64) -> Envelope {
    let mut mac = <Hmac<sha2::Sha256> as Mac>::new_from_slice(&decode(secret).unwrap()).unwrap();
    mac.update(b"yume/storage/v1 access\0node");
    let header = json!({ "ts": now, "access": encode(&mac.finalize().into_bytes()), "op": "delete", "ids": [id(1)] }).to_string();
    let plaintext = [&(header.len() as u32).to_be_bytes(), header.as_bytes(), b"data"].concat();
    let key = decode(&node.public_key()).unwrap();
    let (enc, mut context) = hpke::setup_sender::<AesGcm256, HkdfSha256, HpkeKem>(
        &OpModeS::Base,
        &<HpkeKem as Kem>::PublicKey::from_bytes(&key).unwrap(),
        format!("{protocol} request\0node").as_bytes(),
    )
    .unwrap();
    let ct = context.seal(&plaintext, b"").unwrap();
    use sha2::Digest;
    Envelope { v: 1, kid: encode(&sha2::Sha256::digest(&key)[..8]), enc: encode(&enc.to_bytes()), ct: encode(&ct) }
}

#[test]
fn only_the_owner_can_send_requests() {
    let dir = tempfile::tempdir().unwrap();
    let node = NodeIdentity::load_or_create(dir.path(), "node").unwrap();
    let (secret, other) = (encode(&[1; 32]), encode(&[2; 32]));
    let good = seal(&node, "yume/storage/v1", &secret, 1000);
    let (operation, data, _) = node.open_storage_request(&good, 1000, Some(&secret)).unwrap();
    assert!(matches!(operation, Operation::Delete { ids } if ids == [id(1)]));
    assert_eq!(data, b"data");

    let error = |envelope: &Envelope, now, secret: Option<&str>| {
        node.open_storage_request(envelope, now, secret).err().expect("should be rejected").to_string()
    };
    assert!(error(&good, 1000, Some(&secret)).contains("already"), "replayed");
    // The relay knows the public key, but not the secret
    assert!(error(&seal(&node, "yume/storage/v1", &other, 1000), 1000, Some(&secret)).contains("Only the owner"));
    assert!(error(&seal(&node, "yume/storage/v1", &secret, 1000), 1000, None).contains("not paired"));
    assert!(error(&seal(&node, "yume/storage/v1", &secret, 1000), 9000, Some(&secret)).contains("too old"));
    assert!(error(&seal(&node, "yume/e2ee/v1", &secret, 1000), 1000, Some(&secret)).contains("decrypt"));
    assert!(node.open_request(&seal(&node, "yume/storage/v1", &secret, 1000), 1000).is_err());
}

#[tokio::test]
async fn one_storage_node_per_computer() {
    let dir = tempfile::tempdir().unwrap();
    let drive = tempfile::tempdir().unwrap();
    let manager = NodeManager::new(dir.path().to_path_buf(), true, None);
    let connect = |node_id: &str, dir: Option<&std::path::Path>, limit_gb| {
        manager.connect(ConnectPayload {
            node_id: node_id.into(),
            token: "t".into(),
            relay_url: Some("ws://127.0.0.1:1".into()),
            model_source: None,
            model_name: Some("Storage".into()),
            node_type: Some(NODE_TYPE.into()),
            pairing_secret: None,
            storage: Some(StorageOptions { dir: dir.map(Into::into), limit_gb }),
        })
    };
    let missing = drive.path().join("missing");
    assert!(connect("a", Some(&missing), None).await.unwrap_err().to_string().contains("does not exist"));
    assert!(manager.get_configured_nodes().await.is_empty(), "a mistake is not remembered");

    connect("a", Some(drive.path()), Some(5)).await.unwrap();
    assert!(drive.path().join("yume-storage/a/chunks").is_dir());
    assert!(connect("b", None, None).await.unwrap_err().to_string().contains("already has a storage node"));

    // Changing the limit works while it runs, and later starts remember everything
    connect("a", None, Some(7)).await.unwrap();
    manager.stop_node("a").await.unwrap();
    manager.start_node("a").await.unwrap();
    let options = manager.get_configured_nodes().await[0].storage.clone().unwrap();
    assert_eq!(options, StorageOptions { dir: Some(drive.path().join("yume-storage")), limit_gb: Some(7) });

    // Not replaced by an empty one if the drive is gone
    manager.stop_node("a").await.unwrap();
    std::fs::remove_dir_all(drive.path().join("yume-storage")).unwrap();
    assert!(manager.start_node("a").await.is_err());
    assert_eq!(manager.get_configured_nodes().await[0].storage, Some(options));

    let message = manager.disconnect_node("a").await.unwrap();
    assert!(message.contains("still in"), "{message}");
    connect("b", None, None).await.unwrap();
    assert!(dir.path().join("storage/b/chunks").is_dir());
    manager.stop_all().await;
}
