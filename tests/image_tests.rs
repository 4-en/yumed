use aes_gcm::{aead::Aead as _, Aes256Gcm, KeyInit, Nonce};
use base64::prelude::*;
use futures_util::{SinkExt, StreamExt};
use hkdf::Hkdf;
use hpke::{aead::AesGcm256, kdf::HkdfSha256, kem::DhP256HkdfSha256, setup_sender, Deserializable, Kem, OpModeS, Serializable};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::net::{TcpListener, TcpStream};
use tokio_tungstenite::{accept_async, tungstenite::Message, WebSocketStream};
use yume_engine::e2ee::{decode, encode, unix_now};
use yume_engine::image_models::{self, Lora, Spec};
use yume_engine::models::Fit;
use yume_engine::node_manager::NodeManager;
use yume_engine::sd_installer;
use yume_engine::sd_manager::{build_request, build_video_request, ImageRequest, Options, VideoRequest, MAX_STEPS};

/// Plays the server and the browser for one node.
struct Browser {
    socket: WebSocketStream<TcpStream>,
    node_id: String,
    public_key: Vec<u8>,
    requests: usize,
}

struct Reply {
    key: Aes256Gcm,
    base_nonce: [u8; 12],
    count: u64,
}

impl Browser {
    async fn connect(manager: &Arc<NodeManager>, node_id: &str, kind: &str, source: Option<String>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("ws://{}", listener.local_addr().unwrap());
        manager.connect_node(node_id.into(), "token".into(), url, source, None, Some(kind.into())).await.unwrap();
        let mut socket = accept_async(listener.accept().await.unwrap().0).await.unwrap();
        let hello = next(&mut socket).await;
        Self { socket, node_id: node_id.into(), public_key: decode(hello["public_key"].as_str().unwrap()).unwrap(), requests: 0 }
    }

    /// Sends an encrypted request and returns its ID with what is needed to read the reply.
    async fn send(&mut self, mut body: Value, guest: bool) -> (String, [u8; 32], Vec<u8>) {
        body["ts"] = json!(unix_now());
        body["messages"] = body.get("messages").cloned().unwrap_or(json!([]));
        let info = [b"yume/e2ee/v1 request\0".as_slice(), self.node_id.as_bytes()].concat();
        let key = <DhP256HkdfSha256 as Kem>::PublicKey::from_bytes(&self.public_key).unwrap();
        let (enc, mut context) = setup_sender::<AesGcm256, HkdfSha256, DhP256HkdfSha256>(&OpModeS::Base, &key, &info).unwrap();
        let ct = context.seal(body.to_string().as_bytes(), b"").unwrap();
        let mut secret = [0; 32];
        context.export(b"yume/e2ee/v1 reply", &mut secret).unwrap();
        let enc = enc.to_bytes().to_vec();
        self.requests += 1;
        let id = format!("req-{}", self.requests);
        let envelope = json!({ "v": 1, "kid": encode(&Sha256::digest(&self.public_key)[..8]), "enc": encode(&enc), "ct": encode(&ct) });
        let message = json!({ "client_id": id, "envelope": envelope, "guest": guest });
        self.socket.send(Message::Text(message.to_string())).await.unwrap();
        (id, secret, enc)
    }

    /// Returns the decrypted parts and what the server could read.
    async fn ask(&mut self, body: Value, guest: bool) -> (Vec<Value>, Vec<Value>) {
        let (id, secret, enc) = self.send(body, guest).await;
        let (mut reply, mut parts, mut seen) = (None::<Reply>, Vec::new(), Vec::new());
        loop {
            let message = next(&mut self.socket).await;
            if message["client_id"] != id.as_str() {
                continue;
            }
            seen.push(message.clone());
            match message["type"].as_str().unwrap() {
                "chunk" => {
                    let reply = reply.get_or_insert_with(|| Reply::new(&secret, &enc, message["nonce"].as_str().unwrap()));
                    parts.push(reply.open(message["ct"].as_str().unwrap()));
                }
                "end" => return (parts, seen),
                "stats" => {}
                other => panic!("{other}: {message}"),
            }
        }
    }
}

impl Reply {
    fn new(secret: &[u8], enc: &[u8], nonce: &str) -> Self {
        let hkdf = Hkdf::<Sha256>::new(Some(&[enc, &decode(nonce).unwrap()].concat()), secret);
        let (mut key, mut base_nonce) = ([0; 32], [0; 12]);
        hkdf.expand(b"key", &mut key).unwrap();
        hkdf.expand(b"nonce", &mut base_nonce).unwrap();
        Self { key: Aes256Gcm::new_from_slice(&key).unwrap(), base_nonce, count: 0 }
    }

    fn open(&mut self, ct: &str) -> Value {
        let mut nonce = self.base_nonce;
        nonce[4..].iter_mut().zip(self.count.to_be_bytes()).for_each(|(a, b)| *a ^= b);
        self.count += 1;
        serde_json::from_slice(&self.key.decrypt(Nonce::from_slice(&nonce), decode(ct).unwrap().as_slice()).unwrap()).unwrap()
    }
}

async fn next(socket: &mut WebSocketStream<TcpStream>) -> Value {
    loop {
        let message = tokio::time::timeout(Duration::from_secs(120), socket.next()).await.expect("no answer");
        if let Message::Text(text) = message.unwrap().unwrap() {
            return serde_json::from_str(&text).unwrap();
        }
    }
}

/// Puts the pieces of an image together, as the browser does.
fn image(parts: &[Value]) -> Vec<u8> {
    let pieces = parts.iter().filter_map(|p| p["image"]["data"].as_str());
    let data: Vec<u8> = pieces.flat_map(|p| BASE64_STANDARD.decode(p).unwrap()).collect();
    let size = parts.iter().find_map(|p| p["image"]["size"].as_u64()).unwrap_or_else(|| panic!("no image: {parts:?}"));
    assert_eq!(data.len() as u64, size);
    assert!(data.starts_with(b"\x1a\x45\xdf\xa3") || (data.starts_with(b"RIFF") && &data[8..12] == b"WEBP"));
    data
}

fn error(parts: &[Value]) -> &str {
    parts.iter().find_map(|p| p["error"].as_str()).unwrap_or_else(|| panic!("no error: {parts:?}"))
}

#[tokio::test]
async fn image_node_answers_encrypted_requests() {
    let dir = tempfile::tempdir().unwrap();
    let manager = Arc::new(NodeManager::new(dir.path().into(), true, None));
    let mut browser = Browser::connect(&manager, "images", "image", None).await;

    let (parts, seen) = browser.ask(json!({ "image": { "prompt": "SECRET fox", "seed": 7 } }), false).await;
    image(&parts);
    assert!(parts.iter().any(|p| p["progress"]["stage"] == "sampling" && p["progress"]["total"] == 3));
    assert!(parts.iter().filter(|p| p.get("image").is_some()).all(|p| p["image"]["seed"] == 7));
    assert_eq!(parts.last().unwrap(), &json!({ "done": true }));
    let seen = json!(seen).to_string();
    assert!(!seen.contains("SECRET") && !seen.contains("sampling") && !seen.contains("webp"), "{seen}");

    // What it offers depends on who asks
    for (guest, max_steps) in [(false, 50), (true, 30)] {
        let (parts, _) = browser.ask(json!({ "image_options": true }), guest).await;
        assert_eq!(parts[0]["options"]["max_steps"], max_steps);
        assert_eq!(parts[0]["options"]["defaults"]["steps"], 4);
    }
    let (parts, _) = browser.ask(json!({ "image": { "prompt": "x", "steps": 40 } }), true).await;
    assert!(error(&parts).contains("steps"));
    // Whatever goes wrong, the node keeps working
    for (request, expected) in [
        (json!({ "messages": [{ "role": "user", "content": "hi" }] }), "cannot chat"),
        (json!({ "image": { "prompt": "x", "output_path": "/etc/passwd" } }), "unknown field"),
        (json!({ "image": "x" }), "not valid"),
    ] {
        let (parts, _) = browser.ask(request, false).await;
        assert!(error(&parts).contains(expected), "{parts:?}");
        assert_eq!(parts.last().unwrap(), &json!({ "done": true }));
    }
    image(&browser.ask(json!({ "image": { "prompt": "again" } }), false).await.0);
    manager.stop_all().await;
}

#[tokio::test]
async fn text_node_still_chats_and_refuses_images() {
    let dir = tempfile::tempdir().unwrap();
    let manager = Arc::new(NodeManager::new(dir.path().into(), true, None));
    let mut browser = Browser::connect(&manager, "text", "llm", None).await;
    let (parts, seen) = browser.ask(json!({ "messages": [{ "role": "user", "content": "hello" }] }), false).await;
    let text: String = parts.iter().filter_map(|p| p["text"].as_str()).collect();
    assert_eq!(text, "Pong: hello");
    assert!(seen.iter().any(|m| m["type"] == "stats" && m["failed"] == false && m["output_tokens"] == 32));
    for request in [json!({ "image": { "prompt": "x" } }), json!({ "image_options": true })] {
        assert!(error(&browser.ask(request, false).await.0).contains("cannot create images"));
    }
    let unknown = manager.connect_node("a".into(), "t".into(), "ws://127.0.0.1:9".into(), None, None, Some("audio".into())).await;
    assert!(unknown.unwrap_err().to_string().contains("audio"));
    manager.stop_all().await;
}

fn options() -> Options {
    Options {
        samplers: vec!["euler_a".into(), "euler".into()],
        schedulers: vec!["karras".into()],
        loras: vec![Lora { id: "ab12".into(), name: "Style".into(), file: "Style.safetensors".into() }],
        max_steps: MAX_STEPS,
        max_pixels: 4096 * 4096,
        latent_scaling: true,
        soft_masks: true,
        upscalers: vec!["Lanczos".into(), "Latent (bicubic antialiased)".into()],
        ..Options::default()
    }
}

#[test]
fn requests_are_checked_and_rebuilt() {
    let check = |request: Value| build_request(&serde_json::from_value(request).unwrap(), 5, &options());
    let png = BASE64_STANDARD.encode(b"\x89PNG\r\n\x1a\nrest");
    let mask = |width: u32, height: u32| {
        let header = [&b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR"[..], &width.to_be_bytes(), &height.to_be_bytes()].concat();
        BASE64_STANDARD.encode(header)
    };
    let body = check(json!({
        "prompt": " a fox ", "width": 1536, "height": 1024, "steps": 10, "guidance": 3.5, "sampler": "euler", "scheduler": "karras",
        "loras": [{ "id": "ab12", "strength": 0.8 }], "init_image": png, "strength": 0.4, "mask_image": mask(1536, 1024)
    }))
    .unwrap();
    assert_eq!(body["prompt"], "a fox");
    assert_eq!(body["lora"], json!([{ "path": "Style.safetensors", "multiplier": 0.8 }]));
    assert_eq!(body["sample_params"], json!({
        "sample_steps": 10, "sample_method": "euler", "scheduler": "karras", "guidance": { "txt_cfg": 3.5 }
    }));
    assert_eq!((&body["strength"], &body["seed"]), (&json!(0.4), &json!(5)));
    assert_eq!(body["mask_image"], mask(1536, 1024));
    assert_eq!(body["embed_image_metadata"], false);
    assert!(check(json!({ "prompt": "x", "soft_mask": true })).is_err(), "without a mask");
    assert_eq!(check(json!({ "prompt": "x" })).unwrap()["sample_params"]["sample_steps"], 24);

    let latent = json!({
        "prompt": "x", "width": 2048, "height": 1536, "steps": 20, "init_image": png, "strength": 0.6, "latent_from": [1024, 768]
    });
    let enlarged = check(latent.clone()).unwrap();
    assert_eq!((&enlarged["width"], &enlarged["height"], &enlarged["strength"]), (&json!(1024), &json!(768), &json!(0.0)));
    assert_eq!((&enlarged["hires"]["target_width"], &enlarged["hires"]["target_height"]), (&json!(2048), &json!(1536)));
    assert_eq!((&enlarged["hires"]["denoising_strength"], &enlarged["hires"]["steps"]), (&json!(0.6), &json!(12)));
    assert!(enlarged["vae_tiling_params"].is_object());
    for (key, value) in [("latent_from", json!([4096, 768])), ("init_image", Value::Null), ("mask_image", json!(mask(2048, 1536)))] {
        let mut wrong = latent.clone();
        wrong[key] = value;
        let error = check(wrong).unwrap_err().to_string();
        assert!(error.contains("Latent scaling") || error.contains("only be enlarged"), "{error}");
    }

    let hires = json!({ "from": [1024, 768], "upscaler": "Lanczos", "strength": 0.5 });
    let large = |hires: Value| json!({ "prompt": "x", "width": 2048, "height": 1536, "steps": 20, "hires": hires });
    let fixed = check(large(hires.clone())).unwrap();
    assert_eq!((&fixed["width"], &fixed["hires"]["target_width"]), (&json!(1024), &json!(2048)));
    assert_eq!((&fixed["hires"]["upscaler"], &fixed["hires"]["steps"]), (&json!("Lanczos"), &json!(10)));
    assert!(fixed["vae_tiling_params"].is_object() && fixed.get("strength").is_none());
    for (key, value, expected) in [
        ("steps", json!(7), None),
        ("steps", json!(51), Some("steps")),
        ("strength", json!(1.5), Some("strength")),
        ("upscaler", json!("/etc/passwd"), Some("not possible")),
        ("from", json!([2048, 2048]), Some("only be enlarged")),
        ("from", json!([8, 8]), Some("from 256")),
    ] {
        let mut changed = hires.clone();
        changed[key] = value;
        match (check(large(changed)), expected) {
            (Ok(body), None) => assert_eq!(body["hires"]["steps"], 7),
            (Err(error), Some(expected)) => assert!(error.to_string().contains(expected), "{error}"),
            (result, _) => panic!("{key}: {result:?}"),
        }
    }
    let mut both = large(hires);
    both["init_image"] = json!(png);
    assert!(check(both).is_err());

    let rounded = check(json!({ "prompt": "x", "width": 1920, "height": 1080 })).unwrap();
    assert_eq!((&rounded["width"], &rounded["height"]), (&json!(1920), &json!(1088)));
    assert!(rounded["vae_tiling_params"].is_object() && body.get("vae_tiling_params").is_none());
    let large = serde_json::from_value(json!({ "prompt": "x", "width": 4096, "height": 4096 })).unwrap();
    assert!(build_request(&large, 5, &options()).is_ok());
    let guest = Options { max_pixels: 1536 * 1024, ..options() };
    assert!(build_request(&large, 5, &guest).unwrap_err().to_string().contains("too large"));

    for (wrong, expected) in [
        (json!({ "prompt": "  " }), "missing"),
        (json!({ "prompt": "ä".repeat(2001) }), "longer"),
        (json!({ "prompt": "x", "width": 0 }), "from 256 to 4096"),
        (json!({ "prompt": "x", "height": 4160 }), "from 256 to 4096"),
        (json!({ "prompt": "x", "steps": 0 }), "steps"),
        (json!({ "prompt": "x", "steps": 51 }), "steps"),
        (json!({ "prompt": "x", "guidance": -1 }), "Guidance"),
        (json!({ "prompt": "x", "sampler": "--help" }), "sampler"),
        (json!({ "prompt": "x", "scheduler": "nope" }), "scheduler"),
        (json!({ "prompt": "x", "loras": [{ "id": "../../secret", "strength": 1 }] }), "LoRAs"),
        (json!({ "prompt": "x", "loras": [{ "id": "ab12", "strength": 9 }] }), "strength"),
        (json!({ "prompt": "x", "loras": vec![json!({ "id": "ab12", "strength": 1 }); 5] }), "At most"),
        (json!({ "prompt": "x", "init_image": "/etc/passwd" }), "start image"),
        (json!({ "prompt": "x", "init_image": BASE64_STANDARD.encode("text") }), "start image"),
        (json!({ "prompt": "x", "init_image": png, "strength": 1.1 }), "strength"),
        (json!({ "prompt": "x", "mask_image": mask(1024, 1024) }), "needs a start image"),
        (json!({ "prompt": "x", "init_image": png, "mask_image": mask(512, 1024) }), "size of the new image"),
        (json!({ "prompt": "x", "init_image": png, "mask_image": png }), "size of the new image"),
        (json!({ "prompt": "x", "init_image": png, "mask_image": "?" }), "damaged"),
    ] {
        let result = check(wrong.clone());
        assert!(result.as_ref().is_err_and(|e| e.to_string().contains(expected)), "{wrong}: {result:?}");
    }
    assert!(serde_json::from_value::<ImageRequest>(json!({ "prompt": "x", "lora": [] })).is_err());

    // Some models only work with their own number of steps
    let request: ImageRequest = serde_json::from_value(json!({ "prompt": "x", "reference_images": [png, png] })).unwrap();
    assert!(build_request(&request, 1, &options()).unwrap_err().to_string().contains("0 reference images"));
    let able = Options { max_references: 2, ..options() };
    assert_eq!(build_request(&request, 1, &able).unwrap()["ref_images"], json!([png, png]));
    let text = ImageRequest { reference_images: vec![BASE64_STANDARD.encode("text")], ..request };
    assert!(build_request(&text, 1, &able).unwrap_err().to_string().contains("PNG, JPEG or WebP"));

    let fixed = Options { fixed_steps: true, ..options() };
    let request = serde_json::from_value(json!({ "prompt": "x", "steps": 9 })).unwrap();
    assert_eq!(build_request(&request, 1, &fixed).unwrap()["sample_params"]["sample_steps"], 24);
}

#[tokio::test]
async fn video_node_answers_encrypted_requests() {
    let dir = tempfile::tempdir().unwrap();
    let manager = Arc::new(NodeManager::new(dir.path().into(), true, None));
    let mut browser = Browser::connect(&manager, "video", "video", None).await;
    let (parts, _) = browser.ask(json!({ "image_options": true }), true).await;
    let video = &parts[0]["options"]["video"];
    assert_eq!(video["max_seconds"], video["seconds"], "guests get shorter videos");

    let (parts, seen) = browser.ask(json!({ "video": { "prompt": "a secret fox" } }), false).await;
    assert!(image(&parts).starts_with(b"\x1a\x45\xdf\xa3"), "WebM");
    assert!(parts.iter().any(|p| p["image"]["format"] == "webm"));
    assert!(!json!(seen).to_string().contains("secret"));

    for wrong in [json!({ "image": { "prompt": "x" } }), json!({ "video": { "prompt": "x", "output": "/etc" } }), json!({})] {
        let (parts, _) = browser.ask(wrong, false).await;
        assert!(!error(&parts).is_empty());
    }
}

#[tokio::test]
async fn results_wait_for_browsers_that_come_back() {
    let dir = tempfile::tempdir().unwrap();
    let manager = Arc::new(NodeManager::new(dir.path().into(), true, None));
    let mut browser = Browser::connect(&manager, "image", "image", None).await;
    let job = "0123456789abcdef0123456789abcdef";
    // The browser is gone right after it asked
    let (id, ..) = browser.send(json!({ "image": { "prompt": "x", "seed": 7 }, "job": job }), false).await;
    let cancel = json!({ "client_id": id, "type": "cancel" }).to_string();
    tokio::time::sleep(Duration::from_millis(50)).await;
    browser.socket.send(Message::Text(cancel)).await.unwrap();

    let (parts, _) = browser.ask(json!({ "job": job }), false).await;
    assert!(image(&parts).starts_with(b"RIFF"));
    assert!(parts.iter().any(|p| p["image"]["seed"] == 7));
    assert!(parts.iter().filter(|p| p.get("progress").is_some()).all(|p| p["progress"]["kept"] == true));
    // Again, for example if the connection was lost while it was sent. Asking twice does not create it twice.
    for again in [json!({ "job": job }), json!({ "image": { "prompt": "x", "seed": 8 }, "job": job })] {
        let (parts, _) = browser.ask(again, false).await;
        assert!(parts.iter().any(|p| p["image"]["seed"] == 7));
    }
    browser.ask(json!({ "job": job, "forget": true }), false).await;
    for wrong in [json!({ "job": job }), json!({ "job": "" })] {
        let (parts, _) = browser.ask(wrong, false).await;
        assert!(error(&parts).contains("no longer has"));
    }
    let (parts, _) = browser.ask(json!({ "image": { "prompt": "x" }, "job": "short" }), false).await;
    assert!(error(&parts).contains("ID"));

    // Without an ID, nothing says that it is kept
    let (parts, _) = browser.ask(json!({ "image": { "prompt": "x" } }), false).await;
    assert!(parts.iter().all(|p| p["progress"].get("kept").is_none()));
}

#[tokio::test(start_paused = true)]
async fn forgets_and_stops_jobs() {
    use yume_engine::jobs::{Jobs, State, KEEP};
    use yume_engine::sd_manager::Image;
    let jobs = Jobs::default();
    let (a, b) = ("a".repeat(32), "b".repeat(32));
    let done = Image { format: "webp", data: vec![1], seed: 1, generation_ms: 1 };
    let mut state = jobs.start(&a, |_| async move { Ok(done) }).unwrap();
    state.changed().await.unwrap();
    assert!(matches!(&*state.borrow(), State::Finished(Ok(_))));
    tokio::time::sleep(KEEP - Duration::from_secs(1)).await;
    assert!(jobs.find(&a).is_ok());
    tokio::time::sleep(Duration::from_secs(2)).await;
    assert!(jobs.find(&a).is_err());

    let mut endless = jobs.start(&b, |_| std::future::pending()).unwrap();
    tokio::time::sleep(KEEP * 2).await;
    assert!(jobs.find(&b).is_ok(), "running jobs stay");
    jobs.remove(&b);
    assert!(endless.changed().await.is_err(), "stopped");
}

#[test]
fn video_requests_are_checked_and_rebuilt() {
    let model = image_models::recommend_video();
    let options = Options { defaults: model.defaults, video: model.video.clone(), ..options() };
    let build = |value: Value| {
        build_video_request(&serde_json::from_value::<VideoRequest>(value).unwrap(), 7, &options)
    };
    let format = model.video.unwrap();
    let body = build(json!({ "prompt": " a fox " })).unwrap();
    assert_eq!((&body["prompt"], &body["seed"]), (&json!("a fox"), &json!(7)));
    assert_eq!(body["video_frames"].as_u64().unwrap() % u64::from(format.frame_step), 1);
    assert_eq!(body["output_format"], "webm");
    let upright = build(json!({ "prompt": "x", "width": format.height, "height": format.width, "seconds": 1 })).unwrap();
    assert_eq!(upright["width"], format.height);

    let png = BASE64_STANDARD.encode(b"\x89PNG\r\n\x1a\n");
    let body = build(json!({ "prompt": "x", "start_image": png, "end_image": png })).unwrap();
    assert_eq!((&body["init_image"], &body["end_image"]), (&json!(png), &json!(png)));
    let large = BASE64_STANDARD.encode([b"\x89PNG\r\n\x1a\n".as_slice(), &[0; 1_000_000]].concat());
    for wrong in [
        json!({ "prompt": " " }), json!({ "prompt": "x".repeat(2001) }), json!({ "prompt": "x", "seconds": 0 }),
        json!({ "prompt": "x", "seconds": 60 }), json!({ "prompt": "x", "width": 833 }),
        json!({ "prompt": "x", "width": 1536, "height": 1536 }), json!({ "prompt": "x", "width": 32 }),
        json!({ "prompt": "x", "end_image": png }), json!({ "prompt": "x", "start_image": "eA==" }),
        json!({ "prompt": "x", "start_image": large }),
    ] {
        assert!(build(wrong.clone()).is_err(), "{}", wrong.to_string().chars().take(80).collect::<String>());
    }
    // Image nodes have no video format
    assert!(build_video_request(&VideoRequest { prompt: "x".into(), ..Default::default() }, 1, &Options::default()).is_err());
}

#[test]
fn image_model_sources() {
    for model in image_models::videos() {
        let spec = Spec::parse(&model.source).unwrap();
        assert_eq!((&spec.video, &spec.sigmas), (&model.video, &model.sigmas));
        let format = model.video.as_ref().unwrap();
        assert_eq!(format.frames(format.max_seconds) % format.frame_step, 1);
        let files = &model.files;
        assert!(files.text_encoder.is_some() != files.t5xxl.is_some());
        for file in [&files.diffusion, &files.text_encoder, &files.t5xxl, &files.connectors, &files.vae].into_iter().flatten() {
            assert!(image_models::remote_file(file).unwrap().is_some());
        }
        let options = Options { defaults: model.defaults.clone(), video: model.video.clone(), ..Options::default() };
        let request = VideoRequest { prompt: "x".into(), ..Default::default() };
        let body = build_video_request(&request, 1, &options).unwrap();
        assert_eq!(body["sample_params"]["scheduler"].as_str(), model.defaults.scheduler.as_deref());
        assert_eq!(body["vae_tiling_params"]["enabled"] == true, format.vae_tiles);
    }
    for model in image_models::all() {
        assert!(!model.categories.is_empty());
        assert!(model.categories.iter().all(|c| image_models::CATEGORIES.contains(&c.as_str())), "{}", model.id);
        assert!(image_models::PROMPT_STYLES.contains(&model.prompt_style.as_str()));
        assert_eq!(model.source, format!("image:{}", model.id));
        let spec = Spec::parse(&model.source).unwrap();
        assert_eq!((&spec.files, &spec.defaults), (&model.files, &model.defaults));
        for file in [&model.files.diffusion, &model.files.text_encoder, &model.files.vae] {
            assert!(image_models::remote_file(file.as_ref().unwrap()).unwrap().is_some());
        }
    }
    // Files with the same name must not replace each other
    let paths: std::collections::HashSet<_> =
        image_models::all().iter().map(|m| image_models::remote_file(m.files.vae.as_ref().unwrap()).unwrap().unwrap().1).collect();
    assert_eq!(paths.len(), image_models::all().len());

    let own = Spec::parse("path:/models/my model=v2.safetensors;loras=path:/loras;steps=30;guidance=6;sampler=dpm++2m;scheduler=karras;kind=sdxl");
    let own = own.unwrap();
    assert_eq!(own.files.checkpoint.as_deref(), Some("path:/models/my model=v2.safetensors"));
    assert_eq!(own.lora_dir.as_deref(), Some(Path::new("/loras")));
    assert_eq!((own.defaults.steps, own.defaults.guidance), (30, 6.0));
    assert_eq!(own.defaults.size, 1024);
    for (source, count) in [
        ("image:flux2-klein-4b", 4),
        ("image:z-image-turbo", 0),
        ("path:/flux2/sdxl.safetensors", 0),
        ("diffusion=path:/qwen-image-2.1-turbo-Q6_K.gguf", 0),
        ("diffusion=path:/qwen-image-2.1-turbo-Q6_K.gguf;vision=path:/mmproj.gguf", 4),
        ("diffusion=hf:a/b/Qwen_Image_Edit-2509.gguf;vision=path:/mmproj.gguf", 4),
        ("path:/renamed.safetensors;references=1", 1),
    ] {
        assert_eq!(Spec::parse(source).unwrap().max_references(), count, "{source}");
    }
    assert_eq!(Spec::parse("path:/sd15;size=512").unwrap().defaults.size, 512);
    assert_eq!(Spec::parse("path:/sd15;size=500").unwrap().defaults.size, 512, "the nearest one that works");
    let parts = Spec::parse("diffusion=hf:a/b/c.gguf;text_encoder=path:/t.gguf;vae=path:/v.safetensors;steps=8;guidance=1").unwrap();
    assert_eq!(parts.files.diffusion.as_deref(), Some("hf:a/b/c.gguf"));
    for wrong in ["", "image:unknown", "steps=5", "path:/a;steps=0", "path:/a;steps=many", "path:/a;guidance=NaN", "path:/a;output=/etc", "path:/a;size=1536"] {
        assert!(Spec::parse(wrong).is_err(), "{wrong}");
    }
    for wrong in ["hf:a/b", "hf:../../x/y", "hf:a/b/../../../c"] {
        assert!(image_models::remote_file(wrong).is_err(), "{wrong}");
    }

    let system = |gpu| yume_engine::hardware::System { gpu: None, gpu_memory_gb: gpu, ram_gb: 32.0, free_disk_gb: None };
    let model = image_models::recommend();
    assert_eq!(image_models::fit(&model, &system(Some(8.0))), Fit::Good);
    assert_eq!(image_models::fit(&model, &system(Some(4.0))), Fit::Slow);
}

fn safetensors(path: &Path, header: Value) {
    let header = header.to_string();
    std::fs::write(path, [&(header.len() as u64).to_le_bytes(), header.as_bytes()].concat()).unwrap();
}

#[test]
fn only_fitting_loras_are_offered() {
    let dir = tempfile::tempdir().unwrap();
    let file = |name: &str| dir.path().join(name);
    safetensors(&file("Anime.safetensors"), json!({ "__metadata__": { "ss_base_model_version": "sdxl_1.0" } }));
    safetensors(&file("pixel.safetensors"), json!({ "__metadata__": { "ss_base_model_version": "zimage" } }));
    safetensors(&file("mystery.safetensors"), json!({}));
    std::fs::write(file("notes.txt"), "x").unwrap();
    std::fs::write(file("broken.safetensors"), "x").unwrap();
    let names = |kind| image_models::loras(dir.path(), kind).into_iter().map(|l| l.name).collect::<Vec<_>>();
    assert_eq!(names(Some("sdxl")), ["Anime", "broken", "mystery"]);
    assert_eq!(names(Some("z-image")), ["broken", "mystery", "pixel"]);
    assert_eq!(names(None).len(), 4);
    assert!(image_models::loras(&file("missing"), None).is_empty());
    // The file name with its ending stays on the computer
    assert!(!serde_json::to_string(&image_models::loras(dir.path(), None)).unwrap().contains(".safetensors"));

    safetensors(&file("model.safetensors"), json!({ "conditioner.embedders.1.model.x": {} }));
    assert_eq!(image_models::kind_of_file(&file("model.safetensors")).as_deref(), Some("sdxl"));
}

#[test]
fn only_the_expected_program_is_unpacked() {
    use std::io::Write;
    let dir = tempfile::tempdir().unwrap();
    let (archive, target) = (dir.path().join("a.zip"), dir.path().join("sd").join("release"));
    std::fs::create_dir(dir.path().join("sd")).unwrap();
    let mut zip = zip::ZipWriter::new(std::fs::File::create(&archive).unwrap());
    zip.start_file("sd-server", zip::write::SimpleFileOptions::default()).unwrap();
    zip.write_all(b"program").unwrap();
    zip.finish().unwrap();
    assert!(sd_installer::unpack(&archive, &"0".repeat(64), &target).is_err());
    assert!(!target.exists());
    let hash = hex::encode(Sha256::digest(std::fs::read(&archive).unwrap()));
    sd_installer::unpack(&archive, &hash, &target).unwrap();
    assert_eq!(std::fs::read(target.join("sd-server")).unwrap(), b"program");

    for (os, arch) in [("linux", "x86_64"), ("windows", "x86_64"), ("macos", "aarch64")] {
        assert_eq!(sd_installer::release_file(os, arch).unwrap().1.len(), 64);
    }
    assert!(sd_installer::release_file("linux", "aarch64").is_none());
}

/// Installs the real programs. YUME_TEST_IMAGE is the source of an image model, YUME_TEST_TEXT the path
/// of a text model. With a small YUME_GPU_MEMORY_GB, the two have to take turns.
#[tokio::test]
#[ignore]
async fn live_image_and_chat_on_one_card() {
    tracing_subscriber::fmt().with_test_writer().try_init().ok();
    let dir = tempfile::tempdir().unwrap();
    let manager = Arc::new(NodeManager::new(dir.path().into(), false, None));
    let started = Instant::now();
    let lap = |what: &str| println!("{:6.1}s  {what}", started.elapsed().as_secs_f64());

    let mut images = Browser::connect(&manager, "images", "image", std::env::var("YUME_TEST_IMAGE").ok()).await;
    lap("image node ready");
    let (parts, _) = images.ask(json!({ "image_options": true }), false).await;
    let loras = parts[0]["options"]["loras"].as_array().unwrap().clone();
    println!("{} samplers, {} LoRAs", parts[0]["options"]["samplers"].as_array().unwrap().len(), loras.len());
    let request = json!({ "image": { "prompt": "no humans, scenery, fox, forest, sunrise", "seed": 42, "width": 768, "height": 768 } });
    let (parts, seen) = images.ask(request.clone(), false).await;
    let first = image(&parts);
    lap("first image");
    println!("{:?}", parts.iter().filter_map(|p| p.get("progress")).map(|p| format!("{}{}", p["stage"], p["step"])).collect::<Vec<_>>());
    println!("{}", seen.iter().find(|m| m["type"] == "stats").unwrap());
    if let Ok(path) = std::env::var("YUME_TEST_OUTPUT") {
        std::fs::write(path, &first).unwrap();
    }

    // A cancelled image does not hold up the next one
    let mut long = request.clone();
    long["image"]["width"] = json!(1024);
    long["image"]["height"] = json!(1536);
    long["image"]["seed"] = json!(1);
    let (id, ..) = images.send(long, false).await;
    tokio::time::sleep(Duration::from_millis(1500)).await;
    images.socket.send(Message::Text(json!({ "type": "cancel", "client_id": id }).to_string())).await.unwrap();
    lap("cancelled");
    let again = image(&images.ask(request.clone(), false).await.0);
    lap("second image");
    assert_eq!(first, again, "the same seed creates the same image");

    if let Ok(text) = std::env::var("YUME_TEST_TEXT") {
        let chat = json!({ "messages": [{ "role": "user", "content": "Say hello" }] });
        let mut texts = Browser::connect(&manager, "text", "llm", Some(format!("path:{text}"))).await;
        lap("text node ready");
        for round in 0..2 {
            let (parts, _) = texts.ask(chat.clone(), false).await;
            assert!(parts.iter().any(|p| p["text"].as_str().is_some_and(|t| !t.is_empty())), "{parts:?}");
            lap(&format!("reply {round}"));
            image(&images.ask(request.clone(), false).await.0);
            lap(&format!("image {round}"));
        }
        // Both at once must not deadlock or stop each other
        let (reply, picture) = tokio::join!(texts.ask(chat.clone(), false), images.ask(request.clone(), false));
        assert!(reply.0.iter().all(|p| p.get("error").is_none()), "{:?}", reply.0);
        image(&picture.0);
        lap("both at once");
        assert_eq!(manager.list_nodes().await.len(), 2, "stopping a program on purpose is not a crash");
    }
    if std::env::var("YUME_IDLE_MINUTES").is_ok_and(|m| m == "1") {
        tokio::time::sleep(Duration::from_secs(62)).await;
        lap("idle for a minute");
        let status = loop {
            let message = next(&mut images.socket).await;
            if message["state"] == "sleeping" {
                break message;
            }
        };
        println!("{status}");
        let children = std::fs::read_to_string(format!("/proc/{0}/task/{0}/children", std::process::id())).unwrap_or_default();
        println!("programs of this test that still run: {children:?}");
        image(&images.ask(request, false).await.0);
        lap("woken up");
    }
    manager.stop_all().await;
}

#[tokio::test]
async fn paused_node_says_so_and_still_tells_what_it_can_do() {
    let dir = tempfile::tempdir().unwrap();
    let manager = Arc::new(NodeManager::new(dir.path().into(), true, None));
    let mut browser = Browser::connect(&manager, "images", "image", None).await;
    manager.pause(Some(120)).await.unwrap();
    let (parts, _) = browser.ask(json!({ "image": { "prompt": "fox" } }), true).await;
    assert_eq!(error(&parts), "The owner of this node paused it. It is available again in about 2 h.");
    let (parts, _) = browser.ask(json!({ "image_options": true }), false).await;
    assert_eq!(parts[0]["options"]["defaults"]["steps"], 4);
    manager.resume().await.unwrap();
    image(&browser.ask(json!({ "image": { "prompt": "fox" } }), true).await.0);
}

#[test]
fn masks_get_soft_edges() {
    use yume_engine::soft_mask::{has_fixed_size, inputs, probe, soften};
    // What sd-server returned for a small image with one step
    let script = include_str!("../testdata/inpaint.dgl");
    let body = json!({
        "width": 1024, "height": 768, "sample_params": { "sample_steps": 20 }, "init_image": "aQ==", "mask_image": "bQ==", "ref_images": ["cg=="]
    });
    assert!(!has_fixed_size(script));
    assert!(has_fixed_size(&script.replace("    model = base_model", "    reference = size(320, 256)")));
    assert_eq!(probe(&body, false)["sample_params"]["sample_steps"], 1);
    assert_eq!((&probe(&body, false)["width"], &probe(&body, true)["width"]), (&json!(320), &json!(1024)));

    let soft = soften(script, &body, 90).unwrap();
    for line in [
        "    steps = 20", "    width = 1024", "    height = 768", "    input_mask = image::decode(input_mask_file)",
        "    return image::encode(image::to_u8(image), format = \"webp\", quality = 90, metadata = \"\")",
    ] {
        assert!(soft.lines().any(|l| l == line), "{line}");
    }
    assert!(!soft.contains("threshold = 0.5)"));
    // The area grows, and the last part ends in the variable that the rest of the script uses
    let samples: Vec<&str> = soft.lines().filter(|l| l.contains(" = sample(")).collect();
    assert_eq!(samples.len(), 8);
    assert!(samples[0].starts_with("    latent_0 = sample(start, ") && samples[7].starts_with("    latent = sample(latent_6, "));
    assert!(samples[0].ends_with("threshold = 0.9375))") && samples[7].ends_with("threshold = 0.0625))"));
    assert_eq!(inputs(&body)["reference_0_file"], json!({ "type": "bytes", "value": "cg==" }));

    // A prompt cannot add to the script, and an unknown script is left alone
    let tricky = script.replace("a wooden barrel", "x\\n    steps = 1\\nfn main(a) {\\n");
    assert_eq!(soften(&tricky, &body, 90).unwrap().lines().filter(|l| l.starts_with("    steps = 20")).count(), 1);
    assert!(soften(&script.replace("denoise_mask = mask_latent", "denoise_mask = other"), &body, 90).is_none());
    assert!(soften(&script.replace(", threshold = 0.5)", ", threshold = 0.4)"), &body, 90).is_none());
    assert!(soften("", &body, 90).is_none());
}

/// Needs SD_SERVER_PATH, YUME_TEST_IMAGE (a model), YUME_TEST_START and YUME_TEST_MASK (files of 1024 x 1024)
#[tokio::test]
#[ignore]
async fn live_soft_mask() {
    tracing_subscriber::fmt().with_test_writer().try_init().ok();
    let dir = tempfile::tempdir().unwrap();
    let manager = Arc::new(NodeManager::new(dir.path().into(), false, None));
    let mut browser = Browser::connect(&manager, "images", "image", std::env::var("YUME_TEST_IMAGE").ok()).await;
    let options = browser.ask(json!({ "image_options": true }), false).await.0[0]["options"].clone();
    assert_eq!(options["soft_masks"], true);
    let file = |name: &str| BASE64_STANDARD.encode(std::fs::read(std::env::var(name).unwrap()).unwrap());
    let request = json!({
        "prompt": "a wooden barrel with apples on the mossy ground in a misty forest", "seed": 42, "width": 1024, "height": 1024,
        "init_image": file("YUME_TEST_START"), "mask_image": file("YUME_TEST_MASK"), "strength": 0.95, "soft_mask": true
    });
    for with_reference in [false, true, false] {
        let mut request = request.clone();
        if with_reference && options["max_references"].as_u64() > Some(0) {
            request["reference_images"] = json!([request["init_image"]]);
        }
        let started = Instant::now();
        let (parts, _) = browser.ask(json!({ "image": request }), false).await;
        let data = image(&parts);
        println!("reference {with_reference}: {:.1} s, {:?}", started.elapsed().as_secs_f64(),
            parts.iter().filter_map(|p| p.get("progress")).map(|p| format!("{}{}", p["stage"].as_str().unwrap(), p["step"])).collect::<Vec<_>>());
        std::fs::write(format!("{}-{with_reference}.webp", std::env::var("YUME_TEST_OUTPUT").unwrap()), data).unwrap();
    }
    manager.stop_all().await;
}
