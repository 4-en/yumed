//! Other programs: from the local address to the relay, and from a node to its model.

use aes_gcm::{aead::{Aead, Payload}, Aes256Gcm, KeyInit, Nonce};
use axum::{body::Body, extract::State, http::{Request, StatusCode}, response::IntoResponse, routing::{get, post}, Json, Router};
use serde_json::{json, Value};
use std::sync::{Arc, Mutex};
use yume_engine::access::Access;
use yume_engine::e2ee::{encode, hash_public_key, unix_now, Envelope, NodeIdentity};
use yume_engine::completions::{self, Refused};
use yume_engine::llama_manager::{LlamaManager, ReplyPart};
use yume_engine::local_server::build_router;
use yume_engine::node_manager::NodeManager;
use yume_engine::local_server::ConnectPayload;

struct Relay {
    node: NodeIdentity,
    /// What the node says, and what it was asked
    parts: Mutex<Vec<Value>>,
    asked: Mutex<Vec<Value>>,
    is_cut_off: Mutex<bool>,
    is_down: Mutex<bool>,
    has_opted_out: Mutex<bool>,
}

async fn serve(router: Router) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap().to_string();
    tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    address
}

fn is_known(request: &axum::http::HeaderMap) -> bool {
    request.get("authorization").is_some_and(|h| h == "Bearer yk_right")
}

async fn nodes(State(relay): State<Arc<Relay>>, headers: axum::http::HeaderMap) -> impl IntoResponse {
    if *relay.is_down.lock().unwrap() {
        return (StatusCode::BAD_GATEWAY, Json(json!(null)));
    }
    if !is_known(&headers) {
        return (StatusCode::UNAUTHORIZED, Json(json!({ "detail": "no" })));
    }
    let trusted = json!({ "node-1": { "key": hash_public_key(&relay.node.public_key()).unwrap(), "own": true }, "node-2": { "key": "x", "own": true } });
    let cipher = Aes256Gcm::new_from_slice(&[7; 32]).unwrap();
    let blob = cipher.encrypt(Nonce::from_slice(&[1; 12]), Payload { msg: trusted.to_string().as_bytes(), aad: b"yume/api-nodes/v1\0access\03" });
    let node = |id: &str, name: &str, online: bool| json!({ "id": id, "name": name, "owner_username": "me", "is_online": online,
        "supports_api": true, "public_key": relay.node.public_key() });
    (StatusCode::OK, Json(json!({
        "version": 3, "encrypted_nodes": format!("{}.{}", encode(&[1; 12]), encode(&blob.unwrap())),
        "nodes": match *relay.has_opted_out.lock().unwrap() {
            false => vec![node("node-1", "My Node", true), node("node-2", "Off", false)],
            true => vec![node("node-2", "Off", false)],
        },
    })))
}

async fn stream(State(relay): State<Arc<Relay>>, headers: axum::http::HeaderMap, Json(body): Json<Value>) -> String {
    assert!(is_known(&headers) && body["engine_id"] == "node-1");
    let envelope: Envelope = serde_json::from_value(body["envelope"].clone()).unwrap();
    let (request, mut reply) = relay.node.open_request(&envelope, unix_now()).unwrap();
    relay.asked.lock().unwrap().push(request.completion.unwrap());
    let mut events = vec![json!({ "type": "start" })];
    for part in relay.parts.lock().unwrap().iter() {
        events.push(match part["error"].as_str() {
            Some(error) => reply.error("c", error, part["status"].as_u64().map(|s| s as u16)).unwrap(),
            None => reply.chunks("c", part.as_array().unwrap()).unwrap(),
        });
    }
    if !*relay.is_cut_off.lock().unwrap() {
        events.push(reply.done("c").unwrap());
    }
    // As a relay that wants to hide something could say
    events.push(json!({ "type": "end" }));
    events.iter().map(|event| format!("data: {event}\n\n: waiting\n\n")).collect()
}

struct Setup {
    relay: Arc<Relay>,
    url: String,
    key: String,
    dir: tempfile::TempDir,
    manager: Arc<NodeManager>,
}

async fn setup(relay_key: &str) -> Setup {
    let node = NodeIdentity::from_private_key(&[9; 32], "node-1").unwrap();
    let relay = Arc::new(Relay { node, parts: Default::default(), asked: Default::default(), is_cut_off: Default::default(), is_down: Default::default(), has_opted_out: Default::default() });
    let router = Router::new().route("/api/access/nodes", get(nodes)).route("/api/access/stream", post(stream)).with_state(relay.clone());
    let address = serve(router).await;
    let dir = tempfile::tempdir().unwrap();
    let command = json!({ "id": "access", "key": relay_key, "secret": encode(&[7; 32]), "relay": format!("ws://{address}") });
    let access = Access::from_command(&format!("yu1_{}", encode(command.to_string().as_bytes())), dir.path()).unwrap();
    access.save(dir.path()).unwrap();
    let manager = Arc::new(NodeManager::new(dir.path().to_path_buf(), true, None));
    let url = format!("http://{}", serve(build_router(Arc::clone(&manager), &[]).unwrap()).await);
    Setup { relay, url, key: access.local_key, dir, manager }
}

impl Setup {
    async fn ask(&self, body: Value) -> (u16, String) {
        let request = reqwest::Client::new().post(format!("{}/v1/chat/completions", self.url)).bearer_auth(&self.key).json(&body);
        let response = request.send().await.unwrap();
        (response.status().as_u16(), response.text().await.unwrap())
    }
}

fn delta(delta: Value) -> Value {
    json!({ "choices": [{ "index": 0, "delta": delta, "finish_reason": null }] })
}

#[tokio::test]
async fn answers_programs_in_their_format() {
    let setup = setup("yk_right").await;
    *setup.relay.parts.lock().unwrap() = vec![
        json!([delta(json!({ "role": "assistant", "content": null })), delta(json!({ "reasoning_content": "Hm" }))]),
        json!([delta(json!({ "content": "Hel" })), delta(json!({ "content": "lo ü" }))]),
        json!([
            delta(json!({ "tool_calls": [{ "index": 0, "id": "a", "function": { "name": "f", "arguments": "{\"x\"" } }] })),
            delta(json!({ "tool_calls": [{ "index": 0, "function": { "arguments": ":1}" } }] })),
            delta(json!({ "tool_calls": [{ "index": 1, "id": "b", "function": { "name": "g", "arguments": "{}" } }] })),
        ]),
        json!([{ "choices": [{ "index": 0, "delta": {}, "finish_reason": "tool_calls" }] }]),
        json!([{ "choices": [], "usage": { "prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3 } }]),
    ];
    let body = json!({ "model": "my-node", "messages": [{ "role": "user", "content": "Hi" }], "temperature": 0, "tools": [1] });
    let (status, text) = setup.ask(body.clone()).await;
    let answer: Value = serde_json::from_str(&text).unwrap();
    assert_eq!((status, &answer["object"], &answer["model"]), (200, &json!("chat.completion"), &json!("my-node")));
    assert!(answer["id"].as_str().unwrap().starts_with("chatcmpl-"));
    assert_eq!(answer["usage"]["total_tokens"], 3);
    assert_eq!(answer["choices"], json!([{ "index": 0, "finish_reason": "tool_calls", "logprobs": null, "message": {
        "role": "assistant", "content": "Hello ü", "reasoning_content": "Hm", "tool_calls": [
            { "id": "a", "type": "function", "function": { "name": "f", "arguments": "{\"x\":1}" } },
            { "id": "b", "type": "function", "function": { "name": "g", "arguments": "{}" } },
        ],
    } }]));
    assert_eq!(setup.relay.asked.lock().unwrap()[0], json!({ "messages": body["messages"], "temperature": 0, "tools": [1] }));

    for wants_usage in [false, true] {
        let mut body = body.clone();
        body["stream"] = json!(true);
        body["stream_options"] = json!({ "include_usage": wants_usage });
        let (status, text) = setup.ask(body).await;
        let events: Vec<&str> = text.lines().filter_map(|line| line.strip_prefix("data: ")).collect();
        assert_eq!((status, events.len(), *events.last().unwrap()), (200, 9 + wants_usage as usize, "[DONE]"));
        let chunks: Vec<Value> = events[..events.len() - 1].iter().map(|e| serde_json::from_str(e).unwrap()).collect();
        assert!(chunks.iter().all(|c| c["object"] == "chat.completion.chunk" && c["id"] == chunks[0]["id"] && c["model"] == "my-node"));
        assert_eq!(chunks[2]["choices"][0]["delta"]["content"], "Hel");
        assert_eq!(chunks.iter().any(|c| c["usage"]["total_tokens"] == 3), wants_usage);
    }
}

#[tokio::test]
async fn explains_what_went_wrong() {
    let setup = setup("yk_right").await;
    let ask = |model: &str, stream: bool| json!({ "model": model, "stream": stream, "messages": [{ "role": "user", "content": "Hi" }] });
    let message = |text: &str| serde_json::from_str::<Value>(text).unwrap()["error"]["message"].as_str().unwrap().to_string();

    let (status, text) = setup.ask(ask("gpt-4o", false)).await;
    assert!(status == 404 && message(&text).contains("my-node, off"), "{text}");
    let (status, text) = setup.ask(ask("off", false)).await;
    assert!(status == 503 && message(&text).contains("offline"), "{text}");
    assert_eq!(setup.ask(json!({ "messages": [] })).await.0, 400);
    let mut large = ask("my-node", false);
    large["messages"][0]["content"] = json!("x".repeat(3_000_000));
    assert_eq!(setup.ask(large).await.0, 413);
    assert!(setup.relay.asked.lock().unwrap().is_empty());

    // From the node, before there is any text
    *setup.relay.parts.lock().unwrap() = vec![json!({ "error": "Too long", "status": 400 })];
    for stream in [false, true] {
        let (status, text) = setup.ask(ask("my-node", stream)).await;
        assert_eq!((status, message(&text).as_str()), (400, "Too long"));
    }
    // And after some. A program must notice that the answer is not complete.
    *setup.relay.parts.lock().unwrap() = vec![json!([delta(json!({ "content": "Hel" }))])];
    *setup.relay.is_cut_off.lock().unwrap() = true;
    let (status, text) = setup.ask(ask("my-node", false)).await;
    assert!(status == 502 && message(&text).contains("cut off"), "{text}");
    let (status, text) = setup.ask(ask("my-node", true)).await;
    assert!(status == 200 && text.contains("Hel") && text.contains("cut off") && !text.contains("[DONE]"), "{text}");
}

#[tokio::test]
async fn only_programs_with_the_key_get_in() {
    let setup = setup("yk_right").await;
    let get = |key: &str, headers: &[(&str, &str)]| {
        let mut request = reqwest::Client::new().get(format!("{}/v1/models", setup.url)).bearer_auth(key);
        for (name, value) in headers {
            request = request.header(*name, *value);
        }
        async move { request.send().await.unwrap() }
    };
    let response = get(&setup.key, &[]).await;
    let models: Value = response.json().await.unwrap();
    assert_eq!(models["data"].as_array().unwrap().iter().map(|m| m["id"].as_str().unwrap()).collect::<Vec<_>>(), ["my-node", "off"]);
    // The version is remembered, but nothing else changes
    let saved = Access::load(setup.dir.path()).unwrap().unwrap();
    assert!(format!("{saved:?}").contains("version: 3") && saved.local_key == setup.key);

    assert_eq!(get("", &[]).await.status(), 401);
    assert_eq!(get("yk_right", &[]).await.status(), 401);
    assert_eq!(get(&setup.key, &[("host", "evil.example")]).await.status(), 403);
    for (origin, is_allowed) in [
        ("app://obsidian.md", true), ("http://localhost:3000", true), ("http://127.0.0.1", true),
        ("https://example.com", false), ("http://localhost.example.com", false), ("https://yume.host", false),
    ] {
        let response = get(&setup.key, &[("origin", origin)]).await;
        assert_eq!(response.headers().contains_key("access-control-allow-origin"), is_allowed, "{origin}");
    }
    // The key is for programs, and does not open the rest to websites
    let control = reqwest::Client::new().get(format!("{}/api/nodes", setup.url)).header("origin", "app://obsidian.md").send().await.unwrap();
    assert_eq!(control.status(), 403);

    Access::remove(setup.dir.path()).unwrap();
    assert_eq!(get(&setup.key, &[]).await.status(), 401);
}

#[tokio::test]
async fn says_when_the_access_was_removed() {
    let setup = setup("yk_removed").await;
    let (status, text) = setup.ask(json!({ "model": "my-node", "messages": [] })).await;
    assert!(status == 502 && text.contains("no longer connected"), "{text}");
}

#[tokio::test]
async fn nodes_on_this_computer_need_no_relay() {
    let setup = setup("yk_right").await;
    let ask = |model: &str, stream: bool| json!({ "model": model, "stream": stream, "messages": [{ "role": "user", "content": "Hi" }] });
    // Without a list, nobody knows whether the node allows this
    *setup.relay.is_down.lock().unwrap() = true;
    let node = ConnectPayload {
        node_id: "node-1".into(), token: "t".into(), relay_url: Some("ws://127.0.0.1:9".into()), model_source: None,
        model_name: None, node_type: None, pairing_secret: None, storage: None,
    };
    setup.manager.connect(node).await.unwrap();
    assert_eq!(setup.ask(ask("my-node", false)).await.0, 504);

    for is_down in [false, true] {
        *setup.relay.is_down.lock().unwrap() = is_down;
        let (status, text) = setup.ask(ask("my-node", false)).await;
        assert!(status == 200 && text.contains("Pong: Hi"), "{text}");
        let (status, text) = setup.ask(ask("my-node", true)).await;
        assert!(status == 200 && text.contains("Pong: ") && text.trim_end().ends_with("data: [DONE]"), "{text}");
        // More than the relay would take
        let mut large = ask("my-node", false);
        large["messages"][0]["content"] = json!("x".repeat(9_000_000));
        assert_eq!(setup.ask(large).await.0, 200);
    }
    let (status, text) = setup.ask(ask("off", false)).await;
    assert!(status == 503 && text.contains("could not be reached"), "{text}");
    assert!(setup.relay.asked.lock().unwrap().is_empty());

    // The rules for all requests still apply
    let wrong = json!({ "model": "my-node", "messages": [{ "content": "Hi" }], "n": 2 });
    assert_eq!(setup.ask(wrong).await.0, 400);
    setup.manager.pause(None).await.unwrap();
    let (status, text) = setup.ask(ask("my-node", false)).await;
    assert!(status == 502 && text.to_lowercase().contains("paused"), "{text}");
    setup.manager.resume().await.unwrap();

    // And its owner can still change their mind, also for later without the server
    *setup.relay.is_down.lock().unwrap() = false;
    *setup.relay.has_opted_out.lock().unwrap() = true;
    assert_eq!(setup.ask(ask("my-node", false)).await.0, 404);
    *setup.relay.is_down.lock().unwrap() = true;
    assert_eq!(setup.ask(ask("my-node", false)).await.0, 404);
}

#[tokio::test]
async fn passes_the_answer_of_the_model_on() {
    async fn model(State(asked): State<Arc<Mutex<Vec<Value>>>>, request: Request<Body>) -> impl IntoResponse {
        let body = axum::body::to_bytes(request.into_body(), 1 << 20).await.unwrap();
        let request: Value = serde_json::from_slice(&body).unwrap();
        let is_long = request["messages"][0]["content"] == "long";
        asked.lock().unwrap().push(request);
        if is_long {
            return (StatusCode::BAD_REQUEST, json!({ "error": { "message": "the request exceeds the available context size" } }).to_string());
        }
        let chunks = [
            json!({ "choices": [{ "index": 0, "delta": { "content": "Hi" }, "finish_reason": null }], "timings": { "x": 1 }, "model": "/home/me/secret.gguf" }),
            json!({ "choices": [], "usage": { "prompt_tokens": 7, "completion_tokens": 1 } }),
        ];
        (StatusCode::OK, chunks.iter().map(|c| format!("data: {c}\n\n")).collect::<String>() + "data: [DONE]\n\n")
    }
    let asked = Arc::new(Mutex::new(Vec::new()));
    let address = serve(Router::new().route("/v1/chat/completions", post(model)).with_state(asked.clone())).await;
    let dir = tempfile::tempdir().unwrap();
    let manager = LlamaManager::new(dir.path().to_path_buf(), Some(format!("http://{address}")), false, None, None);
    let ask = |content: &str| {
        let request = json!({ "messages": [{ "role": "user", "content": content }], "max_tokens": 5, "slot_id": 3 });
        let manager = &manager;
        async move {
            let parts = Mutex::new(Vec::new());
            let usage = completions::stream(manager, &request, |part| {
                parts.lock().unwrap().push(part);
                async { Ok(()) }
            }).await;
            (usage, parts.into_inner().unwrap())
        }
    };
    let (usage, parts) = ask("Hello").await;
    assert_eq!(usage.unwrap().map(|u| (u.input_tokens, u.output_tokens)), Some((7, 1)));
    // Without where the model is on the computer of its owner
    assert_eq!(parts[0], ReplyPart::Chunk(json!({ "choices": [{ "index": 0, "delta": { "content": "Hi" }, "finish_reason": null }] })));
    assert_eq!(parts.len(), 2);
    assert!(asked.lock().unwrap()[0].get("slot_id").is_none() && asked.lock().unwrap()[0]["max_tokens"] == 5);

    let (result, _) = ask("long").await;
    let error = result.unwrap_err();
    assert_eq!(error.downcast_ref::<Refused>().map(|e| e.status), Some(400));
    assert!(error.to_string().contains("context size") && asked.lock().unwrap().len() == 2);
}
