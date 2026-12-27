//! The OpenAI-compatible address for other programs on this computer: `http://localhost:24848/v1`.
//! Requests leave it encrypted for the node that is asked, see `access`. Those for nodes in this yumed do not leave it.

use crate::access::{Access, Node, Reply};
use crate::node_manager::NodeManager;
use crate::completions::{refuse, Refused};
use crate::e2ee::{encode, unix_now};
use axum::{
    extract::{DefaultBodyLimit, State},
    http::{header, request::Parts, HeaderMap, HeaderValue, Method, StatusCode},
    response::{sse::{Event, KeepAlive, Sse}, IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use futures_util::stream;
use rand::RngCore;
use reqwest::Client;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::convert::Infallible;
use std::sync::Arc;
use std::time::Duration;
use tower_http::cors::{AllowOrigin, Any, CorsLayer};

/// The relay takes less, see `access`
const MAX_BODY: usize = 32_000_000;
/// How long to wait for the current list of nodes
const LIST_PATIENCE: Duration = Duration::from_secs(20);
/// The same for a node on this computer, which can also be used without the server
const DIRECT_LIST_PATIENCE: Duration = Duration::from_secs(2);
/// After this, a program gets the start of the answer even if there is no text yet. Many give up without one.
const PATIENCE: Duration = Duration::from_secs(10);

struct Api {
    manager: Arc<NodeManager>,
    http: Client,
}

struct Failure(anyhow::Error);

impl From<anyhow::Error> for Failure {
    fn from(e: anyhow::Error) -> Self {
        Self(e)
    }
}

fn describe(e: &anyhow::Error) -> (StatusCode, Value) {
    let status = e.downcast_ref::<Refused>().and_then(|r| StatusCode::from_u16(r.status).ok()).unwrap_or(StatusCode::BAD_GATEWAY);
    let kind = match status {
        StatusCode::UNAUTHORIZED => "authentication_error",
        _ if status.is_client_error() => "invalid_request_error",
        _ => "server_error",
    };
    (status, json!({ "error": { "message": e.to_string(), "type": kind, "param": null, "code": null } }))
}

impl IntoResponse for Failure {
    fn into_response(self) -> Response {
        let (status, body) = describe(&self.0);
        (status, Json(body)).into_response()
    }
}

/// Programs with a window, such as Obsidian, ask like a website, but from an address of their own. Real websites
/// are not allowed, although they would also need the key.
fn is_program(origin: &HeaderValue, _: &Parts) -> bool {
    let origin = origin.to_str().unwrap_or("http://");
    let host = origin.strip_prefix("https://").or_else(|| origin.strip_prefix("http://"));
    host.is_none_or(|host| {
        let name = host.rsplit_once(':').filter(|(_, port)| port.parse::<u16>().is_ok()).map_or(host, |(name, _)| name);
        ["localhost", "127.0.0.1", "[::1]"].contains(&name)
    })
}

pub fn router(manager: Arc<NodeManager>) -> Router {
    let cors = CorsLayer::new()
        .allow_origin(AllowOrigin::predicate(is_program))
        .allow_methods([Method::GET, Method::POST])
        .allow_headers(Any);
    // Without a limit for the whole answer, which can take many minutes
    let http = Client::builder().connect_timeout(Duration::from_secs(10)).read_timeout(Duration::from_secs(300)).build();
    Router::new()
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(complete))
        .layer(DefaultBodyLimit::max(MAX_BODY))
        .layer(cors)
        .with_state(Arc::new(Api { manager, http: http.unwrap_or_default() }))
}

impl Api {
    /// Read for each request, so that a change needs no restart
    fn access(&self, headers: &HeaderMap) -> Result<Access, Failure> {
        let access = Access::load(&self.manager.work_dir)?.ok_or_else(|| {
            refuse(401, "yumed is not set up for other programs yet. Open the web app, and there Nodes, Other programs")
        })?;
        let given = headers.get(header::AUTHORIZATION).and_then(|h| h.to_str().ok()).unwrap_or_default();
        let given = given.strip_prefix("Bearer ").unwrap_or_default().trim();
        // Of hashes, so that the time it takes says nothing about the key
        if Sha256::digest(given) != Sha256::digest(&access.local_key) {
            return Err(refuse(401, "The API key is wrong. \"yumed --api\" shows the right one").into());
        }
        Ok(access)
    }
}

async fn list_models(State(api): State<Arc<Api>>, headers: HeaderMap) -> Result<Json<Value>, Failure> {
    let nodes = api.access(&headers)?.nodes(&api.http, &api.manager.work_dir, LIST_PATIENCE).await?;
    let models: Vec<Value> = nodes
        .iter()
        .map(|node| json!({ "id": node.model, "object": "model", "created": 0, "owned_by": "yume", "name": node.name }))
        .collect();
    Ok(Json(json!({ "object": "list", "data": models })))
}

/// Finds the node that a program means with a model name.
fn choose(nodes: Vec<Node>, model: &str) -> anyhow::Result<Node> {
    let known = nodes.iter().map(|n| n.model.as_str()).collect::<Vec<_>>().join(", ");
    let found = nodes.iter().find(|n| n.model == model || n.id == model).cloned();
    found.ok_or_else(|| match known.is_empty() {
        true => refuse(404, "No node allows other programs yet. Turn it on for a node on its page in the web app"),
        false => refuse(404, format!("There is no model \"{model}\". These can be used: {known}")),
    })
}

async fn complete(State(api): State<Arc<Api>>, headers: HeaderMap, body: axum::body::Bytes) -> Result<Response, Failure> {
    let access = api.access(&headers)?;
    let mut request: Value = serde_json::from_slice(&body).map_err(|_| refuse(400, "The request is not valid JSON"))?;
    let model = request["model"].as_str().ok_or_else(|| refuse(400, "The request names no model"))?.to_string();
    let is_here = match access.find_known(&model) {
        Some(id) => api.manager.chat_model(id).await.is_some(),
        None => false,
    };
    let patience = if is_here { DIRECT_LIST_PATIENCE } else { LIST_PATIENCE };
    // Also for nodes on this computer, since the list says whether they allow this
    let node = choose(access.nodes(&api.http, &api.manager.work_dir, patience).await?, &model)?;
    let wants_stream = request["stream"] == true;
    let wants_usage = request["stream_options"]["include_usage"] == true;
    if let Some(fields) = request.as_object_mut() {
        fields.retain(|name, _| !["model", "stream", "stream_options"].contains(&name.as_str()));
    }
    let mut reply = match api.manager.chat_model(&node.id).await {
        Some((manager, place)) => Reply::direct(manager, place, request),
        None => access.ask(&api.http, &node, request).await?,
    };

    let mut id = [0u8; 12];
    rand::thread_rng().fill_bytes(&mut id);
    let envelope = json!({ "id": format!("chatcmpl-{}", encode(&id)), "created": unix_now(), "model": node.model });
    if !wants_stream {
        let mut answer = Collected::default();
        while let Some(chunks) = reply.next().await? {
            chunks.iter().for_each(|chunk| answer.add(chunk));
        }
        return Ok(Json(answer.finish(envelope)).into_response());
    }

    // Errors that come at once still get a proper status
    let first = match tokio::time::timeout(PATIENCE, reply.next()).await {
        Ok(first) => first?.unwrap_or_default(),
        Err(_) => Vec::new(),
    };
    Ok(stream_answer(first, reply, envelope, wants_usage))
}

fn stream_answer(first: Vec<Value>, reply: Reply, envelope: Value, wants_usage: bool) -> Response {
    let to_event = move |chunk: Value| -> Option<Event> {
        let is_usage = chunk["choices"].as_array().is_none_or(Vec::is_empty);
        if is_usage && !wants_usage {
            return None;
        }
        let mut whole = envelope.clone();
        whole["object"] = json!("chat.completion.chunk");
        whole["choices"] = chunk["choices"].clone();
        if is_usage {
            whole["usage"] = chunk["usage"].clone();
        }
        Some(Event::default().data(whole.to_string()))
    };
    let done = || Event::default().data("[DONE]");
    let events = stream::unfold((Some(first), Some(reply)), move |(first, reply)| {
        let to_event = to_event.clone();
        async move {
            let mut reply = reply?;
            let next = match first {
                Some(chunks) => Ok(Some(chunks)),
                None => reply.next().await,
            };
            let (events, reply) = match next {
                Ok(Some(chunks)) => (chunks.into_iter().filter_map(to_event).collect(), Some(reply)),
                Ok(None) => (vec![done()], None),
                Err(e) => (vec![Event::default().data(describe(&e).1.to_string())], None),
            };
            Some((stream::iter(events.into_iter().map(Ok::<_, Infallible>)), (None, reply)))
        }
    });
    let keep_alive = KeepAlive::new().interval(Duration::from_secs(10)).text("waiting");
    Sse::new(futures_util::StreamExt::flatten(events)).keep_alive(keep_alive).into_response()
}

/// Puts the pieces together for programs that want the answer at once.
#[derive(Default)]
struct Collected {
    message: Map<String, Value>,
    calls: Vec<Value>,
    logprobs: Vec<Value>,
    finish_reason: Value,
    usage: Value,
}

fn append(target: &mut Value, text: &str) {
    *target = json!(format!("{}{text}", target.as_str().unwrap_or_default()));
}

impl Collected {
    fn add(&mut self, chunk: &Value) {
        if !chunk["usage"].is_null() {
            self.usage = chunk["usage"].clone();
        }
        let choice = &chunk["choices"][0];
        if !choice["finish_reason"].is_null() {
            self.finish_reason = choice["finish_reason"].clone();
        }
        self.logprobs.extend(choice["logprobs"]["content"].as_array().into_iter().flatten().cloned());
        for name in ["content", "reasoning_content"] {
            if let Some(text) = choice["delta"][name].as_str() {
                append(self.message.entry(name).or_insert(Value::Null), text);
            }
        }
        for piece in choice["delta"]["tool_calls"].as_array().into_iter().flatten() {
            let index = piece["index"].as_u64().unwrap_or(0) as usize;
            if index == self.calls.len() {
                self.calls.push(json!({ "id": "", "type": "function", "function": { "name": "", "arguments": "" } }));
            }
            let Some(call) = self.calls.get_mut(index) else { continue };
            if let Some(id) = piece["id"].as_str().filter(|id| !id.is_empty()) {
                call["id"] = json!(id);
            }
            for name in ["name", "arguments"] {
                if let Some(text) = piece["function"][name].as_str() {
                    append(&mut call["function"][name], text);
                }
            }
        }
    }

    fn finish(mut self, mut envelope: Value) -> Value {
        self.message.insert("role".into(), json!("assistant"));
        self.message.entry("content").or_insert(Value::Null);
        if !self.calls.is_empty() {
            self.message.insert("tool_calls".into(), json!(self.calls));
        }
        let logprobs = if self.logprobs.is_empty() { Value::Null } else { json!({ "content": self.logprobs }) };
        envelope["object"] = json!("chat.completion");
        envelope["choices"] = json!([{
            "index": 0, "message": self.message, "logprobs": logprobs, "finish_reason": self.finish_reason,
        }]);
        envelope["usage"] = self.usage;
        envelope
    }
}
