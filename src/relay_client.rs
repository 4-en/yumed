use crate::completions::{self, refuse, Refused};
use crate::e2ee::{unix_now, Envelope, NodeIdentity, ReplySealer};
use crate::engine::{Engine, Place, Status};
use crate::llama_manager::{LlamaManager, ReplyPart};
use crate::jobs::{Jobs, State};
use crate::sd_manager::{Progress, SdManager};
use crate::tools;
use crate::storage::Storage;
use anyhow::{anyhow, Result};
use futures_util::{SinkExt, StreamExt};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::Arc;
use tokio::sync::{mpsc, watch};
use tokio::task::AbortHandle;
use tokio::time::{interval, sleep, Duration, MissedTickBehavior};
use tokio_tungstenite::{connect_async, tungstenite::protocol::Message};
use tracing::{error, info, warn};

/// Tokens are collected for this long before being sent, so that their timing and size do not
/// reveal individual tokens.
const REPLY_INTERVAL: Duration = Duration::from_millis(75);

/// Token counts are rounded up to this. Exact ones would undo the padding that hides how long a reply is.
const TOKEN_STEP: u64 = 32;

/// The server gives up after two minutes without a message, so waiting requests send one before that.
const KEEP_ALIVE: Duration = Duration::from_secs(20);

/// When a node got a request the last time, in Unix time
static LAST_REQUEST: AtomicI64 = AtomicI64::new(0);

/// Keeps an update from starting now
pub fn note_request() {
    LAST_REQUEST.store(unix_now(), Ordering::Relaxed);
}

pub fn seconds_since_request() -> i64 {
    unix_now() - LAST_REQUEST.load(Ordering::Relaxed)
}

/// What answers the requests of a node
#[derive(Clone)]
pub enum Worker {
    /// A model, which is only in memory while someone needs it
    Model { engine: Engine, place: Place },
    Storage(Arc<Storage>),
}

impl Worker {
    pub async fn stop(&self) {
        match self {
            Worker::Model { engine, place } => {
                if let Engine::Image(manager) = engine {
                    manager.jobs.clear();
                }
                place.remove().await
            }
            // Every change is complete once it was answered
            Worker::Storage(_) => {}
        }
    }

    /// Whether the model is loaded. Storage is always ready and has no such state.
    fn status(&self) -> Option<Status> {
        match self {
            Worker::Model { place, .. } => place.status(),
            Worker::Storage(_) => None,
        }
    }
}

pub struct RelayClient {
    relay_url: String,
    engine_token: String,
    worker: Worker,
    identity: Arc<NodeIdentity>,
    pairing_secret: watch::Receiver<Option<String>>,
}

/// What a node should create, as sent by the browser
enum Creation {
    Image(Value),
    Video(Value),
}

/// What a model should answer
enum Question {
    /// `tools` are the definitions of those that the model may use
    Chat { messages: Vec<Value>, tools: Vec<Value> },
    /// From another program
    Completion(Value),
}

/// What a browser wants from an image or video node
enum ImageWork {
    Options,
    /// With an ID, it does not end with the connection
    Create(Creation, Option<String>),
    Collect(String),
    Forget(String),
}

impl RelayClient {
    pub fn new(
        relay_url: String,
        engine_token: String,
        worker: Worker,
        identity: Arc<NodeIdentity>,
        pairing_secret: watch::Receiver<Option<String>>,
    ) -> Self {
        Self {
            relay_url: relay_url.trim_end_matches('/').to_string(),
            engine_token,
            worker,
            identity,
            pairing_secret,
        }
    }

    pub async fn run(&self) {
        let mut ws_endpoint = format!("{}/ws/engine/{}", self.relay_url, self.engine_token);
        if ws_endpoint.starts_with("http://") {
            ws_endpoint = ws_endpoint.replacen("http://", "ws://", 1);
        } else if ws_endpoint.starts_with("https://") {
            ws_endpoint = ws_endpoint.replacen("https://", "wss://", 1);
        }

        info!("Starting yume.host Rust Engine Daemon...");
        info!("Connecting to relay endpoint: {}", ws_endpoint);

        let mut next_delay = 3;
        let max_delay = 30;

        loop {
            match connect_async(&ws_endpoint).await {
                Ok((ws_stream, _)) => {
                    next_delay = 3; // Reset delay on successful connection
                    info!("Connected to yume.host Relay! Rust Engine Daemon is ready for inference requests.");
                    if let Err(e) = self.handle_socket(ws_stream).await {
                        warn!("WebSocket connection closed with error: {}", e);
                    }
                    info!("Reconnecting to relay in 3 seconds...");
                    sleep(Duration::from_secs(3)).await;
                }
                Err(e) => {
                    warn!(
                        "Failed to connect to relay ({}). Reconnecting in {next_delay} seconds...",
                        e
                    );
                    sleep(Duration::from_secs(next_delay)).await;
                    next_delay = std::cmp::min(next_delay * 2, max_delay);
                }
            }
        }
    }

    async fn handle_socket<S>(&self, ws_stream: S) -> Result<()>
    where
        S: StreamExt<Item = Result<Message, tokio_tungstenite::tungstenite::Error>>
            + SinkExt<Message, Error = tokio_tungstenite::tungstenite::Error>
            + Send
            + 'static,
    {
        let (mut write, mut read) = ws_stream.split();
        let mut pairing_secret = self.pairing_secret.clone();
        let hello = |secret: &mut watch::Receiver<Option<String>>| {
            let mut message = self.identity.hello(secret.borrow_and_update().as_deref());
            // So that browsers only offer to send photos to models that can see them
            if matches!(&self.worker, Worker::Model { engine: Engine::Text(manager), .. } if manager.can_see()) {
                message["vision"] = json!(true);
            }
            if matches!(&self.worker, Worker::Model { engine: Engine::Text(_), .. }) {
                message["api"] = json!(true);
            }
            Message::Text(message.to_string().into())
        };
        write.send(hello(&mut pairing_secret)).await?;
        let mut changes = match &self.worker {
            Worker::Model { place, .. } => place.changes(),
            // Closed at once, so it never reports anything
            Worker::Storage(_) => watch::channel(()).1,
        };
        let mut status = self.worker.status();
        if let Some(status) = &status {
            write.send(Message::Text(status.message().to_string().into())).await?;
        }
        let write_arc = Arc::new(tokio::sync::Mutex::new(write));

        let mut running: HashMap<String, AbortHandle> = HashMap::new();
        loop {
            let msg = tokio::select! {
                msg = read.next() => match msg {
                    Some(msg) => msg?,
                    None => return Ok(()),
                },
                // The node was paired again while connected: prove the key with the new secret
                Ok(()) = pairing_secret.changed() => {
                    let message = hello(&mut pairing_secret);
                    write_arc.lock().await.send(message).await?;
                    continue;
                }
                Ok(()) = changes.changed() => {
                    let new = self.worker.status();
                    if let Some(new) = new.filter(|_| new != status) {
                        write_arc.lock().await.send(Message::Text(new.message().to_string().into())).await?;
                        status = Some(new);
                    }
                    continue;
                }
            };
            let Message::Text(text) = msg else { continue };
            let Ok(payload) = serde_json::from_str::<Value>(&text) else { continue };
            let Some(client_id) = payload.get("client_id").and_then(|v| v.as_str()) else { continue };

            let client_id = client_id.to_string();
            if payload["type"] == "cancel" {
                // Nobody waits for this reply anymore. Ending the task also ends the request to
                // llama-server, which then stops computing.
                if let Some(request) = running.remove(&client_id) {
                    request.abort();
                    info!("Stopped inference for client {}", client_id);
                }
                continue;
            }
            running.retain(|_, request| !request.is_finished());
            note_request();
            let request_id = client_id.clone();
            let worker = self.worker.clone();
            let secret = self.pairing_secret.borrow().clone();
            let identity = Arc::clone(&self.identity);
            let write_clone = Arc::clone(&write_arc);
            let request = tokio::spawn(async move {
                let result = match worker {
                    Worker::Model { engine, place } => {
                        Self::process_request(write_clone, engine, place, identity, client_id, payload).await
                    }
                    Worker::Storage(storage) => {
                        Self::process_storage(write_clone, storage, identity, secret, client_id, payload).await
                    }
                };
                if let Err(e) = result {
                    error!("Error processing a request: {}", e);
                }
            });
            running.insert(request_id, request.abort_handle());
        }
    }

    /// One request, one answer.
    async fn process_storage<S>(
        write: Arc<tokio::sync::Mutex<S>>,
        storage: Arc<Storage>,
        identity: Arc<NodeIdentity>,
        pairing_secret: Option<String>,
        client_id: String,
        payload: Value,
    ) -> Result<()>
    where
        S: SinkExt<Message, Error = tokio_tungstenite::tungstenite::Error> + Unpin + Send,
    {
        let opened = serde_json::from_value::<Envelope>(payload["envelope"].clone())
            .map_err(|_| anyhow!("This node only accepts encrypted requests."))
            .and_then(|envelope| identity.open_storage_request(&envelope, unix_now(), pairing_secret.as_deref()));
        let message = match opened {
            Ok((operation, data, mut reply)) => {
                let (answer, data) = storage.run(operation, data).await;
                reply.storage(&client_id, &answer, &data)?
            }
            Err(e) => {
                warn!("Rejected a request: {}", e);
                json!({ "client_id": client_id, "type": "system_error", "error": e.to_string() })
            }
        };
        write.lock().await.send(Message::Text(message.to_string().into())).await?;
        Ok(())
    }

    async fn process_request<S>(
        write_arc: Arc<tokio::sync::Mutex<S>>,
        engine: Engine,
        place: Place,
        identity: Arc<NodeIdentity>,
        client_id: String,
        payload: Value,
    ) -> Result<()>
    where
        S: SinkExt<Message, Error = tokio_tungstenite::tungstenite::Error> + Unpin + Send,
    {
        let send = |message: Value| {
            let write = Arc::clone(&write_arc);
            async move {
                write
                    .lock()
                    .await
                    .send(Message::Text(message.to_string().into()))
                    .await
                    .map_err(|e| anyhow!("WebSocket send error: {}", e))
            }
        };

        // There is deliberately no plain-text path: a relay could otherwise ask for one
        let opened = payload
            .get("envelope")
            .ok_or_else(|| anyhow!("This node only accepts encrypted requests."))
            .and_then(|e| Ok(serde_json::from_value::<Envelope>(e.clone())?))
            .and_then(|envelope| identity.open_request(&envelope, unix_now()));
        let (request, mut reply) = match opened {
            Ok(opened) => opened,
            Err(e) => {
                warn!("Rejected a request: {}", e);
                // Without a valid request there is no key to encrypt this with
                return send(json!({
                    "client_id": client_id, "type": "system_error", "error": e.to_string()
                }))
                .await;
            }
        };

        let image_work = match (request.image, request.video, request.job) {
            _ if request.image_options => Some(ImageWork::Options),
            (Some(image), _, job) => Some(ImageWork::Create(Creation::Image(image), job)),
            (None, Some(video), job) => Some(ImageWork::Create(Creation::Video(video), job)),
            (None, None, Some(job)) if request.forget => Some(ImageWork::Forget(job)),
            (None, None, Some(job)) => Some(ImageWork::Collect(job)),
            (None, None, None) => None,
        };
        let result = match (&engine, image_work) {
            (Engine::Image(manager), Some(work)) => {
                // Only the server knows whose node this is. It could lie, but only about this limit.
                let is_guest = payload["guest"] == true;
                Self::answer_image(&send, &place, manager, &client_id, work, is_guest, &mut reply).await
            }
            (Engine::Text(manager), None) => {
                let question = match request.completion {
                    // Only the server knows whether the owner allowed other programs
                    Some(_) if payload["api"] != true => Err(refuse(403, "This node does not allow other programs")),
                    Some(completion) => Ok(Question::Completion(completion)),
                    None => {
                        let tools = tools::definitions(&request.tools, &request.tool_options);
                        Ok(Question::Chat { messages: request.messages, tools })
                    }
                };
                match question {
                    Ok(question) => Self::answer_text(&send, &place, Arc::clone(manager), &client_id, question, &mut reply).await,
                    Err(e) => Err(e),
                }
            }
            (Engine::Image(_), None) => Err(anyhow!("This node creates images or videos and cannot chat")),
            (Engine::Text(_), Some(_)) => Err(anyhow!("This node cannot create images or videos")),
        };
        if let Err(e) = result {
            let status = e.downcast_ref::<Refused>().map(|refused| refused.status);
            let e = place.explain(e);
            error!("A request failed: {}", e);
            send(reply.error(&client_id, &e.to_string(), status)?).await?;
        }
        send(reply.done(&client_id)?).await?;
        // Tells the relay, which cannot read the line above, that it can close the request
        send(json!({ "client_id": client_id, "type": "end" })).await?;
        info!("Finished a request of client {}", client_id);
        Ok(())
    }

    /// Creates an image or video, or tells what the node can do.
    async fn answer_image<F, Fut>(
        send: &F,
        place: &Place,
        manager: &Arc<SdManager>,
        client_id: &str,
        request: ImageWork,
        is_guest: bool,
        reply: &mut ReplySealer,
    ) -> Result<()>
    where
        F: Fn(Value) -> Fut,
        Fut: std::future::Future<Output = Result<()>>,
    {
        let (creation, job) = match request {
            ImageWork::Options => return send(reply.options(client_id, &manager.options(is_guest).await?)?).await,
            ImageWork::Forget(id) => {
                manager.jobs.remove(&id);
                return Ok(());
            }
            ImageWork::Collect(id) => (None, Some(id)),
            ImageWork::Create(creation, id) => (Some(creation), id),
        };

        let _stop;
        let is_kept = job.is_some();
        let mut state = match (creation, job) {
            (Some(creation), job) => {
                info!("Creating an image or video for client {}", client_id);
                let (place, manager_of_work) = (place.clone(), Arc::clone(manager));
                let work = move |on_progress: Box<dyn Fn(Progress) + Send + Sync>| async move {
                    let invalid = |e| anyhow!("The request is not valid: {e}");
                    let work = async {
                        let _turn = place.turn().await?;
                        match creation {
                            Creation::Image(value) => {
                                let request = serde_json::from_value(value).map_err(invalid)?;
                                manager_of_work.generate(request, is_guest, on_progress).await
                            }
                            Creation::Video(value) => {
                                let request = serde_json::from_value(value).map_err(invalid)?;
                                manager_of_work.generate_video(request, is_guest, on_progress).await
                            }
                        }
                    };
                    work.await.map_err(|e| place.explain(e).to_string())
                };
                match job {
                    Some(id) => manager.jobs.start(&id, work)?,
                    None => {
                        let (state, stop) = Jobs::start_once(work);
                        _stop = stop;
                        state
                    }
                }
            }
            (None, job) => manager.jobs.find(&job.unwrap_or_default())?,
        };

        let mut ticks = interval(KEEP_ALIVE);
        ticks.set_missed_tick_behavior(MissedTickBehavior::Delay);
        let result = loop {
            // The first tick comes at once
            tokio::select! {
                changed = state.changed() => {
                    changed.map_err(|_| anyhow!("This was stopped."))?;
                    ticks.reset();
                }
                _ = ticks.tick() => {}
            }
            let now = state.borrow_and_update().clone();
            match now {
                State::Running(progress) => send(reply.progress(client_id, &progress, is_kept)?).await?,
                State::Finished(result) => break result,
            }
        };

        // Before the end of the reply, as for text
        let mut stats = json!({ "client_id": client_id, "type": "stats", "failed": result.is_err(), "slots": 1 });
        if let Ok(image) = &result {
            stats["generation_ms"] = json!(image.generation_ms.next_multiple_of(100));
        }
        send(stats).await?;
        let image = result.map_err(|e| anyhow!(e))?;
        for piece in reply.image(client_id, &image) {
            send(piece?).await?;
        }
        Ok(())
    }

    async fn answer_text<F, Fut>(
        send: &F,
        place: &Place,
        llama_manager: Arc<LlamaManager>,
        client_id: &str,
        question: Question,
        reply: &mut ReplySealer,
    ) -> Result<()>
    where
        F: Fn(Value) -> Fut,
        Fut: std::future::Future<Output = Result<()>>,
    {
        info!("Processing inference request for client {}", client_id);

        // The model may have to be loaded, or to wait for another one
        let waiting = place.turn();
        tokio::pin!(waiting);
        let mut ticks = interval(KEEP_ALIVE);
        ticks.tick().await; // the first one comes at once
        let _turn = loop {
            tokio::select! {
                turn = &mut waiting => break turn?,
                _ = ticks.tick() => send(json!({ "client_id": client_id, "type": "waiting" })).await?,
            }
        };

        let (token_tx, mut token_rx) = mpsc::channel::<ReplyPart>(256);
        let model = Arc::clone(&llama_manager);
        let inference = async move {
            let on_part = |part| {
                let token_tx = token_tx.clone();
                async move { token_tx.send(part).await.map_err(|_| anyhow!("The connection to the relay was lost")) }
            };
            match question {
                Question::Chat { messages, tools } => llama_manager.stream_inference(messages, tools, on_part).await,
                Question::Completion(request) => completions::stream(&llama_manager, &request, on_part).await,
            }
        };
        let forwarding = async {
            let mut pending = String::new();
            let mut chunks: Vec<Value> = Vec::new();
            // A long text can take minutes to read before the model writes anything
            let mut quiet = interval(KEEP_ALIVE);
            quiet.set_missed_tick_behavior(MissedTickBehavior::Delay);
            quiet.tick().await;
            let mut ticks = interval(REPLY_INTERVAL);
            ticks.set_missed_tick_behavior(MissedTickBehavior::Delay);
            let result = loop {
                tokio::select! {
                    token = token_rx.recv() => match token {
                        Some(ReplyPart::Text(text)) => pending.push_str(&text),
                        Some(ReplyPart::Chunk(chunk)) => chunks.push(chunk),
                        Some(ReplyPart::Tool(tool)) => {
                            let text = std::mem::take(&mut pending);
                            let sent = async {
                                if !text.is_empty() {
                                    send(reply.text(client_id, &text)?).await?;
                                }
                                send(reply.tool(client_id, &tool)?).await
                            };
                            if let Err(e) = sent.await {
                                break Err(e);
                            }
                        }
                        None => break Ok(()),
                    },
                    // Only one of them is ever used
                    _ = ticks.tick(), if !pending.is_empty() || !chunks.is_empty() => {
                        let message = match chunks.is_empty() {
                            true => reply.text(client_id, &std::mem::take(&mut pending)),
                            false => reply.chunks(client_id, &std::mem::take(&mut chunks)),
                        };
                        let sent = match message {
                            Ok(message) => send(message).await,
                            Err(e) => Err(e),
                        };
                        if sent.is_err() {
                            break sent;
                        }
                        quiet.reset();
                    }
                    _ = quiet.tick() => {
                        if let Err(e) = send(json!({ "client_id": client_id, "type": "waiting" })).await {
                            break Err(e);
                        }
                    }
                }
            };
            // After a failed send this makes the inference stop as well
            token_rx.close();
            result?;
            if !pending.is_empty() {
                send(reply.text(client_id, &pending)?).await?;
            }
            if !chunks.is_empty() {
                send(reply.chunks(client_id, &chunks)?).await?;
            }
            Ok::<(), anyhow::Error>(())
        };

        let (inference_result, forwarding_result) = tokio::join!(inference, forwarding);
        forwarding_result?;

        // For the usage statistics of yume.host. It says how much was done, never what, and comes first
        // because browsers hang up as soon as they have the end of the reply.
        let mut stats = json!({ "client_id": client_id, "type": "stats", "failed": inference_result.is_err() });
        if let Ok(Some(usage)) = &inference_result {
            stats["input_tokens"] = json!(usage.input_tokens.next_multiple_of(TOKEN_STEP));
            stats["output_tokens"] = json!(usage.output_tokens.next_multiple_of(TOKEN_STEP));
            stats["generation_ms"] = json!(usage.generation_ms.next_multiple_of(100));
        }
        if let Some(size) = model.model_size().await {
            stats["model_params"] = json!(size.params);
            stats["moe"] = json!(size.moe);
        }
        if let Some(slots) = model.slots().await {
            stats["slots"] = json!(slots);
        }
        send(stats).await?;

        inference_result.map(|_| ()).map_err(|e| match e.is::<Refused>() {
            true => e,
            false => anyhow!("The node could not finish the reply: {e}"),
        })
    }
}
