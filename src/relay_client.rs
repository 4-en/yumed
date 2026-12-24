use crate::e2ee::{unix_now, Envelope, NodeIdentity};
use crate::llama_manager::{LlamaManager, ReplyPart};
use anyhow::{anyhow, Result};
use futures_util::{SinkExt, StreamExt};
use serde_json::{json, Value};
use std::sync::Arc;
use tokio::sync::{mpsc, watch};
use tokio::time::{interval, sleep, Duration, MissedTickBehavior};
use tokio_tungstenite::{connect_async, tungstenite::protocol::Message};
use tracing::{error, info, warn};

/// Tokens are collected for this long before being sent, so that their timing and size do not
/// reveal individual tokens.
const REPLY_INTERVAL: Duration = Duration::from_millis(75);

pub struct RelayClient {
    relay_url: String,
    engine_token: String,
    llama_manager: Arc<LlamaManager>,
    identity: Arc<NodeIdentity>,
    pairing_secret: watch::Receiver<Option<String>>,
}

impl RelayClient {
    pub fn new(
        relay_url: String,
        engine_token: String,
        llama_manager: Arc<LlamaManager>,
        identity: Arc<NodeIdentity>,
        pairing_secret: watch::Receiver<Option<String>>,
    ) -> Self {
        Self {
            relay_url: relay_url.trim_end_matches('/').to_string(),
            engine_token,
            llama_manager,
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
            let message = self.identity.hello(secret.borrow_and_update().as_deref());
            Message::Text(message.to_string().into())
        };
        write.send(hello(&mut pairing_secret)).await?;
        let write_arc = Arc::new(tokio::sync::Mutex::new(write));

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
            };
            let Message::Text(text) = msg else { continue };
            let Ok(payload) = serde_json::from_str::<Value>(&text) else { continue };
            let Some(client_id) = payload.get("client_id").and_then(|v| v.as_str()) else { continue };

            let client_id = client_id.to_string();
            let llama_mgr = Arc::clone(&self.llama_manager);
            let identity = Arc::clone(&self.identity);
            let write_clone = Arc::clone(&write_arc);
            tokio::spawn(async move {
                if let Err(e) =
                    Self::process_request(write_clone, llama_mgr, identity, client_id, payload).await
                {
                    error!("Error processing inference request: {}", e);
                }
            });
        }
    }

    async fn process_request<S>(
        write_arc: Arc<tokio::sync::Mutex<S>>,
        llama_manager: Arc<LlamaManager>,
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

        info!(
            "Processing inference request for client {} ({} messages)",
            client_id,
            request.messages.len()
        );

        let (token_tx, mut token_rx) = mpsc::channel::<ReplyPart>(256);
        let inference = async move {
            llama_manager
                .stream_inference(request.messages, &request.tools, |part| {
                    let token_tx = token_tx.clone();
                    async move {
                        token_tx
                            .send(part)
                            .await
                            .map_err(|_| anyhow!("The connection to the relay was lost"))
                    }
                })
                .await
        };
        let forwarding = async {
            let mut pending = String::new();
            let mut ticks = interval(REPLY_INTERVAL);
            ticks.set_missed_tick_behavior(MissedTickBehavior::Delay);
            let result = loop {
                tokio::select! {
                    token = token_rx.recv() => match token {
                        Some(ReplyPart::Text(text)) => pending.push_str(&text),
                        Some(ReplyPart::Tool(tool)) => {
                            let text = std::mem::take(&mut pending);
                            let sent = async {
                                if !text.is_empty() {
                                    send(reply.text(&client_id, &text)?).await?;
                                }
                                send(reply.tool(&client_id, &tool)?).await
                            };
                            if let Err(e) = sent.await {
                                break Err(e);
                            }
                        }
                        None => break Ok(()),
                    },
                    _ = ticks.tick(), if !pending.is_empty() => {
                        let sent = match reply.text(&client_id, &std::mem::take(&mut pending)) {
                            Ok(message) => send(message).await,
                            Err(e) => Err(e),
                        };
                        if sent.is_err() {
                            break sent;
                        }
                    }
                }
            };
            // After a failed send this makes the inference stop as well
            token_rx.close();
            result?;
            if !pending.is_empty() {
                send(reply.text(&client_id, &pending)?).await?;
            }
            Ok::<(), anyhow::Error>(())
        };

        let (inference_result, forwarding_result) = tokio::join!(inference, forwarding);
        forwarding_result?;
        if let Err(e) = inference_result {
            error!("Inference streaming failed: {}", e);
            send(reply.error(&client_id, &format!("The node could not finish the reply: {e}"))?).await?;
        }
        send(reply.done(&client_id)?).await?;
        // Tells the relay, which cannot read the line above, that it can close the request
        send(json!({ "client_id": client_id, "type": "end" })).await?;

        info!("Finished inference for client {}", client_id);
        Ok(())
    }
}
