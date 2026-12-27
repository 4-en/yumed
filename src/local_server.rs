use crate::activity::{self, AutoPause};
use crate::downloader::{progress, step, Progress};
use crate::engine::Pause;
use crate::hardware::System;
use crate::image_models::{self, ImageModel};
use crate::local_api;
use crate::models::{self, Fit, Model};
use crate::node_manager::{NodeManager, UpdateInfo};
use crate::storage::{self, StorageOptions};
use anyhow::{anyhow, Result};
use axum::{
    extract::{Request, State},
    http::{header, uri::Authority, HeaderMap, HeaderValue, Method, StatusCode},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;
use tower_http::cors::CorsLayer;
use tracing::{info, warn};
use crate::update::Updater;

pub const DEFAULT_LOCAL_PORT: u16 = 24848;

/// The only website allowed to control the daemon unless more are explicitly configured.
pub const DEFAULT_ALLOWED_ORIGIN: &str = "https://yume.host";

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct ConnectPayload {
    pub node_id: String,
    pub token: String,
    #[serde(default)]
    pub relay_url: Option<String>,
    #[serde(default)]
    pub model_source: Option<String>,
    #[serde(default)]
    pub model_name: Option<String>,
    #[serde(default)]
    pub node_type: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pairing_secret: Option<String>,
    /// Only for storage nodes
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub storage: Option<StorageOptions>,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct DisconnectPayload {
    pub node_id: String,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct StartPayload {
    pub node_id: String,
}

#[derive(Serialize, Deserialize, Debug, Clone, Default)]
pub struct StopPayload {
    #[serde(default)]
    pub node_id: Option<String>,
}

#[derive(Serialize, Deserialize, Debug, Clone, Default)]
pub struct PausePayload {
    /// Missing: until it is resumed
    #[serde(default)]
    pub minutes: Option<u64>,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct ApiResponse {
    pub status: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct ConfiguredNodeSummary {
    pub node_id: String,
    pub model_name: Option<String>,
    pub model_source: Option<String>,
    #[serde(default)]
    pub node_type: Option<String>,
    #[serde(default)]
    pub relay_url: Option<String>,
    pub enabled: bool,
    pub is_running: bool,
    #[serde(default)]
    pub fingerprint: Option<String>,
    #[serde(default)]
    pub last_error: Option<String>,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct NodesResponse {
    pub status: String,
    pub nodes: Vec<String>,
    pub details: Vec<ConfiguredNodeSummary>,
    /// What a node that is starting waits for
    #[serde(default)]
    pub download: Option<Progress>,
    /// What it does otherwise, for example "Loading the model"
    #[serde(default)]
    pub step: Option<String>,
    /// The graphics card that chat models use
    #[serde(default)]
    pub chat_device: Option<String>,
    /// Whether they run on the processor, because no usable card was found
    #[serde(default)]
    pub chat_uses_cpu: bool,
    /// Whether a node is being started or stopped
    #[serde(default)]
    pub busy: bool,
    /// Whether the models are paused, and until when
    #[serde(default)]
    pub pause: Option<Pause>,
    /// Older versions cannot do that
    #[serde(default)]
    pub can_pause: bool,
    /// Missing if this is not possible on this system
    #[serde(default)]
    pub auto_pause: Option<AutoPause>,
    /// Whether that is why the models are paused
    #[serde(default)]
    pub is_auto_paused: bool,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct HealthResponse {
    pub status: String,
    pub version: String,
    pub active_nodes: Vec<String>,
}

pub fn get_default_work_dir() -> PathBuf {
    // Windows normally only sets USERPROFILE
    ["HOME", "USERPROFILE"]
        .iter()
        .find_map(|name| std::env::var_os(name).filter(|home| !home.is_empty()))
        .map(|home| PathBuf::from(home).join(".yume"))
        .unwrap_or_else(|| PathBuf::from(".yume"))
}

// ---------------------------------------------------------------------------
// HTTP Server Builder
// ---------------------------------------------------------------------------

/// Validates a web origin such as `http://localhost:8080`. Wildcards are not supported.
pub fn parse_origin(value: &str) -> Result<String, String> {
    let origin = value.trim().trim_end_matches('/').to_ascii_lowercase();
    let authority = origin
        .strip_prefix("https://")
        .or_else(|| origin.strip_prefix("http://"))
        .unwrap_or("");
    let valid = !authority.contains(['*', '@']) && authority.parse::<Authority>().is_ok();
    if !valid {
        return Err(format!(
            "invalid origin '{value}', expected something like http://localhost:8080"
        ));
    }
    Ok(origin)
}

/// Accepts `localhost` and IP literals. Any other name could be an attacker's domain
/// re-pointed at this machine (DNS rebinding), which would bypass the origin check.
fn is_trusted_host(headers: &HeaderMap) -> bool {
    let Some(authority) = headers
        .get(header::HOST)
        .and_then(|h| h.to_str().ok())
        .and_then(|h| h.parse::<Authority>().ok())
    else {
        return false;
    };
    let host = authority.host().trim_matches(['[', ']']);
    host.eq_ignore_ascii_case("localhost") || host.parse::<std::net::IpAddr>().is_ok()
}

async fn guard_host(req: Request, next: Next) -> Response {
    match is_trusted_host(req.headers()) {
        true => next.run(req).await,
        false => (StatusCode::FORBIDDEN, "Untrusted Host header. Use localhost or an IP address.").into_response(),
    }
}

/// Rejects untrusted browser requests before they reach a handler. CORS headers alone only
/// stop a page from reading responses; simple cross-site POSTs would still be executed.
/// Requests without an Origin header (the CLI, curl) are allowed.
async fn guard_request(
    State(allowed): State<Arc<Vec<HeaderValue>>>,
    req: Request,
    next: Next,
) -> Response {
    let error = if !is_trusted_host(req.headers()) {
        "Untrusted Host header. Use localhost or an IP address.".to_string()
    } else {
        match req.headers().get(header::ORIGIN) {
            Some(origin) if !allowed.contains(origin) => format!(
                "Origin {:?} is not allowed. Use --allow-origin to trust it.",
                origin
            ),
            _ => return next.run(req).await,
        }
    };

    warn!("Rejected {} {}: {}", req.method(), req.uri().path(), error);
    let body = ApiResponse {
        status: "error".to_string(),
        message: None,
        error: Some(error),
    };
    (StatusCode::FORBIDDEN, Json(body)).into_response()
}

/// `extra_origins` are trusted in addition to [`DEFAULT_ALLOWED_ORIGIN`].
pub fn build_router(node_manager: Arc<NodeManager>, extra_origins: &[String]) -> Result<Router> {
    let mut allowed = vec![HeaderValue::from_static(DEFAULT_ALLOWED_ORIGIN)];
    for origin in extra_origins {
        let origin = parse_origin(origin).map_err(|e| anyhow!(e))?;
        allowed.push(HeaderValue::from_str(&origin)?);
    }

    let cors = CorsLayer::new()
        .allow_origin(allowed.clone())
        .allow_methods([Method::GET, Method::POST])
        .allow_headers([header::CONTENT_TYPE]);

    // Has its own rules: other programs may use it, but only with a key
    let api = local_api::router(Arc::clone(&node_manager));
    Ok(Router::new()
        .route("/health", get(handle_health))
        .route("/api/health", get(handle_health))
        .route("/api/nodes", get(handle_list_nodes))
        .route("/api/connect", post(handle_connect))
        .route("/api/start", post(handle_start))
        .route("/api/nodes/start", post(handle_start))
        .route("/api/stop", post(handle_stop))
        .route("/api/nodes/stop", post(handle_stop))
        .route("/api/disconnect", post(handle_disconnect))
        .route("/api/pause", post(handle_pause))
        .route("/api/resume", post(handle_resume))
        .route("/api/auto-pause", post(handle_auto_pause))
        .route("/api/update", get(handle_get_update).post(handle_update))
        .route("/api/auto-update", post(handle_auto_update))
        .route("/api/system", get(handle_system))
        .route("/api/autostart", get(handle_get_autostart).post(handle_set_autostart))
        .layer(cors)
        // Added last so it runs first, including for CORS preflights
        .layer(middleware::from_fn_with_state(Arc::new(allowed), guard_request))
        .with_state(node_manager)
        .merge(api.layer(middleware::from_fn(guard_host))))
}

async fn handle_health(State(mgr): State<Arc<NodeManager>>) -> Json<HealthResponse> {
    let nodes = mgr.list_nodes().await;
    Json(HealthResponse {
        status: "ok".to_string(),
        version: env!("CARGO_PKG_VERSION").to_string(),
        active_nodes: nodes,
    })
}

async fn handle_list_nodes(State(mgr): State<Arc<NodeManager>>) -> Json<NodesResponse> {
    let running_nodes = mgr.list_nodes().await;
    let configured_nodes = mgr.get_configured_nodes().await;
    let mut fingerprints = mgr.fingerprints().await;

    let details: Vec<ConfiguredNodeSummary> = configured_nodes
        .into_iter()
        .map(|n| {
            let is_running = running_nodes.contains(&n.node_id);
            ConfiguredNodeSummary {
                fingerprint: fingerprints.remove(&n.node_id),
                node_id: n.node_id,
                model_name: n.model_name,
                model_source: n.model_source,
                node_type: n.node_type,
                relay_url: Some(n.relay_url),
                enabled: n.enabled,
                is_running,
                last_error: n.last_error,
            }
        })
        .collect();

    let device = mgr.chat_device.lock().unwrap_or_else(|e| e.into_inner()).clone();
    Json(NodesResponse {
        status: "ok".to_string(),
        nodes: running_nodes,
        details,
        download: progress(),
        step: step().map(String::from),
        chat_uses_cpu: device == Some(None),
        chat_device: device.flatten(),
        busy: mgr.is_busy(),
        pause: mgr.paused(),
        can_pause: true,
        is_auto_paused: mgr.is_auto_paused(),
        auto_pause: activity::IS_SUPPORTED.then(|| mgr.auto_pause()),
    })
}

/// Runs `work` to its end, even if the browser or command that asked for it goes away meanwhile.
/// Starting a node can include a long download.
async fn finish<T: Send + 'static>(work: impl std::future::Future<Output = Result<T>> + Send + 'static) -> Result<T> {
    tokio::spawn(work).await?
}

async fn handle_connect(
    State(mgr): State<Arc<NodeManager>>,
    Json(payload): Json<ConnectPayload>,
) -> Result<Json<ApiResponse>, (StatusCode, Json<ApiResponse>)> {
    match finish(async move { mgr.connect(payload).await }).await {
        Ok(msg) => Ok(Json(ApiResponse {
            status: "ok".to_string(),
            message: Some(msg),
            error: None,
        })),
        Err(e) => Err((
            StatusCode::BAD_REQUEST,
            Json(ApiResponse {
                status: "error".to_string(),
                message: None,
                error: Some(e.to_string()),
            }),
        )),
    }
}

async fn handle_start(
    State(mgr): State<Arc<NodeManager>>,
    Json(payload): Json<StartPayload>,
) -> Result<Json<ApiResponse>, (StatusCode, Json<ApiResponse>)> {
    match finish(async move { mgr.start_node(&payload.node_id).await }).await {
        Ok(msg) => Ok(Json(ApiResponse {
            status: "ok".to_string(),
            message: Some(msg),
            error: None,
        })),
        Err(e) => Err((
            StatusCode::BAD_REQUEST,
            Json(ApiResponse {
                status: "error".to_string(),
                message: None,
                error: Some(e.to_string()),
            }),
        )),
    }
}

async fn handle_stop(
    State(mgr): State<Arc<NodeManager>>,
    payload: Option<Json<StopPayload>>,
) -> Result<Json<ApiResponse>, (StatusCode, Json<ApiResponse>)> {
    if let Some(Json(p)) = payload {
        if let Some(node_id) = p.node_id {
            if !node_id.trim().is_empty() {
                // Stop single node
                match mgr.stop_node(node_id.trim()).await {
                    Ok(msg) => {
                        return Ok(Json(ApiResponse {
                            status: "ok".to_string(),
                            message: Some(msg),
                            error: None,
                        }))
                    }
                    Err(e) => {
                        return Err((
                            StatusCode::NOT_FOUND,
                            Json(ApiResponse {
                                status: "error".to_string(),
                                message: None,
                                error: Some(e.to_string()),
                            }),
                        ))
                    }
                }
            }
        }
    }

    // Stop whole daemon process
    let mgr_clone = Arc::clone(&mgr);
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(150)).await;
        mgr_clone.shutdown.notify_one();
    });

    Ok(Json(ApiResponse {
        status: "ok".to_string(),
        message: Some("Stopping yumed daemon...".to_string()),
        error: None,
    }))
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct AutostartState {
    pub enabled: bool,
    /// Something the user should know, such as when yumed starts
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

type ApiError = (StatusCode, Json<ApiResponse>);

fn api_error(status: StatusCode, error: impl std::fmt::Display) -> ApiError {
    let body = ApiResponse { status: "error".to_string(), message: None, error: Some(error.to_string()) };
    (status, Json(body))
}

fn answer(result: Result<String>) -> Result<Json<ApiResponse>, ApiError> {
    let message = result.map_err(|e| api_error(StatusCode::BAD_REQUEST, format!("{e:#}")))?;
    Ok(Json(ApiResponse { status: "ok".to_string(), message: Some(message), error: None }))
}

async fn handle_pause(
    State(mgr): State<Arc<NodeManager>>,
    Json(payload): Json<PausePayload>,
) -> Result<Json<ApiResponse>, ApiError> {
    answer(finish(async move { mgr.pause(payload.minutes).await }).await)
}

async fn handle_resume(State(mgr): State<Arc<NodeManager>>) -> Result<Json<ApiResponse>, ApiError> {
    answer(mgr.resume().await)
}

async fn handle_auto_pause(
    State(mgr): State<Arc<NodeManager>>,
    Json(settings): Json<AutoPause>,
) -> Result<Json<ApiResponse>, ApiError> {
    answer(mgr.set_auto_pause(settings).map(|_| "Saved".to_string()))
}

async fn handle_get_update(State(mgr): State<Arc<NodeManager>>) -> Json<UpdateInfo> {
    Json(mgr.check_update(Duration::from_secs(3600)).await)
}

/// The version that is being started, or nothing if this one is the newest
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct UpdateResponse {
    pub version: Option<String>,
    /// Whether that still takes minutes. `/api/update` tells then when it is done.
    #[serde(default)]
    pub is_building: bool,
}

async fn handle_update(State(mgr): State<Arc<NodeManager>>) -> Result<Json<UpdateResponse>, ApiError> {
    let failed = |e: anyhow::Error| api_error(StatusCode::BAD_REQUEST, format!("{e:#}"));
    if !mgr.updater.as_ref().is_some_and(Updater::uses_cargo) {
        let version = finish(async move { mgr.install_update().await }).await.map_err(failed)?;
        return Ok(Json(UpdateResponse { version, is_building: false }));
    }
    // Longer than a browser waits for an answer
    let installing = mgr.begin_update().await.map_err(failed)?;
    let version = installing.as_ref().map(|i| i.version.clone());
    if let Some(installing) = installing {
        tokio::spawn(async move {
            if let Err(e) = mgr.finish_update(installing, false).await {
                warn!("The update failed: {e:#}");
            }
        });
    }
    Ok(Json(UpdateResponse { is_building: version.is_some(), version }))
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct AutoUpdatePayload {
    pub enabled: bool,
}

async fn handle_auto_update(
    State(mgr): State<Arc<NodeManager>>,
    Json(payload): Json<AutoUpdatePayload>,
) -> Result<Json<ApiResponse>, ApiError> {
    answer(mgr.set_auto_update(payload.enabled).map(|_| "Saved".to_string()))
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct SuggestedModel {
    #[serde(flatten)]
    pub model: Model,
    pub fit: Fit,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct SystemResponse {
    pub system: System,
    /// ID of the best model for this computer
    pub recommended: String,
    pub models: Vec<SuggestedModel>,
    #[serde(default)]
    pub image_models: Vec<SuggestedImageModel>,
    pub video_models: Vec<SuggestedImageModel>,
    /// Missing in versions without storage nodes
    #[serde(default)]
    pub storage: Option<StorageInfo>,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct StorageInfo {
    /// There can be only one storage node per computer: they would share the same disk
    pub node_id: Option<String>,
    pub suggested_limit_gb: u64,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct SuggestedImageModel {
    #[serde(flatten)]
    pub model: ImageModel,
    pub fit: Fit,
}

async fn handle_system(State(mgr): State<Arc<NodeManager>>) -> Result<Json<SystemResponse>, ApiError> {
    let work_dir = mgr.work_dir.clone();
    let system = tokio::task::spawn_blocking(move || System::detect(&work_dir))
        .await
        .map_err(|e| api_error(StatusCode::INTERNAL_SERVER_ERROR, e))?;
    let models = models::all().into_iter().map(|model| SuggestedModel { fit: models::fit(&model, &system), model }).collect();
    let suggest = |models: Vec<ImageModel>| {
        models.into_iter().map(|model| SuggestedImageModel { fit: image_models::fit(&model, &system), model }).collect()
    };
    let (image_models, video_models) = (suggest(image_models::all()), suggest(image_models::videos()));
    let free = (system.free_disk_gb.unwrap_or(0.0) * storage::GB as f64) as u64;
    let nodes = mgr.get_configured_nodes().await;
    let storage = Some(StorageInfo {
        node_id: nodes.into_iter().find(|n| n.node_type.as_deref() == Some(storage::NODE_TYPE)).map(|n| n.node_id),
        suggested_limit_gb: storage::suggested_limit_gb(free),
    });
    Ok(Json(SystemResponse { image_models, video_models, recommended: models::recommend(&system).id, models, system, storage }))
}

async fn handle_get_autostart(State(mgr): State<Arc<NodeManager>>) -> Json<AutostartState> {
    let enabled = mgr.autostart.as_ref().is_some_and(|a| a.is_enabled());
    Json(AutostartState { enabled, note: None })
}

async fn handle_set_autostart(
    State(mgr): State<Arc<NodeManager>>,
    Json(wanted): Json<AutostartState>,
) -> Result<Json<AutostartState>, ApiError> {
    let autostart = mgr
        .autostart
        .as_ref()
        .ok_or_else(|| api_error(StatusCode::BAD_REQUEST, "Starting automatically is not available"))?;
    let result = if wanted.enabled { autostart.enable() } else { autostart.disable().map(|_| None) };
    let note = result.map_err(|e| api_error(StatusCode::BAD_REQUEST, format!("{e:#}")))?;
    Ok(Json(AutostartState { enabled: wanted.enabled, note }))
}

async fn handle_disconnect(
    State(mgr): State<Arc<NodeManager>>,
    Json(payload): Json<DisconnectPayload>,
) -> Result<Json<ApiResponse>, (StatusCode, Json<ApiResponse>)> {
    match mgr.disconnect_node(&payload.node_id).await {
        Ok(msg) => Ok(Json(ApiResponse {
            status: "ok".to_string(),
            message: Some(msg),
            error: None,
        })),
        Err(e) => Err((
            StatusCode::NOT_FOUND,
            Json(ApiResponse {
                status: "error".to_string(),
                message: None,
                error: Some(e.to_string()),
            }),
        )),
    }
}

pub async fn run_local_server(
    host: &str,
    port: u16,
    node_manager: Arc<NodeManager>,
    extra_origins: &[String],
) -> Result<()> {
    let app = build_router(node_manager, extra_origins)?;
    let ip: std::net::IpAddr = host
        .parse()
        .unwrap_or(std::net::IpAddr::V4(std::net::Ipv4Addr::new(127, 0, 0, 1)));
    let addr = SocketAddr::from((ip, port));
    if !ip.is_loopback() {
        warn!(
            "Listening on {}: anyone who can reach this port can control yumed. Restrict access to it.",
            ip
        );
    }
    let listener = tokio::net::TcpListener::bind(addr).await?;
    info!("yumed local HTTP server listening on http://{}", addr);

    axum::serve(listener, app).await?;
    Ok(())
}

// ---------------------------------------------------------------------------
// HTTP Client for CLI commands
// ---------------------------------------------------------------------------

pub struct LocalDaemonClient {
    client: Client,
    base_url: String,
}

/// Starting a node can include downloading a large model.
const DOWNLOAD_TIMEOUT: Duration = Duration::from_secs(12 * 3600);

impl LocalDaemonClient {
    pub fn new(port: u16) -> Self {
        Self {
            client: Client::builder()
                .timeout(Duration::from_secs(60))
                .build()
                .unwrap_or_default(),
            base_url: format!("http://127.0.0.1:{}", port),
        }
    }

    pub async fn is_running(&self) -> bool {
        let url = format!("{}/health", self.base_url);
        match self
            .client
            .get(&url)
            .timeout(Duration::from_millis(1500))
            .send()
            .await
        {
            Ok(resp) => resp.status().is_success(),
            Err(_) => false,
        }
    }

    pub async fn get_health(&self) -> Result<HealthResponse> {
        let url = format!("{}/health", self.base_url);
        let resp = self.client.get(&url).send().await?;
        let health = resp.json::<HealthResponse>().await?;
        Ok(health)
    }

    pub async fn list_nodes(&self) -> Result<NodesResponse> {
        let url = format!("{}/api/nodes", self.base_url);
        let resp = self.client.get(&url).send().await?;
        let data = resp.json::<NodesResponse>().await?;
        Ok(data)
    }

    pub async fn connect_node(&self, payload: &ConnectPayload) -> Result<String> {
        let url = format!("{}/api/connect", self.base_url);
        let resp = self.client.post(&url).timeout(DOWNLOAD_TIMEOUT).json(payload).send().await?;
        let status = resp.status();
        let api_resp = resp.json::<ApiResponse>().await?;

        if status.is_success() {
            Ok(api_resp.message.unwrap_or_else(|| "Connected".to_string()))
        } else {
            Err(anyhow!(api_resp
                .error
                .unwrap_or_else(|| "Failed to connect node".to_string())))
        }
    }

    pub async fn start_node(&self, node_id: &str) -> Result<String> {
        let url = format!("{}/api/start", self.base_url);
        let payload = StartPayload {
            node_id: node_id.to_string(),
        };
        let resp = self.client.post(&url).timeout(DOWNLOAD_TIMEOUT).json(&payload).send().await?;
        let status = resp.status();
        let api_resp = resp.json::<ApiResponse>().await?;

        if status.is_success() {
            Ok(api_resp
                .message
                .unwrap_or_else(|| format!("Started node '{}'", node_id)))
        } else {
            Err(anyhow!(api_resp
                .error
                .unwrap_or_else(|| format!("Failed to start node '{}'", node_id))))
        }
    }

    pub async fn stop_node(&self, node_id: &str) -> Result<String> {
        let url = format!("{}/api/stop", self.base_url);
        let payload = StopPayload {
            node_id: Some(node_id.to_string()),
        };
        let resp = self.client.post(&url).json(&payload).send().await?;
        let status = resp.status();
        let api_resp = resp.json::<ApiResponse>().await?;

        if status.is_success() {
            Ok(api_resp
                .message
                .unwrap_or_else(|| format!("Stopped node '{}'", node_id)))
        } else {
            Err(anyhow!(api_resp
                .error
                .unwrap_or_else(|| format!("Failed to stop node '{}'", node_id))))
        }
    }

    pub async fn disconnect_node(&self, node_id: &str) -> Result<String> {
        let url = format!("{}/api/disconnect", self.base_url);
        let payload = DisconnectPayload {
            node_id: node_id.to_string(),
        };
        let resp = self.client.post(&url).json(&payload).send().await?;
        let status = resp.status();
        let api_resp = resp.json::<ApiResponse>().await?;

        if status.is_success() {
            Ok(api_resp
                .message
                .unwrap_or_else(|| "Disconnected".to_string()))
        } else {
            Err(anyhow!(api_resp
                .error
                .unwrap_or_else(|| "Failed to disconnect node".to_string())))
        }
    }

    async fn change_pause(&self, path: &str, body: Value) -> Result<String> {
        let resp = self.client.post(format!("{}/api/{path}", self.base_url)).json(&body).send().await?;
        if resp.status() == StatusCode::NOT_FOUND {
            return Err(anyhow!("The yumed that is running is too old for this. Restart it with: yumed --stop, then yumed"));
        }
        let is_ok = resp.status().is_success();
        let answer = resp.json::<ApiResponse>().await?;
        match answer.message.filter(|_| is_ok) {
            Some(message) => Ok(message),
            None => Err(anyhow!(answer.error.unwrap_or_else(|| "That did not work".to_string()))),
        }
    }

    pub async fn pause(&self, minutes: Option<u64>) -> Result<String> {
        self.change_pause("pause", json!(PausePayload { minutes })).await
    }

    pub async fn resume(&self) -> Result<String> {
        self.change_pause("resume", json!({})).await
    }

    /// Returns the new version once it runs, or nothing if there is none.
    pub async fn update(&self) -> Result<Option<String>> {
        let url = format!("{}/api/update", self.base_url);
        let resp = self.client.post(&url).timeout(Duration::from_secs(600)).send().await?;
        if resp.status() == StatusCode::NOT_FOUND {
            return Err(anyhow!("The yumed that is running is too old for this. Run the install command from https://yume.host/help again"));
        }
        if !resp.status().is_success() {
            let answer = resp.json::<ApiResponse>().await?;
            return Err(anyhow!(answer.error.unwrap_or_else(|| "The update failed".to_string())));
        }
        let answer = resp.json::<UpdateResponse>().await?;
        let Some(version) = answer.version else { return Ok(None) };
        if answer.is_building {
            println!("cargo is compiling yumed {version}, which can take several minutes. It continues if you close this.");
        }
        while answer.is_building {
            tokio::time::sleep(Duration::from_secs(1)).await;
            // No answer: it is starting again
            let Ok(info) = self.client.get(&url).send().await else { break };
            let Ok(info) = info.json::<UpdateInfo>().await else { break };
            if let Some(error) = info.error {
                return Err(anyhow!(error));
            }
            if info.installing.is_none() {
                break;
            }
        }
        for _ in 0..60 {
            tokio::time::sleep(Duration::from_millis(500)).await;
            if self.get_health().await.is_ok_and(|health| health.version == version) {
                return Ok(Some(version));
            }
        }
        Err(anyhow!("yumed {version} was installed, but does not answer. Start it with: yumed"))
    }

    pub async fn stop_daemon(&self) -> Result<String> {
        let url = format!("{}/api/stop", self.base_url);
        let payload = StopPayload { node_id: None };
        let resp = self.client.post(&url).json(&payload).send().await?;
        let api_resp = resp.json::<ApiResponse>().await?;
        Ok(api_resp
            .message
            .unwrap_or_else(|| "Stopped daemon".to_string()))
    }
}
