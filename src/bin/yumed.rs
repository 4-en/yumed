use base64::prelude::*;
use clap::Parser;
use serde::Deserialize;
use std::path::PathBuf;
use std::sync::Arc;
use tracing::{error, info, warn, Level};
use tracing_subscriber::FmtSubscriber;

use yume_engine::local_server::{
    self, ConnectPayload, LocalDaemonClient, DEFAULT_LOCAL_PORT,
};
use yume_engine::node_manager::NodeManager;

#[derive(Parser, Debug)]
#[command(
    name = "yumed",
    author = "yume.host Team",
    version,
    about = "yume.host Local Zero-Trust Compute Node Daemon"
)]
struct Args {
    /// Connect a compute node using credentials <node_id>:<token> or encoded string ym1_<token>
    #[arg(short, long, env = "YUME_CONNECT")]
    connect: Option<String>,

    /// Start a stopped/disabled node from configuration by node_id
    #[arg(long)]
    start: Option<String>,

    /// Stop the running daemon, or specify a node_id to stop just that node
    #[arg(long, num_args = 0..=1, default_missing_value = "")]
    stop: Option<String>,

    /// Disconnect and completely remove a compute node by node_id (or 'all' to disconnect all)
    #[arg(short, long, alias = "remove")]
    disconnect: Option<String>,

    /// yume.host relay base URL
    #[arg(long, env = "YUME_RELAY_URL", default_value = yume_engine::DEFAULT_RELAY_URL)]
    relay: String,

    /// Local HTTP daemon port for CLI and Browser communication
    #[arg(short, long, env = "YUME_PORT", default_value_t = DEFAULT_LOCAL_PORT)]
    port: u16,

    /// List currently configured nodes in the running daemon
    #[arg(short, long)]
    list: bool,

    /// URL of local llama.cpp / Ollama / OpenAI server endpoint
    #[arg(long, env = "LOCAL_API_URL")]
    local_url: Option<String>,

    /// Enable mock testing mode (bypasses llama.cpp and returns pong chunks)
    #[arg(long, env = "YUME_MOCK")]
    mock: bool,

    /// Working directory for daemon runtime, models, and binaries
    #[arg(long, env = "YUME_WORK_DIR")]
    work_dir: Option<PathBuf>,

    /// Host address to bind local HTTP server to ('127.0.0.1' or '0.0.0.0')
    #[arg(long, env = "YUME_HOST", default_value = "127.0.0.1")]
    host: String,

    /// Additional website origin allowed to control this daemon, e.g. http://localhost:8080
    /// (repeatable or comma-separated; https://yume.host is always allowed)
    #[arg(
        long = "allow-origin",
        env = "YUME_ALLOWED_ORIGINS",
        value_delimiter = ',',
        value_parser = local_server::parse_origin
    )]
    allowed_origins: Vec<String>,

    /// Node type ('llm', 'image', 'audio', etc.)
    #[arg(long = "type", env = "YUME_NODE_TYPE")]
    node_type: Option<String>,

    /// Enable verbose logging for llama.cpp sidecar process
    #[arg(long, env = "YUME_LLAMA_VERBOSE")]
    verbose_llama: bool,
}

#[derive(Deserialize, Debug, Clone)]
struct EncodedConnectPayload {
    id: String,
    token: String,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    relay: Option<String>,
    #[serde(default, rename = "type")]
    node_type: Option<String>,
    #[serde(default)]
    pair: Option<String>,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    if args.verbose_llama {
        std::env::set_var("YUME_LLAMA_VERBOSE", "1");
    }
    let work_dir = args.work_dir.unwrap_or_else(local_server::get_default_work_dir);
    std::fs::create_dir_all(&work_dir)?;

    let http_client = LocalDaemonClient::new(args.port);

    // 1. Try connecting to existing daemon via HTTP loopback socket
    if http_client.is_running().await {
        // A daemon instance is ALREADY running! Forward the request to it.
        if let Some(ref stop_val) = args.stop {
            let target_node = stop_val.trim();
            if target_node.is_empty() {
                // Stop entire daemon
                match http_client.stop_daemon().await {
                    Ok(msg) => println!("✓ {}", msg),
                    Err(e) => eprintln!("Error: {}", e),
                }
            } else {
                // Stop single node
                match http_client.stop_node(target_node).await {
                    Ok(msg) => println!("✓ {}", msg),
                    Err(e) => {
                        eprintln!("Error: {}", e);
                        std::process::exit(1);
                    }
                }
            }
            return Ok(());
        }

        if let Some(ref node_id) = args.start {
            match http_client.start_node(node_id.trim()).await {
                Ok(msg) => println!("✓ {}", msg),
                Err(e) => {
                    eprintln!("Error: {}", e);
                    std::process::exit(1);
                }
            }
            return Ok(());
        }

        if let Some(ref node_id) = args.disconnect {
            match http_client.disconnect_node(node_id.trim()).await {
                Ok(msg) => println!("✓ {}", msg),
                Err(e) => {
                    eprintln!("Error: {}", e);
                    std::process::exit(1);
                }
            }
            return Ok(());
        }

        if args.list {
            match http_client.list_nodes().await {
                Ok(resp) => {
                    if resp.details.is_empty() {
                        println!("yumed is running on port {}. No nodes configured.", args.port);
                    } else {
                        println!(
                            "yumed is running on port {} with {} configured node(s):",
                            args.port,
                            resp.details.len()
                        );
                        for n in resp.details {
                            let status = if let Some(ref err) = n.last_error {
                                format!("ERROR: {}", err)
                            } else if n.is_running {
                                "RUNNING".to_string()
                            } else if !n.enabled {
                                "STOPPED".to_string()
                            } else {
                                "IDLE".to_string()
                            };
                            println!(
                                " - Node ID: {} [{}] (Type: {}, Model: {}, Relay: {})",
                                n.node_id,
                                status,
                                n.node_type.as_deref().unwrap_or("llm"),
                                n.model_name
                                    .as_deref()
                                    .or(n.model_source.as_deref())
                                    .unwrap_or("Default"),
                                n.relay_url.as_deref().unwrap_or("Default")
                            );
                            if let Some(fingerprint) = n.fingerprint {
                                println!("   Key fingerprint: {}", fingerprint);
                            }
                        }
                    }
                }
                Err(e) => eprintln!("Error: {}", e),
            }
            return Ok(());
        }

        if let Some(connect_str) = args.connect {
            let mut payload = parse_connect_string(&connect_str)?;
            payload.relay_url = payload.relay_url.or(Some(args.relay));
            payload.node_type = args.node_type.or(payload.node_type);
            match http_client.connect_node(&payload).await {
                Ok(msg) => println!("✓ {}", msg),
                Err(e) => {
                    eprintln!("Error: {}", e);
                    std::process::exit(1);
                }
            }
            return Ok(());
        }

        // If invoked without arguments when daemon is running, show status
        println!("yumed is already running on http://127.0.0.1:{}", args.port);
        if let Ok(health) = http_client.get_health().await {
            println!("Active running nodes ({}):", health.active_nodes.len());
            for id in health.active_nodes {
                println!(" - {}", id);
            }
        }
        return Ok(());
    }

    // 2. No daemon instance running
    if args.list {
        println!("yumed daemon is not currently running.");
        return Ok(());
    }

    if let Some(ref stop_val) = args.stop {
        let target_node = stop_val.trim();
        if target_node.is_empty() {
            println!("yumed daemon is not currently running.");
            return Ok(());
        } else {
            let is_mock = args.mock;
            let node_manager = NodeManager::new(work_dir.clone(), is_mock, args.local_url.clone());
            match node_manager.stop_node(target_node).await {
                Ok(msg) => {
                    println!("✓ {}", msg);
                    return Ok(());
                }
                Err(e) => {
                    eprintln!("Error: {}", e);
                    std::process::exit(1);
                }
            }
        }
    }

    if let Some(ref node_id) = args.disconnect {
        let is_mock = args.mock;
        let node_manager = NodeManager::new(work_dir.clone(), is_mock, args.local_url.clone());
        match node_manager.disconnect_node(node_id.trim()).await {
            Ok(msg) => {
                println!("✓ {}", msg);
                return Ok(());
            }
            Err(e) => {
                eprintln!("Error: {}", e);
                std::process::exit(1);
            }
        }
    }

    // Launch as the primary background daemon!
    let subscriber = FmtSubscriber::builder()
        .with_max_level(Level::INFO)
        .finish();
    let _ = tracing::subscriber::set_global_default(subscriber);

    info!("Starting primary yumed daemon process (Work Dir: {})...", work_dir.display());

    let is_mock = args.mock;
    let mut node_manager = NodeManager::new(work_dir.clone(), is_mock, args.local_url);
    node_manager.set_default_relay_url(Some(args.relay.clone()));
    let node_manager = Arc::new(node_manager);

    // Auto-resume saved node connections from config.json (only enabled nodes)
    let mgr_for_resume = Arc::clone(&node_manager);
    tokio::spawn(async move {
        if let Err(e) = mgr_for_resume.load_and_resume_config().await {
            warn!("Error loading saved node config: {}", e);
        }
    });

    // If --start <node_id> was passed, explicitly start that node
    if let Some(ref node_id) = args.start {
        let mgr = Arc::clone(&node_manager);
        let n_id = node_id.trim().to_string();
        tokio::spawn(async move {
            if let Err(e) = mgr.start_node(&n_id).await {
                error!("Failed to start node '{}': {}", n_id, e);
            }
        });
    }

    // If --connect was also supplied on startup, connect that node
    if let Some(connect_str) = args.connect {
        let mut payload = parse_connect_string(&connect_str)?;
        payload.relay_url = payload.relay_url.or(Some(args.relay.clone()));
        payload.node_type = args.node_type.or(payload.node_type);
        let node_id = payload.node_id.clone();
        let mgr = Arc::clone(&node_manager);
        tokio::spawn(async move {
            match mgr.connect(payload).await {
                Ok(msg) => println!("✓ {}", msg),
                Err(e) => {
                    eprintln!("\n❌ Failed to launch node '{}': {}\n", node_id, e);
                }
            }
        });
    }

    // Start local HTTP server for CLI forwarding and Browser direct communication
    let mgr_for_http = Arc::clone(&node_manager);
    let host = args.host.clone();
    let port = args.port;
    let allowed_origins = args.allowed_origins;
    tokio::spawn(async move {
        if let Err(e) = local_server::run_local_server(&host, port, mgr_for_http, &allowed_origins).await {
            error!("Local HTTP server error on {}:{}: {}", host, port, e);
        }
    });

    tokio::select! {
        _ = shutdown_signal() => {}
        _ = node_manager.shutdown.notified() => {}
    }
    info!("Stopping yumed...");

    // Does not wait for a node that is still downloading
    let _ = tokio::time::timeout(std::time::Duration::from_secs(6), node_manager.stop_all()).await;
    info!("yumed daemon shutdown complete.");
    Ok(())
}

/// Ctrl+C, or being stopped by the system, for example by systemd.
async fn shutdown_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{signal, SignalKind};
        if let Ok(mut term) = signal(SignalKind::terminate()) {
            tokio::select! {
                _ = tokio::signal::ctrl_c() => {}
                _ = term.recv() => {}
            }
            return;
        }
    }
    let _ = tokio::signal::ctrl_c().await;
}

fn parse_connect_string(s: &str) -> anyhow::Result<ConnectPayload> {
    let trimmed = s.trim();

    // Case 1: Encoded base64 string starting with ym1_ or JSON base64
    if trimmed.starts_with("ym1_") || trimmed.starts_with("ey") {
        let raw_b64 = trimmed.strip_prefix("ym1_").unwrap_or(trimmed);
        let decoded = decode_b64(raw_b64)?;
        let payload: EncodedConnectPayload = serde_json::from_slice(&decoded)
            .map_err(|e| anyhow::anyhow!("Failed to parse connect payload JSON: {}", e))?;

        return Ok(ConnectPayload {
            node_id: payload.id,
            token: payload.token,
            relay_url: payload.relay,
            model_source: payload.model,
            model_name: payload.name,
            node_type: payload.node_type,
            pairing_secret: payload.pair,
        });
    }

    // Case 2: Plain id:token string
    let parts: Vec<&str> = trimmed.splitn(2, ':').collect();
    if parts.len() == 2 && !parts[0].trim().is_empty() && !parts[1].trim().is_empty() {
        return Ok(ConnectPayload {
            node_id: parts[0].trim().to_string(),
            token: parts[1].trim().to_string(),
            relay_url: None,
            model_source: None,
            model_name: None,
            node_type: None,
            pairing_secret: None,
        });
    }

    anyhow::bail!(
        "Invalid connect credentials '{}'. Expected encoded string 'ym1_<token>' or '<node_id>:<token>'.",
        s
    );
}

fn decode_b64(input: &str) -> anyhow::Result<Vec<u8>> {
    // Try URL safe first, then standard base64
    if let Ok(bytes) = BASE64_URL_SAFE_NO_PAD.decode(input) {
        return Ok(bytes);
    }
    if let Ok(bytes) = BASE64_STANDARD.decode(input) {
        return Ok(bytes);
    }
    if let Ok(bytes) = BASE64_STANDARD_NO_PAD.decode(input) {
        return Ok(bytes);
    }
    BASE64_URL_SAFE
        .decode(input)
        .map_err(|e| anyhow::anyhow!("Base64 decode error: {}", e))
}
