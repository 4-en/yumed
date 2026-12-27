use base64::prelude::*;
use clap::Parser;
use serde::Deserialize;
use std::path::PathBuf;
use std::sync::Arc;
use tracing::{error, info, warn, Level};
use tracing_subscriber::FmtSubscriber;

use yume_engine::access::Access;
use yume_engine::autostart::Autostart;
use yume_engine::engine::describe_minutes;
use yume_engine::llama_installer::LlamaInstaller;
use yume_engine::local_server::{
    self, ConnectPayload, LocalDaemonClient, DEFAULT_LOCAL_PORT,
};
use yume_engine::node_manager::{NodeManager, RETRY_DELAY};
use yume_engine::own_programs;
use yume_engine::storage::StorageOptions;
use yume_engine::update::{self, Updater};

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

    /// Free the memory for something else, such as a game: unload all models and load none for this long, e.g. 3h or
    /// 90m, or until --resume. Storage nodes stay available
    #[arg(long, value_name = "TIME", num_args = 0..=1, value_parser = parse_minutes)]
    pause: Option<Option<u64>>,

    /// End a pause early
    #[arg(long, conflicts_with = "pause")]
    resume: bool,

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

    /// Node type ('llm', 'image', 'video' or 'storage')
    #[arg(long = "type", env = "YUME_NODE_TYPE")]
    node_type: Option<String>,

    /// For a storage node: an existing folder for its files, for example on a larger drive
    #[arg(long, value_name = "FOLDER")]
    storage_dir: Option<PathBuf>,

    /// For a storage node: how many GB it may use. Can be changed later with the same command
    #[arg(long, value_name = "GB", value_parser = clap::value_parser!(u64).range(1..))]
    storage_limit: Option<u64>,

    /// Enable verbose logging for llama.cpp sidecar process
    #[arg(long, env = "YUME_LLAMA_VERBOSE")]
    verbose_llama: bool,

    /// Start yumed in the background together with this computer
    #[arg(long, value_name = "on|off", value_parser = parse_on_off)]
    autostart: Option<bool>,

    /// Install the newest version
    #[arg(long)]
    update: bool,

    /// Install new versions by itself, while no model is used
    #[arg(long, value_name = "on|off", value_parser = parse_on_off)]
    auto_update: Option<bool>,

    /// Use your own llama-server for all chat models, or "default" for the one that yumed downloads
    #[arg(long, value_name = "PROGRAM")]
    llama_server: Option<PathBuf>,

    /// More options for llama-server, separated by spaces, e.g. "--ctx-size 8192 --gpu-layers 0". Empty for none
    #[arg(long, value_name = "OPTIONS", allow_hyphen_values = true)]
    llama_args: Option<String>,

    /// Use your own sd-server for images and videos, or "default" for the one that yumed downloads
    #[arg(long, value_name = "PROGRAM")]
    sd_server: Option<PathBuf>,

    /// Let other programs on this computer use your nodes, with the command from the web app, or "off" to end that
    #[arg(long = "use", value_name = "ACCESS")]
    use_access: Option<String>,

    /// Show the address, key and models for other programs
    #[arg(long, conflicts_with = "use_access")]
    api: bool,

    /// Used by the install script after it has put the program into its place
    #[arg(long, hide = true)]
    installed: bool,

    /// Set after an update, while the old version is still ending
    #[arg(long, hide = true)]
    after_update: bool,

    /// Set when the system starts yumed
    #[arg(long, hide = true)]
    service: bool,
}

fn parse_on_off(value: &str) -> Result<bool, String> {
    match value {
        "on" => Ok(true),
        "off" => Ok(false),
        _ => Err("expected on or off".to_string()),
    }
}

/// A number of hours, or of minutes with an "m".
fn parse_minutes(value: &str) -> Result<u64, String> {
    let value = value.trim().to_lowercase();
    let (number, unit) = match value.strip_suffix('m') {
        Some(number) => (number, 1.0),
        None => (value.strip_suffix('h').unwrap_or(&value), 60.0),
    };
    match number.trim().parse::<f64>() {
        Ok(number) if number > 0.0 && number * unit <= 7.0 * 24.0 * 60.0 => Ok((number * unit).ceil() as u64),
        _ => Err("expected a time like 3h or 90m, at most 7 days (168h)".to_string()),
    }
}

impl Args {
    fn storage_options(&self) -> Option<StorageOptions> {
        // The daemon may run in another folder
        let dir = self.storage_dir.as_ref().map(|dir| std::path::absolute(dir).unwrap_or_else(|_| dir.clone()));
        let options = StorageOptions { dir, limit_gb: self.storage_limit };
        (options != StorageOptions::default()).then_some(options)
    }

    /// The options that a yumed in the background needs to behave like this one.
    fn for_service(&self) -> Vec<String> {
        let mut args = Vec::new();
        let mut add = |name: &str, value: String| args.extend([name.to_string(), value]);
        if self.relay != yume_engine::DEFAULT_RELAY_URL {
            add("--relay", self.relay.clone());
        }
        if self.port != DEFAULT_LOCAL_PORT {
            add("--port", self.port.to_string());
        }
        if self.host != "127.0.0.1" {
            add("--host", self.host.clone());
        }
        if let Some(url) = &self.local_url {
            add("--local-url", url.clone());
        }
        if let Some(dir) = &self.work_dir {
            let dir = std::path::absolute(dir).unwrap_or_else(|_| dir.clone());
            add("--work-dir", dir.to_string_lossy().into_owned());
        }
        for origin in &self.allowed_origins {
            add("--allow-origin", origin.clone());
        }
        if self.mock {
            args.push("--mock".to_string());
        }
        args
    }
}

/// Asks once whether yumed should start automatically. No terminal means no question.
fn ask_autostart(work_dir: &std::path::Path) -> bool {
    use std::io::{IsTerminal, Write};
    let path = work_dir.join("config.json");
    let mut config = NodeManager::load_config_file(&path);
    if config.autostart_asked || !std::io::stdin().is_terminal() || !std::io::stdout().is_terminal() {
        return false;
    }
    println!("yumed has to be running so that you can reach your models from other devices.");
    print!("Start it automatically in the background with this computer? [Y/n] ");
    let _ = std::io::stdout().flush();
    let mut answer = String::new();
    if !matches!(std::io::stdin().read_line(&mut answer), Ok(n) if n > 0) {
        return false;
    }
    config.autostart_asked = true;
    let _ = NodeManager::save_config_file(&path, &config);
    let yes = !answer.trim().to_lowercase().starts_with('n');
    if !yes {
        println!("OK. You can change this later with: yumed --autostart on");
    }
    yes
}

async fn stop_and_wait(client: &LocalDaemonClient) -> anyhow::Result<()> {
    client.stop_daemon().await?;
    for _ in 0..60 {
        if !client.is_running().await {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(250)).await;
    }
    Ok(())
}

/// For the list of nodes that other programs may use
const LIST_PATIENCE: std::time::Duration = std::time::Duration::from_secs(20);

/// What to enter in other programs
/// `here`: the nodes that run in this yumed
async fn show_api(access: &Access, work_dir: &std::path::Path, port: u16, here: &[String]) -> anyhow::Result<()> {
    println!("Other programs can use your nodes with an OpenAI-compatible API:");
    println!("  Address (base URL): http://localhost:{port}/v1");
    println!("  API key:            {}", access.local_key);
    let nodes = access.nodes(&reqwest::Client::new(), work_dir, LIST_PATIENCE).await?;
    if nodes.is_empty() {
        println!("  Models:             none yet. Allow other programs on the page of a node in the web app.");
    }
    for (i, node) in nodes.iter().enumerate() {
        let label = if i == 0 { "Models:" } else { "" };
        let note = if here.contains(&node.id) { Some("on this computer, used without the relay") } else { node.problem() };
        println!("  {label:<19} {}{}", node.model, note.map(|n| format!("  ({n})")).unwrap_or_default());
    }
    println!("The key only works on this computer. Requests are encrypted before they leave it.");
    Ok(())
}

/// Checks and saves the owner's own programs. Nothing is saved if one of them does not work.
fn choose_programs(args: &Args, work_dir: &std::path::Path) -> anyhow::Result<()> {
    let choose = |given: &std::path::Path| -> anyhow::Result<Option<PathBuf>> {
        if given == std::path::Path::new("default") {
            return Ok(None);
        }
        let program = own_programs::find(given)?;
        own_programs::check(&program)?;
        Ok(Some(program))
    };
    let path = work_dir.join("config.json");
    let mut config = NodeManager::load_config_file(&path);
    if let Some(given) = &args.llama_server {
        config.llama_server = choose(given)?;
        match &config.llama_server {
            None => println!("✓ Chat models use the llama-server of yumed."),
            Some(program) => {
                println!("✓ Chat models use {}.", program.display());
                println!("  Runs on: {}", LlamaInstaller::device(program).as_deref().unwrap_or("the processor"));
                let build = LlamaInstaller::get_binary_build_number(program);
                if build.is_none_or(|build| build < LlamaInstaller::MIN_SUPPORTED_BUILD) {
                    let build = build.map_or("unknown".to_string(), |build| build.to_string());
                    let wanted = LlamaInstaller::MIN_SUPPORTED_BUILD;
                    println!("  Its build is {build}. Some suggested models need {wanted} or newer.");
                }
            }
        }
    }
    if let Some(text) = &args.llama_args {
        config.llama_args = own_programs::parse_args(text)?;
        println!("✓ More options for llama-server: {}", if config.llama_args.is_empty() { "none" } else { text });
    }
    if let Some(given) = &args.sd_server {
        config.sd_server = choose(given)?;
        match &config.sd_server {
            None => println!("✓ Images and videos use the sd-server of yumed."),
            Some(program) => println!("✓ Images and videos use {}.", program.display()),
        }
    }
    NodeManager::save_config_file(&path, &config)
}

/// Turns on updates, unless the user decided otherwise, and replaces a yumed that is still running.
async fn after_install(
    args: &Args, work_dir: &std::path::Path, autostart: &Autostart, client: &LocalDaemonClient, was_running: bool,
) -> anyhow::Result<()> {
    if was_running {
        stop_and_wait(client).await?;
    }
    // Only now, since an older version would remove what it does not know
    let path = work_dir.join("config.json");
    let mut config = NodeManager::load_config_file(&path);
    let auto_update = args.auto_update.or(config.auto_update).unwrap_or(true);
    config.auto_update = Some(auto_update);
    NodeManager::save_config_file(&path, &config)?;
    if auto_update {
        println!("It installs new versions by itself. To turn that off: yumed --auto-update off");
    }
    if was_running && autostart.is_enabled() {
        start_in_background(autostart, client).await?;
        println!("✓ yumed was started again in the background.");
    } else if was_running {
        println!("yumed was stopped for this. Start it again with: yumed");
    }
    Ok(())
}

/// Starts yumed in the background and waits until it answers.
async fn start_in_background(autostart: &Autostart, client: &LocalDaemonClient) -> anyhow::Result<()> {
    autostart.start_now()?;
    for _ in 0..40 {
        if client.is_running().await {
            return Ok(());
        }
        tokio::time::sleep(std::time::Duration::from_millis(250)).await;
    }
    anyhow::bail!("yumed was started in the background, but does not answer")
}

const WEBSITE: &str = "https://yume.host/dashboard";

/// Opens the website, unless this computer is used remotely or has no screen.
fn open_website() {
    let remote = std::env::var_os("SSH_CONNECTION").is_some();
    let no_screen = cfg!(target_os = "linux")
        && std::env::var_os("DISPLAY").is_none()
        && std::env::var_os("WAYLAND_DISPLAY").is_none();
    println!("Next: add a node at {WEBSITE}");
    if remote || no_screen {
        println!("There, copy the launch command of the node and run it on this computer.");
        return;
    }
    let (program, args): (&str, &[&str]) = if cfg!(target_os = "macos") {
        ("open", &[])
    } else if cfg!(windows) {
        ("explorer", &[])
    } else {
        ("xdg-open", &[])
    };
    let _ = std::process::Command::new(program)
        .args(args)
        .arg(WEBSITE)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn();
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
    let autostart = Autostart::new(args.for_service())?;
    let storage_options = args.storage_options();
    let work_dir = args.work_dir.clone().unwrap_or_else(local_server::get_default_work_dir);
    std::fs::create_dir_all(&work_dir)?;

    let http_client = LocalDaemonClient::new(args.port);

    let mut running = http_client.is_running().await;
    if args.after_update {
        for _ in 0..80 {
            if !running {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(250)).await;
            running = http_client.is_running().await;
        }
    }

    if args.installed {
        return after_install(&args, &work_dir, &autostart, &http_client, running).await;
    }

    if let Some(on) = args.auto_update {
        let path = work_dir.join("config.json");
        let mut config = NodeManager::load_config_file(&path);
        config.auto_update = Some(on);
        NodeManager::save_config_file(&path, &config)?;
        println!("✓ yumed {} new versions by itself.", if on { "now installs" } else { "no longer installs" });
        return Ok(());
    }

    if args.llama_server.is_some() || args.llama_args.is_some() || args.sd_server.is_some() {
        if let Err(e) = choose_programs(&args, &work_dir) {
            eprintln!("Error: {e:#}");
            std::process::exit(1);
        }
        if running && autostart.is_enabled() {
            stop_and_wait(&http_client).await?;
            start_in_background(&autostart, &http_client).await?;
            println!("✓ yumed was started again to use this.");
        } else if running {
            println!("Restart yumed to use this.");
        }
        return Ok(());
    }

    if args.update {
        let updated = if running {
            http_client.update().await
        } else {
            let updater = Updater::new(autostart.exe.clone(), &work_dir);
            async {
                let latest = updater.check().await?;
                if let Some(version) = &latest {
                    let note = if updater.uses_cargo() { " cargo compiles it, which can take several minutes." } else { "" };
                    println!("Installing yumed {version}...{note}");
                    updater.install(version).await?;
                }
                Ok(latest)
            }
            .await
        };
        match updated {
            Ok(Some(version)) => println!("✓ yumed was updated to {version}."),
            Ok(None) => println!("✓ yumed {} is the newest version.", update::CURRENT),
            Err(e) => {
                eprintln!("Error: {e:#}");
                std::process::exit(1);
            }
        }
        return Ok(());
    }

    if let Some(on) = args.autostart {
        let path = work_dir.join("config.json");
        let mut config = NodeManager::load_config_file(&path);
        config.autostart_asked = true;
        NodeManager::save_config_file(&path, &config)?;
        if on {
            let note = autostart.enable()?;
            println!("✓ yumed now starts automatically. {}", note.unwrap_or_default());
            if !running {
                start_in_background(&autostart, &http_client).await?;
                println!("✓ yumed is running in the background. Stop it with: yumed --stop");
            }
        } else {
            autostart.disable()?;
            println!("✓ yumed no longer starts automatically.");
        }
        return Ok(());
    }

    if args.pause.is_some() || args.resume {
        if !running {
            println!("yumed is not running, so it needs no memory.");
            return Ok(());
        }
        let result = match args.pause {
            Some(minutes) => http_client.pause(minutes).await,
            None => http_client.resume().await,
        };
        match result {
            Ok(msg) => println!("✓ {msg}"),
            Err(e) => {
                eprintln!("Error: {e}");
                std::process::exit(1);
            }
        }
        return Ok(());
    }

    let here = match running && (args.api || args.use_access.is_some()) {
        true => http_client.get_health().await?.active_nodes,
        false => Vec::new(),
    };
    if let Some(text) = &args.use_access {
        if text == "off" {
            let was_on = Access::remove(&work_dir)?;
            println!("{}", if was_on { "✓ Other programs can no longer use your nodes." } else { "This was not set up." });
            println!("Also remove this computer in the web app, under Nodes, Other programs.");
            return Ok(());
        }
        let access = Access::from_command(text, &work_dir)?;
        // Before it replaces one that works
        access.nodes(&reqwest::Client::new(), &work_dir, LIST_PATIENCE).await?;
        access.save(&work_dir)?;
        println!("✓ This computer is connected.");
        show_api(&access, &work_dir, args.port, &here).await?;
        if running {
            let version = http_client.get_health().await?.version;
            if version != update::CURRENT {
                println!("Restart yumed to use this: version {version} is still running.");
            }
            return Ok(());
        }
        let is_background = autostart.is_enabled() || (ask_autostart(&work_dir) && autostart.enable().is_ok());
        if is_background {
            start_in_background(&autostart, &http_client).await?;
            println!("✓ yumed is running in the background.");
        } else {
            println!("yumed has to be running for this. Start it with: yumed");
        }
        return Ok(());
    }

    if args.api {
        let Some(access) = Access::load(&work_dir)? else {
            println!("This is not set up. Open the web app, and there Nodes, Other programs: {WEBSITE}");
            return Ok(());
        };
        show_api(&access, &work_dir, args.port, &here).await?;
        if !running {
            println!("yumed is not running. Start it with: yumed");
        }
        return Ok(());
    }

    // Starting yumed by hand: in the background if it is set up that way, otherwise here
    let starts_daemon = !args.service && !args.list && args.stop.is_none() && args.disconnect.is_none();
    if !running && starts_daemon {
        let first_run = !NodeManager::load_config_file(&work_dir.join("config.json")).autostart_asked;
        let interactive = {
            use std::io::IsTerminal;
            std::io::stdin().is_terminal() && std::io::stdout().is_terminal()
        };
        let mut background = interactive && autostart.is_enabled();
        if !background && ask_autostart(&work_dir) {
            match autostart.enable() {
                Ok(note) => {
                    background = true;
                    if let Some(note) = note {
                        println!("{note}");
                    }
                }
                Err(e) => println!("That did not work: {e:#}\nyumed runs here instead. Keep this window open."),
            }
        }
        if background {
            match start_in_background(&autostart, &http_client).await {
                Ok(()) => {
                    running = true;
                    println!("✓ yumed is running in the background. You can close this window.");
                }
                Err(e) => println!("{e:#}\nyumed runs here instead. Keep this window open."),
            }
        }
        if first_run && interactive && args.connect.is_none() && args.start.is_none() {
            open_website();
            if running {
                return Ok(());
            }
        }
    }

    // 1. Try connecting to existing daemon via HTTP loopback socket
    if running {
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
            match show_progress(&http_client, http_client.start_node(node_id.trim())).await {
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
                    if let Some(pause) = resp.pause {
                        println!(
                            "Models are paused{}. Resume them with: yumed --resume",
                            pause.minutes_left().map(|minutes| format!(" for another {}", describe_minutes(minutes))).unwrap_or_default()
                        );
                    }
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
                        print_device(&http_client).await;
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
            payload.storage = storage_options;
            match show_progress(&http_client, http_client.connect_node(&payload)).await {
                Ok(msg) => {
                    println!("✓ {}", msg);
                    print_device(&http_client).await;
                }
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
    let _ = std::fs::remove_file(update::old_exe(&autostart.exe)); // left on Windows
    let command = autostart.command();
    let updater = Updater::new(autostart.exe.clone(), &work_dir);
    updater.clean();
    node_manager.updater = Some(updater);
    node_manager.autostart = Some(autostart);
    let node_manager = Arc::new(node_manager);

    // Auto-resume saved node connections from config.json (only enabled nodes)
    let mgr_for_resume = Arc::clone(&node_manager);
    tokio::spawn(async move {
        if let Err(e) = mgr_for_resume.load_and_resume_config().await {
            warn!("Error loading saved node config: {}", e);
        }
        mgr_for_resume.supervise(RETRY_DELAY).await;
    });

    let mgr_for_activity = Arc::clone(&node_manager);
    tokio::spawn(async move { mgr_for_activity.watch_activity().await });

    let mgr_for_update = Arc::clone(&node_manager);
    // Not all computers at the same time
    let delay = std::time::Duration::from_secs(rand::Rng::gen_range(&mut rand::thread_rng(), 5 * 60..60 * 60));
    tokio::spawn(async move { mgr_for_update.keep_updated(delay).await });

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
        payload.storage = storage_options;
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

    let is_updated = tokio::select! {
        _ = shutdown_signal() => false,
        _ = node_manager.shutdown.notified() => false,
        _ = node_manager.restart.notified() => {
            // The answer to whoever asked for the update
            tokio::time::sleep(std::time::Duration::from_millis(300)).await;
            true
        }
    };
    info!("Stopping yumed...");

    // Does not wait for a node that is still downloading
    let _ = tokio::time::timeout(std::time::Duration::from_secs(6), node_manager.stop_all()).await;
    info!("yumed daemon shutdown complete.");
    if is_updated {
        anyhow::bail!("The new version could not be started: {}", update::restart(&command));
    }
    Ok(())
}

/// Says what yumed does until `work` is done, since a download can take an hour.
async fn show_progress<T>(client: &LocalDaemonClient, work: impl std::future::Future<Output = T>) -> T {
    use std::io::{IsTerminal, Write};
    let is_terminal = std::io::stdout().is_terminal();
    println!("Setting up the node. You can close this window; yumed continues in the background.");
    let mut shown = String::new();
    let mut since = std::time::Instant::now();
    let mut work = std::pin::pin!(work);
    let result = loop {
        tokio::select! {
            result = &mut work => break result,
            _ = tokio::time::sleep(std::time::Duration::from_millis(500)) => {}
        }
        let Ok(status) = client.list_nodes().await else { continue };
        let is_download = status.download.is_some();
        let text = match status.download {
            Some(download) => download.describe(),
            None => status.step.unwrap_or_else(|| "Working".to_string()),
        };
        // In a file, only what is new. Not each percent of a download.
        let name = if is_download { text.split(':').next().unwrap_or_default().to_string() } else { text.clone() };
        let is_new = name != shown;
        if is_new {
            shown = name;
            since = std::time::Instant::now();
        }
        if is_terminal {
            let time = if is_download { String::new() } else { format!("... {} s", since.elapsed().as_secs()) };
            print!("\r\x1b[K{text}{time}");
            let _ = std::io::stdout().flush();
        } else if is_new {
            println!("{shown}...");
        }
    };
    if is_terminal {
        print!("\r\x1b[K");
    }
    result
}

/// Otherwise nobody notices that a driver is missing, only that the answers are slow.
async fn print_device(client: &LocalDaemonClient) {
    let Ok(status) = client.list_nodes().await else { return };
    if let Some(card) = status.chat_device {
        println!("Chat models use the graphics card: {card}");
    } else if status.chat_uses_cpu {
        println!("Chat models run on the processor, because no usable graphics card was found.");
        println!("If this computer has one, install or update its driver and restart the computer.");
    }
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
            storage: None,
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
            storage: None,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pause_times() {
        for (text, minutes) in [("3h", 180), ("90m", 90), ("2", 120), ("1.5h", 90), (" 1 H", 60), ("0.1m", 1), ("168h", 10080)] {
            assert_eq!(parse_minutes(text), Ok(minutes), "{text}");
        }
        for wrong in ["", "h", "0", "-1h", "169h", "soon", "nan", "inf"] {
            assert!(parse_minutes(wrong).is_err(), "{wrong}");
        }
        let pause = |args: &[&str]| Args::parse_from([&["yumed"], args].concat()).pause;
        assert_eq!((pause(&[]), pause(&["--pause"]), pause(&["--pause", "2h"])), (None, Some(None), Some(Some(120))));
    }
}
