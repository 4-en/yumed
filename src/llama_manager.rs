use crate::tools::{self, ToolUse, Tools};
use anyhow::{anyhow, Context, Result};
use reqwest::Client;
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tokio::sync::{oneshot, Mutex};
use tracing::{info, warn};

const MODEL_LOAD_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(300);

/// A piece of a reply, in the order in which the user should see them.
#[derive(Debug, Clone, PartialEq)]
pub enum ReplyPart {
    Text(String),
    Tool(ToolUse),
}

/// What the model said in one go
#[derive(Default)]
struct Answer {
    text: String,
    reasoning: String,
    calls: Vec<Value>,
}

impl Answer {
    /// Calls arrive in pieces: first the name, then parts of the arguments.
    fn add_call(&mut self, piece: &Value) {
        let index = piece["index"].as_u64().unwrap_or(0) as usize;
        // More calls at once than any tool needs are ignored
        if index > self.calls.len() || index >= tools::MAX_USES {
            return;
        }
        if index == self.calls.len() {
            self.calls.push(json!({
                "id": format!("call_{index}"), "type": "function", "function": { "name": "", "arguments": "" }
            }));
        }
        let call = &mut self.calls[index];
        if let Some(id) = piece["id"].as_str().filter(|id| !id.is_empty()) {
            call["id"] = json!(id);
        }
        for field in ["name", "arguments"] {
            if let Some(text) = piece["function"][field].as_str() {
                let whole = format!("{}{text}", call["function"][field].as_str().unwrap_or_default());
                call["function"][field] = json!(whole);
            }
        }
    }
}

pub struct LlamaManager {
    pub tools: Tools,
    /// Options that suit the model
    pub model_args: Mutex<Vec<String>>,
    /// Whether to ask the model first if a message needs a search
    pub checks_before_search: AtomicBool,
    pub work_dir: PathBuf,
    bin_path: PathBuf,
    model_path: PathBuf,
    local_api_url: Option<String>,
    mock: bool,
    /// Ends the watcher of the running server, and the watcher itself
    stop_signal: Arc<Mutex<Option<(oneshot::Sender<()>, tokio::task::JoinHandle<()>)>>>,
    active_port: Arc<Mutex<Option<u16>>>,
    recent_logs: Arc<Mutex<VecDeque<String>>>,
    is_intentional_stop: Arc<AtomicBool>,
    crash_sender: Arc<Mutex<Option<tokio::sync::mpsc::Sender<String>>>>,
    http_client: Client,
}

impl LlamaManager {
    pub fn new(
        work_dir: PathBuf,
        local_api_url: Option<String>,
        mock: bool,
        bin_override: Option<PathBuf>,
        model_override: Option<PathBuf>,
    ) -> Self {
        let bin_path = bin_override.unwrap_or_else(|| work_dir.join("bin").join("llama-server"));
        let model_path = model_override
            .unwrap_or_else(|| work_dir.join("models").join("default-model.gguf"));

        Self {
            tools: Tools::default(),
            model_args: Mutex::new(Vec::new()),
            checks_before_search: AtomicBool::new(false),
            work_dir,
            bin_path,
            model_path,
            local_api_url,
            mock,
            stop_signal: Arc::new(Mutex::new(None)),
            active_port: Arc::new(Mutex::new(None)),
            recent_logs: Arc::new(Mutex::new(VecDeque::with_capacity(50))),
            is_intentional_stop: Arc::new(AtomicBool::new(false)),
            crash_sender: Arc::new(Mutex::new(None)),
            http_client: Client::builder()
                // Limits the wait for the next piece, not the whole reply: that can take many minutes
                .connect_timeout(std::time::Duration::from_secs(10))
                .read_timeout(std::time::Duration::from_secs(300))
                .build()
                .unwrap_or_default(),
        }
    }

    pub async fn set_crash_sender(&self, tx: tokio::sync::mpsc::Sender<String>) {
        let mut lock = self.crash_sender.lock().await;
        *lock = Some(tx);
    }

    pub async fn start_llama_server(&self, port: u16) -> Result<()> {
        if self.mock || self.local_api_url.is_some() {
            info!("Using mock/external backend mode. Skipping spawning internal llama-server.");
            return Ok(());
        }

        if !self.bin_path.exists() {
            return Err(anyhow!("llama-server binary does not exist at {}", self.bin_path.display()));
        }
        if !self.model_path.exists() {
            return Err(anyhow!("GGUF model file does not exist at {}", self.model_path.display()));
        }

        info!(
            "Spawning llama-server sidecar process: {} --model {} --port {} --host 127.0.0.1",
            self.bin_path.display(),
            self.model_path.display(),
            port
        );

        let mut cmd = tokio::process::Command::new(&self.bin_path);
        cmd.arg("--model")
            .arg(&self.model_path)
            .arg("--port")
            .arg(port.to_string())
            .arg("--host")
            .arg("127.0.0.1")
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .kill_on_drop(true);

        if let Some(parent) = self.bin_path.parent() {
            let cur_ld = std::env::var("LD_LIBRARY_PATH").unwrap_or_default();
            cmd.env("LD_LIBRARY_PATH", format!("{}:{}", parent.display(), cur_ld));
        }

        // Enough for long conversations. The full size of current models would fill the whole
        // graphics memory. llama.cpp itself decides how much of the model fits on the card.
        cmd.arg("--ctx-size").arg("32768");
        cmd.args(self.model_args.lock().await.iter());

        let is_verbose = std::env::var("YUME_LLAMA_VERBOSE")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);

        if !is_verbose {
            cmd.arg("--log-verbosity").arg("2");
        }

        self.is_intentional_stop.store(false, Ordering::SeqCst);
        let mut child = cmd.spawn().with_context(|| {
            format!("Failed to spawn llama-server process at {}", self.bin_path.display())
        })?;

        let logs = Arc::clone(&self.recent_logs);
        {
            let mut l = logs.lock().await;
            l.clear();
        }

        if let Some(stdout) = child.stdout.take() {
            let l_clone = Arc::clone(&logs);
            tokio::spawn(async move {
                use tokio::io::AsyncBufReadExt;
                let mut reader = tokio::io::BufReader::new(stdout).lines();
                while let Ok(Some(line)) = reader.next_line().await {
                    if is_verbose {
                        tracing::info!("[llama-server] {}", line);
                    } else {
                        let lower = line.to_lowercase();
                        if lower.contains("error") || lower.contains("failed") {
                            tracing::error!("[llama-server] {}", line);
                        } else if lower.contains("warn") {
                            tracing::warn!("[llama-server] {}", line);
                        } else {
                            tracing::debug!("[llama-server] {}", line);
                        }
                    }
                    let mut l = l_clone.lock().await;
                    if l.len() >= 40 {
                        l.pop_front();
                    }
                    l.push_back(line);
                }
            });
        }

        if let Some(stderr) = child.stderr.take() {
            let l_clone = Arc::clone(&logs);
            tokio::spawn(async move {
                use tokio::io::AsyncBufReadExt;
                let mut reader = tokio::io::BufReader::new(stderr).lines();
                while let Ok(Some(line)) = reader.next_line().await {
                    if is_verbose {
                        tracing::info!("[llama-server] {}", line);
                    } else {
                        let lower = line.to_lowercase();
                        if lower.contains("error") || lower.contains("failed") {
                            tracing::error!("[llama-server] {}", line);
                        } else if lower.contains("warn") {
                            tracing::warn!("[llama-server] {}", line);
                        } else {
                            tracing::debug!("[llama-server] {}", line);
                        }
                    }
                    let mut l = l_clone.lock().await;
                    if l.len() >= 40 {
                        l.pop_front();
                    }
                    l.push_back(line);
                }
            });
        }

        // Poll for server readiness or immediate exit
        // Large models can take minutes to load from a slow disk; a crash is noticed right away
        let start_time = std::time::Instant::now();
        let health_url = format!("http://127.0.0.1:{}/health", port);
        let mut is_ready = false;

        while start_time.elapsed() < MODEL_LOAD_TIMEOUT {
            // 1. Check if child exited
            if let Ok(Some(status)) = child.try_wait() {
                tokio::time::sleep(tokio::time::Duration::from_millis(60)).await;
                let err_details = Self::extract_error_summary(&logs).await;
                return Err(anyhow!(
                    "llama-server process exited immediately with status: {}. {}",
                    status,
                    err_details
                ));
            }

            // 2. Probe health endpoint
            if let Ok(resp) = self.http_client.get(&health_url).send().await {
                if resp.status().is_success() {
                    if let Ok(body) = resp.json::<Value>().await {
                        let status_str = body.get("status").and_then(|v| v.as_str()).unwrap_or("");
                        if status_str == "ok" || status_str.is_empty() {
                            is_ready = true;
                            break;
                        } else if status_str == "loading model" {
                            tokio::time::sleep(tokio::time::Duration::from_millis(250)).await;
                            continue;
                        }
                    } else {
                        is_ready = true;
                        break;
                    }
                }
            }

            tokio::time::sleep(tokio::time::Duration::from_millis(200)).await;
        }

        if !is_ready {
            let _ = child.kill().await;
            let err_details = Self::extract_error_summary(&logs).await;
            return Err(anyhow!(
                "llama-server was not ready within {} seconds: {}",
                MODEL_LOAD_TIMEOUT.as_secs(),
                err_details
            ));
        }

        let mut port_lock = self.active_port.lock().await;
        *port_lock = Some(port);

        // Prepare stop channel and watcher
        let (stop_tx, stop_rx) = oneshot::channel();
        let intentional = Arc::clone(&self.is_intentional_stop);
        let crash_tx_lock = Arc::clone(&self.crash_sender);
        let logs_for_watch = Arc::clone(&self.recent_logs);
        let mut child_to_watch = child;

        let watcher = tokio::spawn(async move {
            tokio::select! {
                status = child_to_watch.wait() => {
                    if !intentional.load(Ordering::SeqCst) {
                        tokio::time::sleep(tokio::time::Duration::from_millis(60)).await;
                        let err_summary = Self::extract_error_summary(&logs_for_watch).await;
                        let err_msg = format!("llama-server process exited unexpectedly ({:?}): {}", status, err_summary);
                        warn!("{}", err_msg);

                        let lock = crash_tx_lock.lock().await;
                        if let Some(ref tx) = *lock {
                            let _ = tx.send(err_msg).await;
                        }
                    }
                }
                _ = stop_rx => {
                    info!("Received stop signal for llama-server process. Terminating...");
                    let _ = child_to_watch.kill().await;
                }
            }
        });
        *self.stop_signal.lock().await = Some((stop_tx, watcher));

        info!("llama-server sidecar process started successfully on port {}.", port);
        Ok(())
    }

    async fn extract_error_summary(logs: &Arc<Mutex<VecDeque<String>>>) -> String {
        let l = logs.lock().await;
        let mut err_lines: Vec<String> = Vec::new();
        for line in l.iter().rev() {
            let lower = line.to_lowercase();
            if lower.contains("error")
                || lower.contains("failed")
                || lower.contains("unknown")
                || lower.contains("invalid")
                || lower.contains("exception")
            {
                err_lines.push(line.trim().to_string());
                if err_lines.len() >= 3 {
                    break;
                }
            }
        }
        if err_lines.is_empty() {
            for line in l.iter().rev().take(2) {
                let trimmed = line.trim();
                if !trimmed.is_empty() {
                    err_lines.push(trimmed.to_string());
                }
            }
        }
        err_lines.reverse();
        if err_lines.is_empty() {
            "Check model format and GPU configuration.".to_string()
        } else {
            err_lines.join(" | ")
        }
    }

    pub async fn stop_server(&self) {
        self.is_intentional_stop.store(true, Ordering::SeqCst);
        if let Some((tx, watcher)) = self.stop_signal.lock().await.take() {
            let _ = tx.send(());
            // Otherwise yumed could exit first and leave the server running
            let _ = tokio::time::timeout(std::time::Duration::from_secs(5), watcher).await;
        }
        let mut port_lock = self.active_port.lock().await;
        *port_lock = None;
    }

    pub async fn active_port(&self) -> Option<u16> {
        *self.active_port.lock().await
    }

    /// `tools` are the names of the tools that the model may use.
    pub async fn stream_inference<F, Fut>(&self, messages: Vec<Value>, tools: &[String], on_part: F) -> Result<()>
    where
        F: FnMut(ReplyPart) -> Fut,
        Fut: std::future::Future<Output = Result<()>>,
    {
        if self.mock {
            self.stream_mock_response(&messages, tools, on_part).await
        } else {
            let target_url = if let Some(ref custom_url) = self.local_api_url {
                custom_url.clone()
            } else if let Some(port) = *self.active_port.lock().await {
                format!("http://127.0.0.1:{}", port)
            } else {
                return Err(anyhow!("llama-server engine is not active or has exited"));
            };

            self.stream_local_api_response(&target_url, messages, tools::definitions(tools), on_part).await
        }
    }

    async fn stream_mock_response<F, Fut>(&self, messages: &[Value], tools: &[String], mut on_part: F) -> Result<()>
    where
        F: FnMut(ReplyPart) -> Fut,
        Fut: std::future::Future<Output = Result<()>>,
    {
        let prompt = messages.last().and_then(|m| m["content"].as_str()).unwrap_or_default();
        let text = format!("Pong: {}", prompt);

        // Shows how a tool looks in the web app, without using it
        if let Some(query) = prompt.strip_prefix("search ").filter(|_| !tools::definitions(tools).is_empty()) {
            let mut tool = ToolUse {
                id: 0,
                name: tools::WEB_SEARCH.into(),
                input: query.into(),
                done: false,
                sources: Vec::new(),
                error: None,
            };
            on_part(ReplyPart::Tool(tool.clone())).await?;
            tool.done = true;
            tool.sources = vec![tools::Source { title: "Example".into(), url: "https://example.com/".into() }];
            on_part(ReplyPart::Tool(tool)).await?;
        }

        let words: Vec<&str> = text.split(' ').collect();
        for (i, word) in words.iter().enumerate() {
            let chunk = format!("{}{}", word, if i < words.len() - 1 { " " } else { "" });
            on_part(ReplyPart::Text(chunk)).await?;
            tokio::time::sleep(tokio::time::Duration::from_millis(35)).await;
        }

        Ok(())
    }

    /// Lets the model answer, and use tools in between.
    async fn stream_local_api_response<F, Fut>(
        &self,
        base_url: &str,
        mut messages: Vec<Value>,
        mut tools: Vec<Value>,
        mut on_part: F,
    ) -> Result<()>
    where
        F: FnMut(ReplyPart) -> Fut,
        Fut: std::future::Future<Output = Result<()>>,
    {
        let endpoint = if base_url.ends_with("/chat/completions") {
            base_url.to_string()
        } else {
            format!("{}/v1/chat/completions", base_url.trim_end_matches('/'))
        };
        if !tools.is_empty() && self.checks_before_search.load(Ordering::SeqCst) {
            // If this fails, the model can still decide to search
            if self.complete(&endpoint, &tools::search_check(&messages)).await.is_ok_and(|a| a.trim() == "no") {
                tools.clear();
            }
        }
        if !tools.is_empty() {
            tools::add_instructions(&mut messages);
        }

        let asked = messages.len();
        let mut results = Vec::new();
        let mut uses = 0;
        loop {
            if uses >= tools::MAX_USES {
                tools.clear();
                tools::ask_for_answer(&mut messages, asked, &results);
            }
            let mut payload = json!({ "model": "local-model", "messages": messages, "stream": true });
            if !tools.is_empty() {
                payload["tools"] = json!(tools);
            }
            let answer = self.stream_completion(&endpoint, &payload, &mut on_part).await?;
            if answer.calls.is_empty() || tools.is_empty() {
                return Ok(());
            }

            let mut message = json!({ "role": "assistant", "content": answer.text, "tool_calls": answer.calls });
            if !answer.reasoning.is_empty() {
                message["reasoning_content"] = json!(answer.reasoning);
            }
            messages.push(message);
            for call in &answer.calls {
                if uses >= tools::MAX_USES {
                    break;
                }
                let name = call["function"]["name"].as_str().unwrap_or_default();
                let arguments = call["function"]["arguments"].as_str().unwrap_or_default();
                let arguments: Value = serde_json::from_str(arguments).unwrap_or_default();
                let mut tool_use = ToolUse {
                    id: uses,
                    name: name.to_string(),
                    input: tools::input(&arguments),
                    done: false,
                    sources: Vec::new(),
                    error: None,
                };
                uses += 1;
                on_part(ReplyPart::Tool(tool_use.clone())).await?;

                let content = match self.tools.run(name, &arguments).await {
                    Ok(output) => {
                        tool_use.sources = output.sources;
                        output.text
                    }
                    Err(e) => {
                        tool_use.error = Some(e.to_string());
                        format!("This did not work: {e}. Tell the user if you cannot answer reliably without it.")
                    }
                };
                tool_use.done = true;
                on_part(ReplyPart::Tool(tool_use)).await?;
                results.push(content.clone());
                messages.push(json!({ "role": "tool", "tool_call_id": call["id"], "content": content }));
            }
        }
    }

    /// Returns a short answer in one piece.
    async fn complete(&self, endpoint: &str, payload: &Value) -> Result<String> {
        let response = self.http_client.post(endpoint).json(payload).send().await?.error_for_status()?;
        let answer: Value = response.json().await?;
        Ok(answer["choices"][0]["message"]["content"].as_str().unwrap_or_default().to_string())
    }

    async fn stream_completion<F, Fut>(&self, endpoint: &str, payload: &Value, on_part: &mut F) -> Result<Answer>
    where
        F: FnMut(ReplyPart) -> Fut,
        Fut: std::future::Future<Output = Result<()>>,
    {
        let mut attempts = 0;
        let max_attempts = 10;
        let mut response = None;

        while attempts < max_attempts {
            attempts += 1;
            match self.http_client.post(endpoint).json(payload).send().await {
                Ok(res) => {
                    if res.status().is_success() {
                        response = Some(res);
                        break;
                    } else if attempts == max_attempts {
                        return Err(anyhow!("Local LLM API returned status: {}", res.status()));
                    }
                }
                Err(e) => {
                    if attempts >= max_attempts {
                        return Err(anyhow!("Failed to connect to local llama API at {}: {}", endpoint, e));
                    }
                    tokio::time::sleep(tokio::time::Duration::from_millis(500)).await;
                }
            }
        }

        let res = match response {
            Some(r) => r,
            None => return Err(anyhow!("Failed to get response from local LLM API")),
        };

        let mut stream = res.bytes_stream();
        use futures_util::StreamExt;

        // Network packets can end anywhere, even inside a character, so only whole lines are read
        let mut buffer: Vec<u8> = Vec::new();
        let mut answer = Answer::default();
        while let Some(item) = stream.next().await {
            let bytes = item.map_err(|e| anyhow!("Error streaming response: {}", e))?;
            buffer.extend_from_slice(&bytes);

            while let Some(end) = buffer.iter().position(|&b| b == b'\n') {
                let line: Vec<u8> = buffer.drain(..=end).collect();
                let line = String::from_utf8_lossy(&line);
                let Some(data) = line.trim().strip_prefix("data:").map(str::trim) else { continue };
                if data == "[DONE]" {
                    return Ok(answer);
                }
                let Ok(parsed) = serde_json::from_str::<Value>(data) else { continue };
                if let Some(message) = parsed["error"]["message"].as_str() {
                    return Err(anyhow!("{}", message));
                }
                let delta = &parsed["choices"][0]["delta"];
                if let Some(text) = delta["reasoning_content"].as_str() {
                    answer.reasoning.push_str(text);
                }
                for call in delta["tool_calls"].as_array().into_iter().flatten() {
                    answer.add_call(call);
                }
                if let Some(token) = delta["content"].as_str() {
                    if !token.is_empty() {
                        answer.text.push_str(token);
                        on_part(ReplyPart::Text(token.to_string())).await?;
                    }
                }
            }
        }

        Ok(answer)
    }
}

impl Drop for LlamaManager {
    fn drop(&mut self) {
        self.is_intentional_stop.store(true, Ordering::SeqCst);
        if let Ok(mut lock) = self.stop_signal.try_lock() {
            if let Some((tx, _)) = lock.take() {
                let _ = tx.send(());
            }
        }
    }
}
