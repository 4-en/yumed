use crate::gguf::{self, ModelSize};
use crate::sidecar::{Sidecar, LOAD_TIMEOUT};
use crate::tools::{self, ImageCall, ToolUse, Tools};
use crate::written_calls::TextFilter;
use anyhow::{anyhow, bail, Result};
use base64::prelude::*;
use reqwest::Client;
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use tokio::sync::{Mutex, OnceCell};
use tracing::{info, warn};

const MAX_PICTURES: usize = 8;
const MAX_PICTURE_BYTES: usize = 1_000_000;

/// Checks the pictures that belong to messages. Browsers only send some to models that can see them.
pub fn check_pictures(messages: &[Value], can_see: bool) -> Result<()> {
    let pictures: Vec<&Value> = messages.iter().filter_map(|m| m["images"].as_array()).flatten().collect();
    if pictures.is_empty() {
        return Ok(());
    }
    if !can_see {
        bail!("This model cannot see pictures");
    }
    if pictures.len() > MAX_PICTURES {
        bail!("At most {MAX_PICTURES} pictures can be sent at once");
    }
    for picture in pictures {
        let data = picture.as_str().and_then(|p| BASE64_STANDARD.decode(p).ok());
        if !data.is_some_and(|d| d.len() <= MAX_PICTURE_BYTES && crate::sd_manager::is_image(&d)) {
            bail!("Pictures have to be PNG, JPEG or WebP files of at most 1 MB");
        }
    }
    Ok(())
}

/// Puts pictures into the content, which is where llama-server expects them.
fn with_pictures(messages: &[Value]) -> Vec<Value> {
    let mut messages = messages.to_vec();
    for message in &mut messages {
        let Some(Value::Array(pictures)) = message.as_object_mut().and_then(|m| m.remove("images")) else { continue };
        let mut parts: Vec<Value> = pictures
            .iter()
            .filter_map(|p| p.as_str())
            // The real type is recognized from the data
            .map(|p| json!({ "type": "image_url", "image_url": { "url": format!("data:image/jpeg;base64,{p}") } }))
            .collect();
        parts.push(json!({ "type": "text", "text": message["content"] }));
        message["content"] = json!(parts);
    }
    messages
}

/// A piece of a reply, in the order in which the user should see them.
#[derive(Debug, Clone, PartialEq)]
pub enum ReplyPart {
    Text(String),
    Tool(ToolUse),
    /// A piece for another program, see `completions`
    Chunk(Value),
}

/// How much the model read and wrote for a reply, including what it did with tools.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Usage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    /// How long the model was writing, without loading, reading and using tools
    pub generation_ms: u64,
}

/// What the model said in one go
#[derive(Default)]
struct Answer {
    /// Missing if the server does not report it
    usage: Option<Usage>,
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

/// Some models repeat the same sentences until their memory is full. True if a text ends with at least four
/// copies of a longer part, which are 2000 bytes or more together. Lists and tables rarely look like that.
fn is_stuck(text: &str) -> bool {
    let text = text.as_bytes();
    (80..=1500).any(|part: usize| {
        let needed = (part * 3).max(2000 - part);
        text.len() >= needed + part && (text.len() - needed..text.len()).rev().all(|i| text[i] == text[i - part])
    })
}

pub struct LlamaManager {
    pub tools: Tools,
    /// Options that suit the model
    pub model_args: Mutex<Vec<String>>,
    /// Whether to ask the model first if a message needs a tool
    pub checks_before_tools: AtomicBool,
    pub work_dir: PathBuf,
    bin_path: PathBuf,
    model_path: PathBuf,
    /// Lets the model see pictures
    vision_path: Option<PathBuf>,
    model_size: OnceCell<Option<ModelSize>>,
    local_api_url: Option<String>,
    mock: bool,
    pub sidecar: Sidecar,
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
            checks_before_tools: AtomicBool::new(false),
            work_dir,
            bin_path,
            model_path,
            vision_path: None,
            model_size: OnceCell::new(),
            local_api_url,
            mock,
            sidecar: Sidecar::new("llama-server"),
            http_client: Client::builder()
                // Limits the wait for the next piece, not the whole reply: that can take many minutes
                .connect_timeout(std::time::Duration::from_secs(10))
                .read_timeout(std::time::Duration::from_secs(300))
                .build()
                .unwrap_or_default(),
        }
    }

    pub fn with_vision(self, vision_path: Option<PathBuf>) -> Self {
        Self { vision_path, ..self }
    }

    pub fn can_see(&self) -> bool {
        self.mock || self.vision_path.is_some()
    }

    pub async fn set_crash_sender(&self, tx: tokio::sync::mpsc::Sender<String>) {
        self.sidecar.set_crash_sender(tx).await;
    }

    pub async fn start_llama_server(&self, port: u16) -> Result<()> {
        if self.is_external() {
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
            .arg("127.0.0.1");

        Sidecar::use_own_libraries(&mut cmd, &self.bin_path);

        // Enough for long conversations. The full size of current models would fill the whole
        // graphics memory. llama.cpp itself decides how much of the model fits on the card.
        cmd.arg("--ctx-size").arg("32768");
        cmd.args(self.model_args.lock().await.iter());
        if let Some(vision) = &self.vision_path {
            cmd.arg("--mmproj").arg(vision);
        }

        let is_verbose = std::env::var("YUME_LLAMA_VERBOSE")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);

        if !is_verbose {
            cmd.arg("--log-verbosity").arg("2");
        }

        let health_url = format!("http://127.0.0.1:{port}/health");
        // The largest models are hundreds of GB
        let load_timeout = LOAD_TIMEOUT + std::time::Duration::from_secs_f64(self.memory_gb() * 3.0);
        self.sidecar.start(cmd, port, is_verbose, load_timeout, || self.http_client.get(&health_url)).await
    }

    pub async fn stop_server(&self) {
        self.sidecar.stop().await;
    }

    pub async fn active_port(&self) -> Option<u16> {
        self.sidecar.active_port().await
    }

    /// Whether a server that yumed did not start answers
    pub fn uses_other_server(&self) -> bool {
        self.local_api_url.is_some()
    }

    /// Whether something else than llama-server answers
    pub fn is_external(&self) -> bool {
        self.mock || self.local_api_url.is_some()
    }

    /// Roughly the graphics memory that it needs, including a conversation
    pub fn memory_gb(&self) -> f64 {
        if self.is_external() {
            return 0.0;
        }
        let size = |path: &PathBuf| std::fs::metadata(path).map_or(0.0, |file| file.len() as f64 / 1e9 * 1.1);
        match gguf::parts(&self.model_path).iter().map(size).sum() {
            0.0 => 0.0,
            model => model + self.vision_path.as_ref().map_or(0.0, size) + 2.0,
        }
    }

    /// The size of the model, if it is known. Read from its file once.
    pub async fn model_size(&self) -> Option<ModelSize> {
        if self.mock {
            return Some(ModelSize { params: 1_000_000_000, moe: false });
        }
        if self.local_api_url.is_some() {
            return None; // another program chose the model
        }
        *self
            .model_size
            .get_or_init(|| async {
                let path = self.model_path.clone();
                match tokio::task::spawn_blocking(move || gguf::model_size(&path)).await {
                    Ok(Ok(size)) => Some(size),
                    Ok(Err(e)) => {
                        warn!("{e:#}");
                        None
                    }
                    Err(_) => None,
                }
            })
            .await
    }

    /// How many replies the model can write at the same time, if it is known. More have to wait.
    pub async fn slots(&self) -> Option<u64> {
        if self.mock {
            return Some(4);
        }
        let port = self.active_port().await?;
        let request = self.http_client.get(format!("http://127.0.0.1:{port}/props"));
        let response = request.timeout(std::time::Duration::from_secs(2)).send().await.ok()?;
        response.json::<Value>().await.ok()?["total_slots"].as_u64()
    }

    /// `tools` are the definitions of the tools that the model may use. Returns the usage if it is known.
    pub async fn stream_inference<F, Fut>(
        &self,
        messages: Vec<Value>,
        tools: Vec<Value>,
        on_part: F,
    ) -> Result<Option<Usage>>
    where
        F: FnMut(ReplyPart) -> Fut,
        Fut: std::future::Future<Output = Result<()>>,
    {
        check_pictures(&messages, self.can_see())?;
        if self.mock {
            self.stream_mock_response(&messages, &tools, on_part).await
        } else {
            let endpoint = self.endpoint().await?.unwrap_or_default();
            self.stream_local_api_response(endpoint, messages, tools, on_part).await
        }
    }

    /// Where the model answers. Nothing in mock mode.
    pub(crate) async fn endpoint(&self) -> Result<Option<String>> {
        if self.mock {
            return Ok(None);
        }
        let base_url = match (&self.local_api_url, self.active_port().await) {
            (Some(url), _) => url.trim_end_matches('/').to_string(),
            (None, Some(port)) => format!("http://127.0.0.1:{port}"),
            (None, None) => return Err(anyhow!("llama-server engine is not active or has exited")),
        };
        let is_whole = base_url.ends_with("/chat/completions");
        Ok(Some(if is_whole { base_url } else { format!("{base_url}/v1/chat/completions") }))
    }

    pub(crate) fn http_client(&self) -> &Client {
        &self.http_client
    }

    async fn stream_mock_response<F, Fut>(&self, messages: &[Value], tools: &[Value], mut on_part: F) -> Result<Option<Usage>>
    where
        F: FnMut(ReplyPart) -> Fut,
        Fut: std::future::Future<Output = Result<()>>,
    {
        let prompt = messages.last().and_then(|m| m["content"].as_str()).unwrap_or_default();
        let mut text = format!("Pong: {}", prompt);
        if let Some(pictures) = messages.last().and_then(|m| m["images"].as_array()) {
            text += &format!(" ({} pictures)", pictures.len());
        }

        // Shows how a tool looks in the web app, without using it
        if let Some(query) = prompt.strip_prefix("search ").filter(|_| tools::contains(tools, tools::WEB_SEARCH)) {
            let mut tool = ToolUse {
                id: 0,
                name: tools::WEB_SEARCH.into(),
                input: query.into(),
                done: false,
                sources: Vec::new(),
                error: None,
                image: None,
            };
            on_part(ReplyPart::Tool(tool.clone())).await?;
            tool.done = true;
            tool.sources = vec![tools::Source { title: "Example".into(), url: "https://example.com/".into() }];
            on_part(ReplyPart::Tool(tool)).await?;
        }

        if let Some(prompt) = prompt.strip_prefix("draw ").filter(|_| tools::contains(tools, tools::GENERATE_IMAGE)) {
            on_part(ReplyPart::Tool(ToolUse {
                id: 0,
                name: tools::GENERATE_IMAGE.into(),
                input: prompt.into(),
                done: true,
                sources: Vec::new(),
                error: None,
                image: Some(ImageCall { prompt: prompt.into(), shape: "landscape".into() }),
            }))
            .await?;
        }

        let words: Vec<&str> = text.split(' ').collect();
        for (i, word) in words.iter().enumerate() {
            let chunk = format!("{}{}", word, if i < words.len() - 1 { " " } else { "" });
            on_part(ReplyPart::Text(chunk)).await?;
            tokio::time::sleep(tokio::time::Duration::from_millis(35)).await;
        }

        // Words, since there is no model to count tokens
        Ok(Some(Usage { input_tokens: prompt.split(' ').count() as u64, output_tokens: words.len() as u64, generation_ms: words.len() as u64 * 35 }))
    }

    /// Lets the model answer, and use tools in between.
    async fn stream_local_api_response<F, Fut>(
        &self,
        endpoint: String,
        mut messages: Vec<Value>,
        mut tools: Vec<Value>,
        mut on_part: F,
    ) -> Result<Option<Usage>>
    where
        F: FnMut(ReplyPart) -> Fut,
        Fut: std::future::Future<Output = Result<()>>,
    {
        if self.checks_before_tools.load(Ordering::SeqCst) {
            // Not at the same time, since the model may only have one slot
            for name in [tools::WEB_SEARCH, tools::GENERATE_IMAGE] {
                // If this fails, the model can still decide itself
                if tools::contains(&tools, name)
                    && self.complete(&endpoint, &tools::check(name, &messages)).await.is_ok_and(|a| a.trim() == "no")
                {
                    tools.retain(|tool| tool["function"]["name"] != name);
                }
            }
        }
        messages = tools::restore_calls(messages, &tools);
        tools::add_instructions(&mut messages, &tools);

        let asked = messages.len();
        let mut results = Vec::new();
        let mut uses = 0;
        let mut has_image = false;
        let mut usage = Some(Usage::default());
        // Also used for the last answer, where the tools are not offered anymore
        let mut filter = TextFilter::new(&tools);
        loop {
            if uses >= tools::MAX_USES {
                tools.clear();
                tools::ask_for_answer(&mut messages, asked, &results, has_image);
            }
            let mut payload = json!({ "model": "local-model", "messages": with_pictures(&messages), "stream": true });
            payload["stream_options"] = json!({ "include_usage": true });
            if !tools.is_empty() {
                payload["tools"] = json!(tools);
            }
            let mut answer = self.stream_completion(&endpoint, payload, &mut filter, &mut on_part).await?;
            let (rest, written_call) = filter.finish();
            if !rest.is_empty() {
                answer.text.push_str(&rest);
                on_part(ReplyPart::Text(rest)).await?;
            }
            if answer.calls.is_empty() {
                answer.calls.extend(written_call);
            }
            // A partial sum would be misleading
            usage = usage.zip(answer.usage).map(|(a, b)| Usage {
                input_tokens: a.input_tokens.saturating_add(b.input_tokens),
                output_tokens: a.output_tokens.saturating_add(b.output_tokens),
                generation_ms: a.generation_ms.saturating_add(b.generation_ms),
            });
            if answer.calls.is_empty() || tools.is_empty() {
                return Ok(usage);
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
                if name == tools::GENERATE_IMAGE && has_image {
                    // One for each reply. Small models would go on, so the next answer is the last one.
                    uses = tools::MAX_USES;
                    break;
                }
                let mut tool_use = ToolUse {
                    id: uses,
                    name: name.to_string(),
                    input: tools::input(&arguments),
                    done: false,
                    sources: Vec::new(),
                    error: None,
                    image: None,
                };
                uses += 1;
                if name == tools::GENERATE_IMAGE {
                    tool_use.done = true;
                    let content = match ImageCall::read(&arguments) {
                        Ok(image) => {
                            has_image = true;
                            tool_use.image = Some(image);
                            tools::IMAGE_RESULT.to_string()
                        }
                        Err(e) => {
                            tool_use.error = Some(e.to_string());
                            format!("This did not work: {e}.")
                        }
                    };
                    on_part(ReplyPart::Tool(tool_use)).await?;
                    messages.push(json!({ "role": "tool", "tool_call_id": call["id"], "content": content }));
                    continue;
                }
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

    async fn stream_completion<F, Fut>(
        &self,
        endpoint: &str,
        mut payload: Value,
        filter: &mut TextFilter,
        on_part: &mut F,
    ) -> Result<Answer>
    where
        F: FnMut(ReplyPart) -> Fut,
        Fut: std::future::Future<Output = Result<()>>,
    {
        let mut attempts = 0;
        let max_attempts = 10;
        let mut response = None;

        while attempts < max_attempts {
            attempts += 1;
            match self.http_client.post(endpoint).json(&payload).send().await {
                Ok(res) => {
                    if res.status().is_success() {
                        response = Some(res);
                        break;
                    }
                    if matches!(res.status().as_u16(), 400 | 422) {
                        // Some servers do not know this option
                        payload.as_object_mut().map(|p| p.remove("stream_options"));
                    }
                    if attempts == max_attempts {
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
        let mut writing_since: Option<std::time::Instant> = None;
        let mut checked = 0;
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
                if let (Some(input_tokens), Some(output_tokens)) =
                    (parsed["usage"]["prompt_tokens"].as_u64(), parsed["usage"]["completion_tokens"].as_u64())
                {
                    let generation_ms = writing_since.map_or(0, |start| start.elapsed().as_millis() as u64);
                    answer.usage = Some(Usage { input_tokens, output_tokens, generation_ms });
                }
                let delta = &parsed["choices"][0]["delta"];
                let is_empty = |v: &Value| v.is_null() || v.as_str() == Some("");
                if ["content", "reasoning_content", "tool_calls"].iter().any(|k| !is_empty(&delta[k])) {
                    writing_since.get_or_insert_with(std::time::Instant::now);
                }
                if let Some(text) = delta["reasoning_content"].as_str() {
                    answer.reasoning.push_str(text);
                }
                for call in delta["tool_calls"].as_array().into_iter().flatten() {
                    answer.add_call(call);
                }
                if let Some(token) = delta["content"].as_str() {
                    let text = filter.push(token);
                    if !text.is_empty() {
                        answer.text.push_str(&text);
                        on_part(ReplyPart::Text(text)).await?;
                    }
                    if answer.text.len() >= checked + 200 {
                        checked = answer.text.len();
                        if is_stuck(&answer.text) {
                            // This also ends the request, so the model stops writing
                            warn!("Stopped a reply, because the model only repeated itself.");
                            on_part(ReplyPart::Text("\n\n*(Stopped, because the model only repeated itself.)*".into())).await?;
                            return Ok(answer);
                        }
                    }
                }
            }
        }

        Ok(answer)
    }
}

#[cfg(test)]
mod tests {
    use super::is_stuck;

    #[test]
    fn notices_a_model_that_only_repeats_itself() {
        let part = "The animal in the photo is a fox. The recipe is for a plum cake.\n\nThe fox sits next to a sign – a small one.\n\n";
        assert!(is_stuck(&format!("Hello! {}", part.repeat(20))));
        assert!(is_stuck(&format!("{}The animal", part.repeat(20))));
        assert!(!is_stuck(&part.repeat(3)));
        assert!(!is_stuck(&format!("{}And that was all.", part.repeat(20))));
        // Similar lines are normal
        let rows: String = (0..200).map(|i| format!("| Row {i} | the same words in every row of this long table, only the number differs |\n")).collect();
        assert!(!is_stuck(&rows));
        assert!(!is_stuck(""));
    }
}
