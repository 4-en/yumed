//! Requests of other programs, in the format of the OpenAI API. The program decides about tools and settings,
//! so the answer of the model is passed on as it is. The other end of this is `local_api`.

use crate::events::Events;
use crate::llama_manager::{LlamaManager, ReplyPart, Usage};
use crate::sd_manager::is_image;
use anyhow::{anyhow, Result};
use base64::prelude::*;
use serde_json::{json, Map, Value};
use std::time::Instant;

/// What a program may set. Everything else is dropped: llama-server has options that are only for the owner.
const FIELDS: &[&str] = &[
    "messages", "tools", "tool_choice", "parallel_tool_calls", "temperature", "top_p", "top_k", "min_p",
    "typical_p", "max_tokens", "max_completion_tokens", "stop", "seed", "presence_penalty", "frequency_penalty",
    "repeat_penalty", "logit_bias", "logprobs", "top_logprobs", "response_format", "reasoning_effort",
    "chat_template_kwargs",
];

/// An error with the HTTP status that the program should get.
#[derive(Debug)]
pub struct Refused {
    pub status: u16,
    pub message: String,
}

impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for Refused {}

pub fn refuse(status: u16, message: impl Into<String>) -> anyhow::Error {
    Refused { status, message: message.into() }.into()
}

/// Pictures must come with the request. With an address, or a path, llama-server would fetch it from this
/// computer and its network.
fn check_part(part: &Value, can_see: bool) -> Result<()> {
    match part["type"].as_str() {
        Some("text") if part["text"].is_string() => Ok(()),
        Some("image_url") if !can_see => Err(refuse(400, "This model cannot see pictures")),
        Some("image_url") => {
            let url = part["image_url"]["url"].as_str().unwrap_or_default();
            let data = url.strip_prefix("data:image/").and_then(|rest| rest.split_once(";base64,"));
            let data = data.and_then(|(_, data)| BASE64_STANDARD.decode(data).ok());
            match data.is_some_and(|data| is_image(&data)) {
                true => Ok(()),
                false => Err(refuse(400, "Pictures have to be PNG, JPEG or WebP files in a base64 data URL")),
            }
        }
        _ => Err(refuse(400, "Messages can only contain text and pictures")),
    }
}

/// Makes a request for llama-server from what a program sent.
pub fn checked(request: &Value, can_see: bool) -> Result<Value> {
    let fields = request.as_object().ok_or_else(|| refuse(400, "The request has to be a JSON object"))?;
    if fields.get("n").is_some_and(|n| !n.is_null() && *n != 1) {
        return Err(refuse(400, "Only one answer at a time is possible (n = 1)"));
    }
    let is_allowed = |(name, value): &(&String, &Value)| FIELDS.contains(&name.as_str()) && !value.is_null();
    let mut result: Map<String, Value> =
        fields.iter().filter(is_allowed).map(|(name, value)| (name.clone(), value.clone())).collect();
    let messages = result.get_mut("messages").and_then(Value::as_array_mut).filter(|m| !m.is_empty());
    for message in messages.ok_or_else(|| refuse(400, "The request has no messages"))? {
        let message = message.as_object_mut().ok_or_else(|| refuse(400, "A message is not valid"))?;
        if message.get("role").is_some_and(|role| role == "developer") {
            message.insert("role".into(), json!("system")); // the older name, which all models know
        }
        match message.get("content") {
            None | Some(Value::Null | Value::String(_)) => {}
            Some(Value::Array(parts)) => parts.iter().try_for_each(|part| check_part(part, can_see))?,
            Some(_) => return Err(refuse(400, "The content of a message is not valid")),
        }
    }
    result.insert("model".into(), json!("local-model"));
    result.insert("stream".into(), json!(true));
    result.insert("stream_options".into(), json!({ "include_usage": true }));
    Ok(result.into())
}

fn mock_answer(request: &Value) -> Vec<Value> {
    let last = &request["messages"].as_array().and_then(|m| m.last()).cloned().unwrap_or_default()["content"];
    let prompt = last.as_str().or(last[0]["text"].as_str()).unwrap_or_default();
    let part = |delta: Value, reason: Value| json!({ "choices": [{ "index": 0, "delta": delta, "finish_reason": reason }] });
    let mut parts = vec![part(json!({ "role": "assistant", "content": null }), Value::Null)];
    let tool = &request["tools"][0]["function"]["name"];
    let has_called = tool.is_string() && prompt.starts_with("call ");
    if has_called {
        // In two pieces, as real ones
        let call = |function: Value| json!({ "tool_calls": [{ "index": 0, "function": function }] });
        let mut first = call(json!({ "name": tool, "arguments": "{\"text\":" }));
        first["tool_calls"][0]["id"] = json!("call_0");
        first["tool_calls"][0]["type"] = json!("function");
        parts.push(part(first, Value::Null));
        parts.push(part(call(json!({ "arguments": format!("{}}}", json!(prompt)) })), Value::Null));
    } else {
        let text = format!("Pong: {prompt}");
        parts.extend(text.split_inclusive(' ').map(|word| part(json!({ "content": word }), Value::Null)));
    }
    parts.push(part(json!({}), json!(if has_called { "tool_calls" } else { "stop" })));
    parts.push(json!({ "choices": [], "usage": { "prompt_tokens": 3, "completion_tokens": 5, "total_tokens": 8 } }));
    parts
}

/// Lets the model answer. Every piece is passed on without what only concerns this computer, such as its settings.
pub async fn stream<F, Fut>(manager: &LlamaManager, request: &Value, mut on_part: F) -> Result<Option<Usage>>
where
    F: FnMut(ReplyPart) -> Fut,
    Fut: std::future::Future<Output = Result<()>>,
{
    let request = checked(request, manager.can_see())?;
    let mut usage = None;
    let mut writing_since: Option<Instant> = None;
    let mut read = |chunk: Value| {
        if chunk["choices"][0]["delta"].as_object().is_some_and(|delta| delta.iter().any(|(k, v)| k != "role" && !v.is_null())) {
            writing_since.get_or_insert_with(Instant::now);
        }
        let tokens = |name: &str| chunk["usage"][name].as_u64();
        if let (Some(input_tokens), Some(output_tokens)) = (tokens("prompt_tokens"), tokens("completion_tokens")) {
            let generation_ms = writing_since.map_or(0, |start| start.elapsed().as_millis() as u64);
            usage = Some(Usage { input_tokens, output_tokens, generation_ms });
        }
        let mut part = json!({ "choices": chunk["choices"] });
        if !chunk["usage"].is_null() {
            part["usage"] = chunk["usage"].clone();
        }
        ReplyPart::Chunk(part)
    };

    let Some(endpoint) = manager.endpoint().await? else {
        for chunk in mock_answer(&request) {
            on_part(read(chunk)).await?;
        }
        return Ok(usage);
    };
    let response = manager.http_client().post(endpoint).json(&request).send().await;
    let response = response.map_err(|e| anyhow!("The model could not be reached: {}", e.without_url()))?;
    let status = response.status();
    if !status.is_success() {
        let answer: Value = response.json().await.unwrap_or_default();
        let message = answer["error"]["message"].as_str().or(answer["error"].as_str());
        let message = message.map_or_else(|| format!("The model answered with status {status}"), String::from);
        // Too long for the model, for example
        return Err(refuse(if status.is_client_error() { 400 } else { 502 }, message));
    }
    let mut events = Events::new(response);
    while let Some(chunk) = events.next().await? {
        if let Some(message) = chunk["error"]["message"].as_str() {
            return Err(anyhow!("{message}"));
        }
        if chunk["choices"].is_array() {
            on_part(read(chunk)).await?;
        }
    }
    Ok(usage)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn error(request: Value, can_see: bool) -> String {
        let error = checked(&request, can_see).unwrap_err();
        assert_eq!(error.downcast_ref::<Refused>().unwrap().status, 400);
        error.to_string()
    }

    #[test]
    fn keeps_only_what_programs_may_set() {
        let request = json!({
            "model": "x", "stream": false, "temperature": 0.2, "seed": null, "id_slot": 1, "lora": [{ "id": 0 }], "n": 1,
            "messages": [{ "role": "developer", "content": "Hi" }, { "role": "assistant", "content": null, "tool_calls": [{ "id": "1" }] }],
            "tools": [{ "type": "function" }],
        });
        assert_eq!(checked(&request, false).unwrap(), json!({
            "model": "local-model", "stream": true, "stream_options": { "include_usage": true }, "temperature": 0.2,
            "messages": [{ "role": "system", "content": "Hi" }, { "role": "assistant", "content": null, "tool_calls": [{ "id": "1" }] }],
            "tools": [{ "type": "function" }],
        }));
        for wrong in [json!([]), json!({}), json!({ "messages": [] }), json!({ "messages": ["x"] }), json!({ "messages": [{ "content": 1 }] })] {
            error(wrong, true);
        }
        assert!(error(json!({ "messages": [{ "content": "x" }], "n": 2 }), true).contains("one answer"));
    }

    #[test]
    fn never_lets_a_program_name_a_file_or_address() {
        let request = |url: &str| json!({ "messages": [{ "role": "user", "content": [
            { "type": "text", "text": "What is this?" }, { "type": "image_url", "image_url": { "url": url } },
        ] }] });
        let png = format!("data:image/png;base64,{}", BASE64_STANDARD.encode(b"\x89PNG\r\n\x1a\n and more of it"));
        assert!(checked(&request(&png), true).is_ok());
        assert!(error(request(&png), false).contains("cannot see"));
        for url in ["http://192.168.1.1/x.png", "https://example.com/x.png", "file:///etc/passwd", "/etc/passwd", "data:image/png;base64,eA==", "data:text/plain;base64,eA==", ""] {
            assert!(error(request(url), true).contains("data URL"), "{url}");
        }
        let audio = json!({ "messages": [{ "role": "user", "content": [{ "type": "input_audio" }] }] });
        assert!(error(audio, true).contains("only contain text and pictures"));
    }
}
