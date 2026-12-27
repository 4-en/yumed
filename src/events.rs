//! Reads server-sent events, as llama-server and the relay send them.

use anyhow::{anyhow, Result};
use futures_util::stream::{BoxStream, StreamExt};
use serde_json::Value;

pub struct Events {
    stream: BoxStream<'static, reqwest::Result<Vec<u8>>>,
    /// Network packets can end anywhere, even inside a character, so only whole lines are read
    buffer: Vec<u8>,
}

impl Events {
    pub fn new(response: reqwest::Response) -> Self {
        let stream = response.bytes_stream().map(|bytes| bytes.map(|b| b.to_vec())).boxed();
        Self { stream, buffer: Vec::new() }
    }

    /// The JSON of the next event, or nothing at the end. Nothing is lost if this is dropped while it waits.
    pub async fn next(&mut self) -> Result<Option<Value>> {
        loop {
            while let Some(end) = self.buffer.iter().position(|&b| b == b'\n') {
                let line: Vec<u8> = self.buffer.drain(..=end).collect();
                let line = String::from_utf8_lossy(&line);
                let Some(data) = line.trim().strip_prefix("data:").map(str::trim) else { continue };
                if data == "[DONE]" {
                    return Ok(None);
                }
                if let Ok(value) = serde_json::from_str(data) {
                    return Ok(Some(value));
                }
            }
            match self.stream.next().await {
                Some(bytes) => self.buffer.extend(bytes.map_err(|e| anyhow!("The connection was lost: {e}"))?),
                None => return Ok(None),
            }
        }
    }
}
