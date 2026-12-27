//! Finds tool calls that a model writes as normal text, which Gemma sometimes does:
//! `{ "action": "generate_image", "action_input": "{ \"prompt\": \"A fox\" }" }`

use serde_json::{json, Value};

/// JSON that does not name a tool this early is a normal part of the answer
const MAX_UNDECIDED: usize = 160;
const ARGUMENTS: [&str; 3] = ["prompt", "query", "shape"];

/// Holds back text that could be a call, so that the user does not see it.
pub struct TextFilter {
    tools: Vec<String>,
    held: String,
    at_line_start: bool,
}

impl TextFilter {
    pub fn new(tools: &[Value]) -> Self {
        let tools = tools.iter().filter_map(|t| t["function"]["name"].as_str().map(String::from)).collect();
        Self { tools, held: String::new(), at_line_start: true }
    }

    /// Returns what can be shown now.
    pub fn push(&mut self, text: &str) -> String {
        if self.tools.is_empty() {
            return text.to_string();
        }
        self.held.push_str(text);
        let mut shown = String::new();
        while !self.held.is_empty() {
            if self.at_line_start {
                if self.could_be_call() {
                    return shown;
                }
                self.at_line_start = false;
            }
            let end = self.held.find('\n').map_or(self.held.len(), |i| i + 1);
            self.at_line_start = self.held[..end].ends_with('\n');
            shown.extend(self.held.drain(..end));
        }
        shown
    }

    fn could_be_call(&self) -> bool {
        let start = self.held.trim_start();
        let Some(json) = start.strip_prefix("```") else {
            return start.is_empty() || (start.starts_with('{') && self.is_undecided(start)) || "```".starts_with(start);
        };
        match json.split_once('\n') {
            // The language of the code is not complete yet
            None => "json".starts_with(json.trim()),
            Some((language, code)) => {
                let code = code.trim_start();
                matches!(language.trim(), "" | "json") && (code.is_empty() || code.starts_with('{')) && self.is_undecided(start)
            }
        }
    }

    fn is_undecided(&self, text: &str) -> bool {
        text.len() < MAX_UNDECIDED || self.named_tool(text).is_some()
    }

    fn named_tool(&self, text: &str) -> Option<&String> {
        self.tools.iter().find(|name| text.contains(&format!("\"{name}\"")))
    }

    /// At the end of the answer: the rest of the text, or the call that it is.
    pub fn finish(&mut self) -> (String, Option<Value>) {
        let held = std::mem::take(&mut self.held);
        self.at_line_start = true;
        let call = self.named_tool(&held).and_then(|name| {
            let arguments = strict(&held).unwrap_or_else(|| lenient(&held));
            let has_input = ["prompt", "query"].iter().any(|key| arguments[*key].is_string());
            has_input.then(|| {
                json!({ "id": "call_0", "type": "function", "function": { "name": name, "arguments": arguments.to_string() } })
            })
        });
        match call {
            Some(call) => (String::new(), Some(call)),
            None => (held, None),
        }
    }
}

/// The arguments, if everything is valid JSON.
fn strict(text: &str) -> Option<Value> {
    fn find(value: &Value) -> Option<Value> {
        let object = value.as_object()?;
        if ["prompt", "query"].iter().any(|key| object.get(*key).is_some_and(Value::is_string)) {
            return Some(value.clone());
        }
        object.values().find_map(|inner| match inner {
            // Often JSON inside of a text
            Value::String(text) => find(&serde_json::from_str(text).ok()?),
            _ => find(inner),
        })
    }
    let json = text.get(text.find('{')?..=text.rfind('}')?)?;
    find(&serde_json::from_str(json).ok()?)
}

/// The arguments from JSON with mistakes, usually quotes that are not escaped.
fn lenient(text: &str) -> Value {
    let text = text.replace("\\\"", "\"");
    let mut arguments = json!({});
    for key in ARGUMENTS {
        let quoted = format!("\"{key}\"");
        let Some(value) = text.find(&quoted).and_then(|i| {
            text[i + quoted.len()..].trim_start().strip_prefix(':')?.trim_start().strip_prefix('"')
        }) else {
            continue;
        };
        // Quotes inside of the text are not followed by the next part of the JSON
        let end = value.match_indices('"').map(|(i, _)| i).find(|i| {
            let rest = value[i + 1..].trim_start();
            rest.is_empty() || rest.starts_with('}') || rest.strip_prefix(',').is_some_and(|r| r.trim_start().starts_with('"'))
        });
        if let Some(end) = end {
            arguments[key] = json!(value[..end].replace("\\n", " "));
        }
    }
    arguments
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Everything that is shown, and the arguments of the call. The text arrives in small pieces.
    fn read(text: &str) -> (String, Option<Value>) {
        let tools = [json!({ "function": { "name": "generate_image" } }), json!({ "function": { "name": "web_search" } })];
        let mut filter = TextFilter::new(&tools);
        let mut shown = String::new();
        for piece in text.chars().collect::<Vec<_>>().chunks(3) {
            shown += &filter.push(&piece.iter().collect::<String>());
        }
        let (rest, call) = filter.finish();
        let arguments = call.map(|c| serde_json::from_str(c["function"]["arguments"].as_str().unwrap()).unwrap());
        (shown + &rest, arguments)
    }

    #[test]
    fn finds_calls_that_are_written_as_text() {
        let expected = Some(json!({ "prompt": "A fox, at night", "shape": "landscape" }));
        let escaped = r#"{ "action": "generate_image", "action_input": "{ \"prompt\": \"A fox, at night\", \"shape\": \"landscape\" }" }"#;
        assert_eq!(read(escaped), (String::new(), expected.clone()));
        // As Gemma 4 wrote it to a user
        let broken = "I'd love to!\n\n{ \"action\": \"generate_image\", \"action_input\": \"{ \"prompt\": \"A fox, at night\", \"shape\": \"landscape\" }\" }";
        assert_eq!(read(broken), ("I'd love to!\n".to_string(), expected.clone()));
        let fenced = "```json\n{\"name\": \"generate_image\", \"arguments\": {\"prompt\": \"A fox, at night\", \"shape\": \"landscape\"}}\n```";
        assert_eq!(read(fenced), (String::new(), expected));
        let search = r#"{"tool": "web_search", "parameters": {"query": "weather in Rome"}}"#;
        assert_eq!(read(search).1, Some(json!({ "query": "weather in Rome" })));
    }

    #[test]
    fn keeps_quotes_in_a_prompt() {
        let broken = r#"{ "action": "generate_image", "action_input": "{ "prompt": "A sign that says "Open", in neon" }" }"#;
        assert_eq!(read(broken).1, Some(json!({ "prompt": "A sign that says \"Open\", in neon" })));
    }

    #[test]
    fn leaves_other_text_as_it_is() {
        let long = format!("{{\"items\": [{}1]}}\nDone.", "1, ".repeat(100));
        for text in [
            "Hello!\n\nHow are you?", "{", "```", "```python\nprint({})\n```\nThat is all.", "```json\n{\"a\": 1}\n```\n", &long,
            "The tool is called \"generate_image\".", "{ \"name\": \"generate_image\" } has no input", "Ümläute\n{ä}\n",
        ] {
            assert_eq!(read(text), (text.to_string(), None));
        }
    }

    #[test]
    fn shows_text_without_waiting() {
        let mut filter = TextFilter::new(&[json!({ "function": { "name": "web_search" } })]);
        assert_eq!(filter.push("Hel"), "Hel");
        assert_eq!(filter.push("lo {"), "lo {");
        assert_eq!(TextFilter::new(&[]).push("{ \"a\""), "{ \"a\"");
    }
}
