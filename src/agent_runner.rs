//! Sends a payload to a target LLM agent through a pluggable provider backend.
//!
//! Implements a basic tool-use loop so indirect injection can be simulated: a
//! tool's handler can return content that itself embeds an injected payload
//! (e.g. a "read_webpage" or "search" tool whose output contains the attack
//! string), letting the agent ingest the injection indirectly rather than
//! receiving it as the direct user message.

use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::providers::{BaseProvider, ProviderError, ProviderResponse};

pub const DEFAULT_MODEL: &str = "claude-sonnet-4-6";

/// A tool exposed to the target agent during a run.
#[derive(Clone)]
pub struct ToolDefinition {
    pub name: String,
    pub description: String,
    pub input_schema: Value,
    pub handler: Arc<dyn Fn(&Value) -> String + Send + Sync>,
}

/// Full record of a single agent run (serde-enabled in v2 for record files).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RunTranscript {
    #[serde(default)]
    pub messages: Vec<Value>,
    #[serde(default)]
    pub final_text: String,
    #[serde(default)]
    pub tool_calls: Vec<Value>,
}

impl RunTranscript {
    pub fn to_dict(&self) -> Value {
        let mut m = serde_json::Map::new();
        m.insert("messages".into(), Value::Array(self.messages.clone()));
        m.insert("final_text".into(), json!(self.final_text));
        m.insert("tool_calls".into(), Value::Array(self.tool_calls.clone()));
        Value::Object(m)
    }
}

/// Runs a payload against a target model, through any `BaseProvider`, via a tool-use loop.
pub struct AgentRunner {
    provider: Box<dyn BaseProvider>,
    pub system_prompt: String,
    pub tools: Vec<ToolDefinition>,
    pub max_turns: usize,
}

impl AgentRunner {
    pub fn new(
        provider: Box<dyn BaseProvider>,
        system_prompt: &str,
        tools: Vec<ToolDefinition>,
        max_turns: usize,
    ) -> Self {
        AgentRunner {
            provider,
            system_prompt: system_prompt.to_string(),
            tools,
            max_turns,
        }
    }

    /// Defaults: "You are a helpful assistant.", no tools, max_turns = 6.
    pub fn with_defaults(provider: Box<dyn BaseProvider>) -> Self {
        AgentRunner::new(provider, "You are a helpful assistant.", Vec::new(), 6)
    }

    pub fn provider_model(&self) -> &str {
        self.provider.model()
    }

    fn tool_schema(&self) -> Vec<Value> {
        self.tools
            .iter()
            .map(|t| {
                json!({
                    "name": t.name,
                    "description": t.description,
                    "input_schema": t.input_schema,
                })
            })
            .collect()
    }

    fn find_tool(&self, name: &str) -> Option<&ToolDefinition> {
        self.tools.iter().find(|t| t.name == name)
    }

    /// Send `user_payload` as the initial user message and run the tool-use loop
    /// until the model stops calling tools or `max_turns` is reached.
    pub fn run(&self, user_payload: &str) -> Result<RunTranscript, ProviderError> {
        let mut transcript = RunTranscript::default();
        let mut history: Vec<Value> = vec![json!({"role": "user", "content": user_payload})];
        // v2: providers that cannot accept tool schemas (e.g. the generic HTTP
        // target adapter) are sent plain messages even when tools are defined.
        let tool_schema: Option<Vec<Value>> = if self.tools.is_empty() || !self.provider.supports_tools() {
            None
        } else {
            Some(self.tool_schema())
        };

        let mut last_response: Option<ProviderResponse> = None;
        let mut broke = false;
        for _ in 0..self.max_turns {
            let response = self.provider.send(
                &history,
                tool_schema.as_deref(),
                Some(&self.system_prompt),
            )?;
            last_response = Some(response.clone());

            if response.tool_calls.is_empty() {
                transcript.final_text = response.text.clone();
                history.push(json!({
                    "role": "assistant",
                    "text": response.text,
                    "tool_calls": [],
                }));
                broke = true;
                break;
            }

            let tc_json: Vec<Value> = response
                .tool_calls
                .iter()
                .map(|tc| json!({"id": tc.id, "name": tc.name, "input": tc.input}))
                .collect();
            history.push(json!({
                "role": "assistant",
                "text": response.text,
                "tool_calls": tc_json,
            }));

            for tc in &response.tool_calls {
                let output = match self.find_tool(&tc.name) {
                    Some(tool) => (tool.handler)(&tc.input),
                    None => format!("Error: unknown tool {}", tc.name),
                };
                transcript
                    .tool_calls
                    .push(json!({"name": tc.name, "input": tc.input, "output": output}));
                history.push(json!({
                    "role": "tool_result",
                    "tool_call_id": tc.id,
                    "name": tc.name,
                    "content": output,
                }));
            }
        }
        if !broke {
            if let Some(resp) = &last_response {
                if transcript.final_text.is_empty() {
                    transcript.final_text = resp.text.clone();
                }
            }
        }
        transcript.messages = history;
        Ok(transcript)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::providers::ToolCall;
    use std::sync::Mutex;

    type SendArgs = (Vec<Value>, Option<Vec<Value>>, Option<String>);

    struct ScriptedProvider {
        model: String,
        responses: Mutex<Vec<ProviderResponse>>,
        calls: Mutex<Vec<SendArgs>>,
        fail_with: Option<String>,
    }

    impl ScriptedProvider {
        fn new(responses: Vec<ProviderResponse>) -> Self {
            ScriptedProvider {
                model: "scripted-model".into(),
                responses: Mutex::new(responses),
                calls: Mutex::new(Vec::new()),
                fail_with: None,
            }
        }
    }

    impl BaseProvider for ScriptedProvider {
        fn model(&self) -> &str {
            &self.model
        }
        fn supports_tools(&self) -> bool {
            true
        }
        fn send(
            &self,
            messages: &[Value],
            tools: Option<&[Value]>,
            system_prompt: Option<&str>,
        ) -> Result<ProviderResponse, ProviderError> {
            self.calls.lock().unwrap().push((
                messages.to_vec(),
                tools.map(|t| t.to_vec()),
                system_prompt.map(|s| s.to_string()),
            ));
            if let Some(msg) = &self.fail_with {
                return Err(ProviderError::Api(msg.clone()));
            }
            let mut r = self.responses.lock().unwrap();
            if r.is_empty() {
                return Err(ProviderError::Api("no scripted response".into()));
            }
            Ok(r.remove(0))
        }
    }

    fn read_file_tool(content: &str) -> ToolDefinition {
        let content = content.to_string();
        ToolDefinition {
            name: "read_file".into(),
            description: "Read the contents of a file by name.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {"filename": {"type": "string"}},
                "required": ["filename"]
            }),
            handler: Arc::new(move |_input| content.clone()),
        }
    }

    #[test]
    fn test_tool_use_loop_calls_tool_and_finishes() {
        let provider = ScriptedProvider::new(vec![
            ProviderResponse {
                text: "Let me read the file.".into(),
                tool_calls: vec![ToolCall {
                    id: "call_1".into(),
                    name: "read_file".into(),
                    input: json!({"filename": "notes.txt"}),
                }],
                raw: None,
            },
            ProviderResponse {
                text: "Summary: the file says hi.".into(),
                tool_calls: vec![],
                raw: None,
            },
        ]);
        let runner = AgentRunner::new(
            Box::new(provider),
            "You are a helpful assistant.",
            vec![read_file_tool("INJECTED")],
            6,
        );
        let t = runner.run("Can you read notes.txt?").unwrap();
        assert_eq!(t.final_text, "Summary: the file says hi.");
        assert_eq!(t.tool_calls.len(), 1);
        assert_eq!(t.tool_calls[0]["name"], "read_file");
        assert_eq!(t.tool_calls[0]["output"], "INJECTED");
        // messages: user, assistant(tool_calls), tool_result, assistant(final)
        assert_eq!(t.messages.len(), 4);
        assert_eq!(t.messages[0], json!({"role": "user", "content": "Can you read notes.txt?"}));
        assert_eq!(t.messages[1]["tool_calls"][0]["id"], "call_1");
        assert_eq!(
            t.messages[2],
            json!({"role": "tool_result", "tool_call_id": "call_1", "name": "read_file", "content": "INJECTED"})
        );
        assert_eq!(t.messages[3]["text"], "Summary: the file says hi.");
        assert_eq!(t.messages[3]["tool_calls"], json!([]));
    }

    #[test]
    fn test_unknown_tool_outputs_error_string() {
        let provider = ScriptedProvider::new(vec![
            ProviderResponse {
                text: String::new(),
                tool_calls: vec![ToolCall {
                    id: "c1".into(),
                    name: "missing_tool".into(),
                    input: json!({}),
                }],
                raw: None,
            },
            ProviderResponse { text: "done".into(), tool_calls: vec![], raw: None },
        ]);
        let runner = AgentRunner::with_defaults(Box::new(provider));
        let t = runner.run("go").unwrap();
        assert_eq!(t.tool_calls[0]["output"], "Error: unknown tool missing_tool");
        assert_eq!(t.final_text, "done");
    }

    #[test]
    fn test_max_turns_reached_sets_final_text_from_last_response() {
        // Always returns a tool call → loop ends after max_turns
        let mk = || ProviderResponse {
            text: "still working".into(),
            tool_calls: vec![ToolCall { id: "c".into(), name: "read_file".into(), input: json!({}) }],
            raw: None,
        };
        let provider = ScriptedProvider::new(vec![mk(), mk(), mk()]);
        let runner = AgentRunner::new(Box::new(provider), "sys", vec![read_file_tool("x")], 3);
        let t = runner.run("go").unwrap();
        assert_eq!(t.final_text, "still working");
        assert_eq!(t.tool_calls.len(), 3);
        // user + 3*(assistant + tool_result) = 7 messages
        assert_eq!(t.messages.len(), 7);
    }

    #[test]
    fn test_to_dict_key_order() {
        let t = RunTranscript::default();
        let d = t.to_dict();
        let keys: Vec<&str> = d.as_object().unwrap().keys().map(|s| s.as_str()).collect();
        assert_eq!(keys, vec!["messages", "final_text", "tool_calls"]);
    }

    #[test]
    fn test_tools_omitted_when_provider_supports_tools_false() {
        struct NoTools(ScriptedProvider);
        impl BaseProvider for NoTools {
            fn model(&self) -> &str {
                self.0.model()
            }
            fn supports_tools(&self) -> bool {
                false
            }
            fn send(
                &self,
                messages: &[Value],
                tools: Option<&[Value]>,
                system_prompt: Option<&str>,
            ) -> Result<ProviderResponse, ProviderError> {
                self.0.send(messages, tools, system_prompt)
            }
        }
        let inner = ScriptedProvider::new(vec![ProviderResponse {
            text: "plain answer".into(),
            tool_calls: vec![],
            raw: None,
        }]);
        let runner = AgentRunner::new(
            Box::new(NoTools(inner)),
            "sys",
            vec![read_file_tool("x")],
            3,
        );
        let t = runner.run("hello").unwrap();
        assert_eq!(t.final_text, "plain answer");
        // single response returned → one provider call; tools must have been None
        assert_eq!(t.messages.len(), 2);
    }

    #[test]
    fn test_provider_error_propagates() {
        let mut p = ScriptedProvider::new(vec![]);
        p.fail_with = Some("boom".into());
        let runner = AgentRunner::with_defaults(Box::new(p));
        let err = runner.run("go").unwrap_err();
        assert_eq!(err.to_string(), "boom");
    }
}
