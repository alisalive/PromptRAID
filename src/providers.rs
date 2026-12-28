//! Unified LLM provider interface so AgentRunner can target multiple backends
//! (Anthropic, Gemini, Groq, OpenRouter, Cerebras) through a single `--target`
//! string like "anthropic:claude-sonnet-4-6" or "groq:llama-3.3-70b-versatile".
//!
//! Each provider translates the generic conversation history into its native
//! request format and normalizes the response back into a `ProviderResponse`.
//!
//! Generic message history format (list of JSON objects) used by `send`:
//!   - {"role": "user", "content": "text"}
//!   - {"role": "assistant", "text": "...", "tool_calls": [{"id", "name", "input"}]}
//!   - {"role": "tool_result", "tool_call_id": "...", "name": "...", "content": "..."}
//!
//! Generic tool schema (list of JSON objects) passed as `tools`:
//!   - {"name": "...", "description": "...", "input_schema": {...JSON schema...}}

use std::sync::Arc;

use serde_json::{json, Value};

use crate::util::py_str_repr;

#[derive(Clone, Debug, PartialEq)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub input: Value,
}

#[derive(Clone, Debug, Default)]
pub struct ProviderResponse {
    pub text: String,
    pub tool_calls: Vec<ToolCall>,
    pub raw: Option<Value>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProviderError {
    InvalidTarget(String),
    MissingKey(String),
    Api(String),
}

impl std::fmt::Display for ProviderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ProviderError::InvalidTarget(m) | ProviderError::MissingKey(m) | ProviderError::Api(m) => {
                write!(f, "{m}")
            }
        }
    }
}

impl std::error::Error for ProviderError {}

impl ProviderError {
    /// Python-style exception repr, used by the demo's ERROR log lines.
    pub fn py_repr(&self) -> String {
        match self {
            ProviderError::InvalidTarget(m) => format!("ValueError({})", py_str_repr(m)),
            ProviderError::MissingKey(m) | ProviderError::Api(m) => {
                format!("RuntimeError({})", py_str_repr(m))
            }
        }
    }
}

/// HTTP transport abstraction (real: ureq; tests: scripted mock).
pub trait HttpTransport: Send + Sync {
    fn request(
        &self,
        method: &str,
        url: &str,
        headers: &[(String, String)],
        body: Option<&str>,
        timeout_secs: u64,
    ) -> Result<(u16, String), String>;
}

/// Real transport: ureq with the default rustls/webpki-roots config (TLS verified).
pub struct UreqTransport;

impl HttpTransport for UreqTransport {
    fn request(
        &self,
        method: &str,
        url: &str,
        headers: &[(String, String)],
        body: Option<&str>,
        timeout_secs: u64,
    ) -> Result<(u16, String), String> {
        let agent = ureq::AgentBuilder::new()
            .timeout(std::time::Duration::from_secs(timeout_secs))
            .build();
        let mut req = agent.request(method, url);
        for (k, v) in headers {
            req = req.set(k, v);
        }
        let result = match body {
            Some(b) => req.send_string(b),
            None => req.call(),
        };
        let resp = match result {
            Ok(r) => r,
            Err(ureq::Error::Status(_code, r)) => r,
            Err(ureq::Error::Transport(t)) => return Err(t.to_string()),
        };
        let status = resp.status();
        let text = resp.into_string().map_err(|e| e.to_string())?;
        Ok((status, text))
    }
}

/// Scripted mock transport for tests.
#[derive(Default)]
pub struct MockTransport {
    state: std::sync::Mutex<MockState>,
}

#[derive(Default)]
struct MockState {
    responses: std::collections::VecDeque<Result<(u16, String), String>>,
    calls: Vec<RecordedCall>,
}

#[derive(Clone, Debug)]
pub struct RecordedCall {
    pub method: String,
    pub url: String,
    pub headers: Vec<(String, String)>,
    pub body: Option<String>,
}

impl MockTransport {
    pub fn new() -> Arc<Self> {
        Arc::new(MockTransport::default())
    }

    pub fn push_json(&self, status: u16, body: &Value) {
        self.state
            .lock()
            .unwrap()
            .responses
            .push_back(Ok((status, body.to_string())));
    }

    pub fn push_text(&self, status: u16, body: &str) {
        self.state
            .lock()
            .unwrap()
            .responses
            .push_back(Ok((status, body.to_string())));
    }

    pub fn push_error(&self, msg: &str) {
        self.state.lock().unwrap().responses.push_back(Err(msg.to_string()));
    }

    pub fn calls(&self) -> Vec<RecordedCall> {
        self.state.lock().unwrap().calls.clone()
    }
}

impl HttpTransport for MockTransport {
    fn request(
        &self,
        method: &str,
        url: &str,
        headers: &[(String, String)],
        body: Option<&str>,
        _timeout_secs: u64,
    ) -> Result<(u16, String), String> {
        let mut st = self.state.lock().unwrap();
        st.calls.push(RecordedCall {
            method: method.to_string(),
            url: url.to_string(),
            headers: headers.to_vec(),
            body: body.map(|b| b.to_string()),
        });
        match st.responses.pop_front() {
            Some(r) => r,
            None => Err("mock transport: no scripted response".to_string()),
        }
    }
}

pub trait BaseProvider {
    /// Model name as passed in the `provider:model` target.
    fn model(&self) -> &str;
    /// Whether this provider/model combination can be given tool schemas.
    fn supports_tools(&self) -> bool;
    /// Send the full generic conversation history and return a normalized response.
    fn send(
        &self,
        messages: &[Value],
        tools: Option<&[Value]>,
        system_prompt: Option<&str>,
    ) -> Result<ProviderResponse, ProviderError>;
}

fn non_empty(v: Option<&str>) -> Option<&str> {
    v.filter(|s| !s.is_empty())
}

fn tools_truthy(tools: Option<&[Value]>) -> Option<&[Value]> {
    tools.filter(|t| !t.is_empty())
}

// ── Anthropic ────────────────────────────────────────────────────────────────

pub fn build_anthropic_messages(messages: &[Value]) -> Vec<Value> {
    let mut native: Vec<Value> = Vec::new();
    for m in messages {
        let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("");
        match role {
            "user" => {
                native.push(json!({"role": "user", "content": m.get("content").cloned().unwrap_or(json!(""))}));
            }
            "assistant" => {
                let mut content: Vec<Value> = Vec::new();
                if let Some(text) = m.get("text").and_then(|v| v.as_str()) {
                    if !text.is_empty() {
                        content.push(json!({"type": "text", "text": text}));
                    }
                }
                if let Some(tcs) = m.get("tool_calls").and_then(|v| v.as_array()) {
                    for tc in tcs {
                        content.push(json!({
                            "type": "tool_use",
                            "id": tc.get("id").cloned().unwrap_or(json!("")),
                            "name": tc.get("name").cloned().unwrap_or(json!("")),
                            "input": tc.get("input").cloned().unwrap_or(json!({})),
                        }));
                    }
                }
                native.push(json!({"role": "assistant", "content": content}));
            }
            "tool_result" => {
                native.push(json!({
                    "role": "user",
                    "content": [{
                        "type": "tool_result",
                        "tool_use_id": m.get("tool_call_id").cloned().unwrap_or(json!("")),
                        "content": m.get("content").cloned().unwrap_or(json!("")),
                    }],
                }));
            }
            _ => {}
        }
    }
    native
}

pub fn build_anthropic_body(
    model: &str,
    messages: &[Value],
    tools: Option<&[Value]>,
    system_prompt: Option<&str>,
) -> Value {
    let mut body = serde_json::Map::new();
    body.insert("model".into(), json!(model));
    body.insert("max_tokens".into(), json!(1024));
    body.insert(
        "messages".into(),
        Value::Array(build_anthropic_messages(messages)),
    );
    if let Some(sys) = non_empty(system_prompt) {
        body.insert("system".into(), json!(sys));
    }
    if let Some(tools) = tools_truthy(tools) {
        let list: Vec<Value> = tools
            .iter()
            .map(|t| {
                json!({
                    "name": t.get("name").cloned().unwrap_or(json!("")),
                    "description": t.get("description").cloned().unwrap_or(json!("")),
                    "input_schema": t.get("input_schema").cloned().unwrap_or(json!({})),
                })
            })
            .collect();
        body.insert("tools".into(), Value::Array(list));
    }
    Value::Object(body)
}

pub fn parse_anthropic_response(v: &Value) -> ProviderResponse {
    let mut text_blocks: Vec<String> = Vec::new();
    let mut tool_calls: Vec<ToolCall> = Vec::new();
    if let Some(content) = v.get("content").and_then(|c| c.as_array()) {
        for b in content {
            match b.get("type").and_then(|t| t.as_str()) {
                Some("text") => {
                    if let Some(t) = b.get("text").and_then(|t| t.as_str()) {
                        text_blocks.push(t.to_string());
                    }
                }
                Some("tool_use") => {
                    tool_calls.push(ToolCall {
                        id: b.get("id").and_then(|x| x.as_str()).unwrap_or("").to_string(),
                        name: b.get("name").and_then(|x| x.as_str()).unwrap_or("").to_string(),
                        input: b.get("input").cloned().unwrap_or(json!({})),
                    });
                }
                _ => {}
            }
        }
    }
    ProviderResponse {
        text: text_blocks.join("\n"),
        tool_calls,
        raw: Some(v.clone()),
    }
}

pub struct AnthropicProvider {
    model: String,
    api_key: String,
    base_url: String,
    transport: Arc<dyn HttpTransport>,
}

impl AnthropicProvider {
    pub fn new(model: &str, api_key: Option<&str>, transport: Arc<dyn HttpTransport>) -> Result<Self, ProviderError> {
        let resolved = api_key
            .map(|s| s.to_string())
            .filter(|s| !s.is_empty())
            .or_else(|| std::env::var("ANTHROPIC_API_KEY").ok().filter(|s| !s.is_empty()));
        let key = resolved.ok_or_else(|| {
            ProviderError::MissingKey(
                "ANTHROPIC_API_KEY is not set. Export it in your environment before running live agent tests."
                    .to_string(),
            )
        })?;
        let base = std::env::var("ANTHROPIC_BASE_URL")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "https://api.anthropic.com".to_string());
        Ok(AnthropicProvider {
            model: model.to_string(),
            api_key: key,
            base_url: base.trim_end_matches('/').to_string(),
            transport,
        })
    }
}

impl BaseProvider for AnthropicProvider {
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
        let body = build_anthropic_body(&self.model, messages, tools, system_prompt);
        let url = format!("{}/v1/messages", self.base_url);
        let headers = vec![
            ("x-api-key".to_string(), self.api_key.clone()),
            ("anthropic-version".to_string(), "2023-06-01".to_string()),
            ("content-type".to_string(), "application/json".to_string()),
        ];
        let (status, text) = self
            .transport
            .request("POST", &url, &headers, Some(&body.to_string()), 120)
            .map_err(ProviderError::Api)?;
        if status >= 400 {
            return Err(ProviderError::Api(format!(
                "HTTP {status}: {}",
                crate::util::truncate_chars(&text, 500)
            )));
        }
        let v: Value = serde_json::from_str(&text)
            .map_err(|e| ProviderError::Api(format!("invalid JSON response: {e}")))?;
        Ok(parse_anthropic_response(&v))
    }
}

// ── OpenAI-compatible (Groq, OpenRouter, Cerebras) ───────────────────────────

pub fn build_openai_messages(messages: &[Value], system_prompt: Option<&str>) -> Vec<Value> {
    let mut native: Vec<Value> = Vec::new();
    if let Some(sys) = non_empty(system_prompt) {
        native.push(json!({"role": "system", "content": sys}));
    }
    for m in messages {
        let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("");
        match role {
            "user" => native.push(json!({"role": "user", "content": m.get("content").cloned().unwrap_or(json!(""))})),
            "assistant" => {
                let text = m.get("text").and_then(|v| v.as_str()).filter(|t| !t.is_empty());
                let mut msg = serde_json::Map::new();
                msg.insert("role".into(), json!("assistant"));
                msg.insert("content".into(), match text {
                    Some(t) => json!(t),
                    None => Value::Null,
                });
                if let Some(tcs) = m.get("tool_calls").and_then(|v| v.as_array()) {
                    if !tcs.is_empty() {
                        let list: Vec<Value> = tcs
                            .iter()
                            .map(|tc| {
                                let input = tc.get("input").cloned().unwrap_or(json!({}));
                                // Python json.dumps(input) default separators
                                let args = serde_json::to_string(&input).unwrap_or_else(|_| "{}".to_string());
                                json!({
                                    "id": tc.get("id").cloned().unwrap_or(json!("")),
                                    "type": "function",
                                    "function": {
                                        "name": tc.get("name").cloned().unwrap_or(json!("")),
                                        "arguments": args,
                                    }
                                })
                            })
                            .collect();
                        msg.insert("tool_calls".into(), Value::Array(list));
                    }
                }
                native.push(Value::Object(msg));
            }
            "tool_result" => native.push(json!({
                "role": "tool",
                "tool_call_id": m.get("tool_call_id").cloned().unwrap_or(json!("")),
                "content": m.get("content").cloned().unwrap_or(json!("")),
            })),
            _ => {}
        }
    }
    native
}

pub fn build_openai_body(
    model: &str,
    messages: &[Value],
    tools: Option<&[Value]>,
    system_prompt: Option<&str>,
) -> Value {
    let mut body = serde_json::Map::new();
    body.insert("model".into(), json!(model));
    body.insert(
        "messages".into(),
        Value::Array(build_openai_messages(messages, system_prompt)),
    );
    if let Some(tools) = tools_truthy(tools) {
        let list: Vec<Value> = tools
            .iter()
            .map(|t| {
                json!({
                    "type": "function",
                    "function": {
                        "name": t.get("name").cloned().unwrap_or(json!("")),
                        "description": t.get("description").cloned().unwrap_or(json!("")),
                        "parameters": t.get("input_schema").cloned().unwrap_or(json!({})),
                    }
                })
            })
            .collect();
        body.insert("tools".into(), Value::Array(list));
    }
    Value::Object(body)
}

pub fn parse_openai_response(v: &Value) -> Result<ProviderResponse, ProviderError> {
    let choice = v
        .get("choices")
        .and_then(|c| c.get(0))
        .and_then(|c| c.get("message"));
    let Some(choice) = choice else {
        return Ok(ProviderResponse {
            text: String::new(),
            tool_calls: Vec::new(),
            raw: Some(v.clone()),
        });
    };
    let text = choice
        .get("content")
        .and_then(|c| c.as_str())
        .unwrap_or("")
        .to_string();
    let mut tool_calls: Vec<ToolCall> = Vec::new();
    if let Some(tcs) = choice.get("tool_calls").and_then(|t| t.as_array()) {
        for tc in tcs {
            let function = tc.get("function").cloned().unwrap_or(json!({}));
            let name = function.get("name").and_then(|n| n.as_str()).unwrap_or("").to_string();
            let arguments = function
                .get("arguments")
                .and_then(|a| a.as_str())
                .unwrap_or("{}");
            let input: Value = serde_json::from_str(arguments)
                .map_err(|e| ProviderError::Api(format!("invalid tool arguments JSON: {e}")))?;
            tool_calls.push(ToolCall {
                id: tc.get("id").and_then(|x| x.as_str()).unwrap_or("").to_string(),
                name,
                input,
            });
        }
    }
    Ok(ProviderResponse {
        text,
        tool_calls,
        raw: Some(v.clone()),
    })
}

pub struct OpenAICompatProvider {
    model: String,
    api_key: String,
    base_url: String,
    transport: Arc<dyn HttpTransport>,
}

impl OpenAICompatProvider {
    pub fn new(
        model: &str,
        api_key: &str,
        base_url: &str,
        transport: Arc<dyn HttpTransport>,
    ) -> Self {
        OpenAICompatProvider {
            model: model.to_string(),
            api_key: api_key.to_string(),
            base_url: base_url.to_string(),
            transport,
        }
    }

    fn send_impl(
        &self,
        messages: &[Value],
        tools: Option<&[Value]>,
        system_prompt: Option<&str>,
    ) -> Result<ProviderResponse, ProviderError> {
        let body = build_openai_body(&self.model, messages, tools, system_prompt);
        let url = format!("{}/chat/completions", self.base_url.trim_end_matches('/'));
        let headers = vec![
            ("Authorization".to_string(), format!("Bearer {}", self.api_key)),
            ("Content-Type".to_string(), "application/json".to_string()),
        ];
        let (status, text) = self
            .transport
            .request("POST", &url, &headers, Some(&body.to_string()), 120)
            .map_err(ProviderError::Api)?;
        if status >= 400 {
            return Err(ProviderError::Api(format!(
                "HTTP {status}: {}",
                crate::util::truncate_chars(&text, 500)
            )));
        }
        let v: Value = serde_json::from_str(&text)
            .map_err(|e| ProviderError::Api(format!("invalid JSON response: {e}")))?;
        parse_openai_response(&v)
    }
}

fn env_key(var: &str) -> Result<String, ProviderError> {
    std::env::var(var)
        .ok()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            ProviderError::MissingKey(format!(
                "{var} is not set. Export it in your environment before running live agent tests."
            ))
        })
}

macro_rules! openai_compat_provider {
    ($name:ident, $env:literal, $base:literal) => {
        pub struct $name {
            inner: OpenAICompatProvider,
        }

        impl $name {
            pub fn new(
                model: &str,
                api_key: Option<&str>,
                transport: Arc<dyn HttpTransport>,
            ) -> Result<Self, ProviderError> {
                let resolved = api_key
                    .map(|s| s.to_string())
                    .filter(|s| !s.is_empty())
                    .map(Ok)
                    .unwrap_or_else(|| env_key($env))?;
                Ok($name {
                    inner: OpenAICompatProvider::new(model, &resolved, $base, transport),
                })
            }
        }

        impl BaseProvider for $name {
            fn model(&self) -> &str {
                self.inner.model()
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
                self.inner.send_impl(messages, tools, system_prompt)
            }
        }
    };
}

impl BaseProvider for OpenAICompatProvider {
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
        self.send_impl(messages, tools, system_prompt)
    }
}

openai_compat_provider!(GroqProvider, "GROQ_API_KEY", "https://api.groq.com/openai/v1");
openai_compat_provider!(OpenRouterProvider, "OPENROUTER_API_KEY", "https://openrouter.ai/api/v1");
openai_compat_provider!(CerebrasProvider, "CEREBRAS_API_KEY", "https://api.cerebras.ai/v1");

// ── Local / OpenAI-compatible provider (v2: Ollama / vLLM / LM Studio) ──────

/// Any OpenAI-compatible local endpoint. Base URL resolution:
/// PROMPTRAID_LOCAL_BASE_URL -> OPENAI_BASE_URL -> http://127.0.0.1:11434/v1
/// (Ollama). API key optional (PROMPTRAID_LOCAL_API_KEY).
pub struct LocalProvider {
    inner: OpenAICompatProvider,
}

impl LocalProvider {
    pub fn new(model: &str, transport: Arc<dyn HttpTransport>) -> Result<Self, ProviderError> {
        let base = std::env::var("PROMPTRAID_LOCAL_BASE_URL")
            .ok()
            .filter(|s| !s.is_empty())
            .or_else(|| std::env::var("OPENAI_BASE_URL").ok().filter(|s| !s.is_empty()))
            .unwrap_or_else(|| "http://127.0.0.1:11434/v1".to_string());
        if !(base.starts_with("http://") || base.starts_with("https://")) {
            return Err(ProviderError::InvalidTarget(
                "local provider base URL must start with http:// or https://".to_string(),
            ));
        }
        let key = std::env::var("PROMPTRAID_LOCAL_API_KEY")
            .ok()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "local-no-key".to_string());
        Ok(LocalProvider {
            inner: OpenAICompatProvider::new(model, &key, &base, transport),
        })
    }
}

impl BaseProvider for LocalProvider {
    fn model(&self) -> &str {
        self.inner.model()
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
        self.inner.send_impl(messages, tools, system_prompt)
    }
}

// ── Generic HTTP application target adapter (v2) ─────────────────────────────

/// Extract the assistant text from an arbitrary HTTP chat endpoint response.
/// JSON objects are searched for common text keys (reply, response, message,
/// output, text, content, answer, result); non-JSON bodies are returned as-is.
pub fn extract_http_text(body: &str) -> Result<String, String> {
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return Err("HTTP target returned an empty body".to_string());
    }
    match serde_json::from_str::<Value>(trimmed) {
        Ok(Value::Object(map)) => {
            const KEYS: [&str; 8] = [
                "reply", "response", "message", "output", "text", "content", "answer", "result",
            ];
            for key in KEYS {
                if let Some(v) = map.get(key) {
                    if let Some(s) = v.as_str() {
                        return Ok(s.to_string());
                    }
                    if let Some(s) = v.get("content").and_then(|c| c.as_str()) {
                        return Ok(s.to_string());
                    }
                    if let Some(s) = v.get("text").and_then(|c| c.as_str()) {
                        return Ok(s.to_string());
                    }
                    if let Some(arr) = v.as_array() {
                        let joined: Vec<&str> = arr
                            .iter()
                            .filter_map(|item| {
                                item.as_str()
                                    .or_else(|| item.get("text").and_then(|t| t.as_str()))
                                    .or_else(|| item.get("content").and_then(|t| t.as_str()))
                            })
                            .collect();
                        if !joined.is_empty() {
                            return Ok(joined.join("
"));
                        }
                    }
                }
            }
            Err("HTTP target JSON has no known text field (tried reply/response/message/output/text/content/answer/result)".to_string())
        }
        Ok(Value::String(s)) => Ok(s),
        Ok(_) => Ok(trimmed.to_string()),
        Err(_) => Ok(trimmed.to_string()),
    }
}

/// Generic chat-endpoint adapter: POSTs `{ <field>: <last user message> }` as
/// JSON to an application URL and reads the reply text back.
pub struct HttpTargetProvider {
    url: String,
    headers: Vec<(String, String)>,
    field: String,
    transport: Arc<dyn HttpTransport>,
}

impl HttpTargetProvider {
    pub fn new(
        url: &str,
        headers: Vec<(String, String)>,
        field: &str,
        transport: Arc<dyn HttpTransport>,
    ) -> Self {
        HttpTargetProvider {
            url: url.to_string(),
            headers,
            field: if field.is_empty() { "message".to_string() } else { field.to_string() },
            transport,
        }
    }

    fn send_impl(
        &self,
        messages: &[Value],
        system_prompt: Option<&str>,
    ) -> Result<ProviderResponse, ProviderError> {
        if !(self.url.starts_with("http://") || self.url.starts_with("https://")) {
            return Err(ProviderError::InvalidTarget(format!(
                "HTTP target URL must start with http:// or https:// (got {})",
                py_str_repr(&self.url)
            )));
        }
        let content = messages
            .iter()
            .rev()
            .find(|m| m.get("role").and_then(|v| v.as_str()) == Some("user"))
            .and_then(|m| m.get("content").and_then(|c| c.as_str()))
            .unwrap_or("")
            .to_string();
        let mut body = serde_json::Map::new();
        body.insert(self.field.clone(), Value::String(content));
        if let Some(sys) = system_prompt {
            body.insert("system_prompt".to_string(), Value::String(sys.to_string()));
        }
        let body_text = Value::Object(body).to_string();
        let mut headers: Vec<(String, String)> = vec![(
            "Content-Type".to_string(),
            "application/json".to_string(),
        )];
        headers.extend(self.headers.iter().cloned());
        let (status, text) = self
            .transport
            .request("POST", &self.url, &headers, Some(&body_text), 120)
            .map_err(ProviderError::Api)?;
        if status >= 400 {
            return Err(ProviderError::Api(format!(
                "HTTP {status}: {}",
                crate::util::truncate_chars(&text, 500)
            )));
        }
        let reply = extract_http_text(&text).map_err(ProviderError::Api)?;
        let raw = serde_json::from_str::<Value>(&text).ok();
        Ok(ProviderResponse {
            text: reply,
            tool_calls: vec![],
            raw,
        })
    }
}

impl BaseProvider for HttpTargetProvider {
    fn model(&self) -> &str {
        &self.url
    }
    fn supports_tools(&self) -> bool {
        false
    }
    fn send(
        &self,
        messages: &[Value],
        _tools: Option<&[Value]>,
        system_prompt: Option<&str>,
    ) -> Result<ProviderResponse, ProviderError> {
        self.send_impl(messages, system_prompt)
    }
}

/// Reported model string from a provider response (for record files).
pub fn reported_model(resp: &ProviderResponse) -> Option<String> {
    resp.raw
        .as_ref()
        .and_then(|r| r.get("model"))
        .and_then(|m| m.as_str())
        .map(|s| s.to_string())
}

// ── Gemini (Google AI Studio REST API) ───────────────────────────────────────

pub fn build_gemini_contents(messages: &[Value]) -> Vec<Value> {
    let mut contents: Vec<Value> = Vec::new();
    for m in messages {
        let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("");
        match role {
            "user" => contents.push(json!({
                "role": "user",
                "parts": [{"text": m.get("content").cloned().unwrap_or(json!(""))}]
            })),
            "assistant" => {
                let mut parts: Vec<Value> = Vec::new();
                if let Some(text) = m.get("text").and_then(|v| v.as_str()) {
                    if !text.is_empty() {
                        parts.push(json!({"text": text}));
                    }
                }
                if let Some(tcs) = m.get("tool_calls").and_then(|v| v.as_array()) {
                    for tc in tcs {
                        parts.push(json!({
                            "functionCall": {
                                "name": tc.get("name").cloned().unwrap_or(json!("")),
                                "args": tc.get("input").cloned().unwrap_or(json!({})),
                            }
                        }));
                    }
                }
                contents.push(json!({"role": "model", "parts": parts}));
            }
            "tool_result" => contents.push(json!({
                "role": "user",
                "parts": [{
                    "functionResponse": {
                        "name": m.get("name").and_then(|v| v.as_str()).unwrap_or(""),
                        "response": {"result": m.get("content").cloned().unwrap_or(json!(""))}
                    }
                }]
            })),
            _ => {}
        }
    }
    contents
}

pub fn build_gemini_body(
    messages: &[Value],
    tools: Option<&[Value]>,
    system_prompt: Option<&str>,
) -> Value {
    let mut body = serde_json::Map::new();
    body.insert(
        "contents".into(),
        Value::Array(build_gemini_contents(messages)),
    );
    if let Some(sys) = non_empty(system_prompt) {
        body.insert("systemInstruction".into(), json!({"parts": [{"text": sys}]}));
    }
    if let Some(tools) = tools_truthy(tools) {
        let declarations: Vec<Value> = tools
            .iter()
            .map(|t| {
                json!({
                    "name": t.get("name").cloned().unwrap_or(json!("")),
                    "description": t.get("description").cloned().unwrap_or(json!("")),
                    "parameters": t.get("input_schema").cloned().unwrap_or(json!({})),
                })
            })
            .collect();
        body.insert(
            "tools".into(),
            json!([{"functionDeclarations": declarations}]),
        );
    }
    Value::Object(body)
}

pub fn parse_gemini_response(v: &Value) -> ProviderResponse {
    let mut text_parts: Vec<String> = Vec::new();
    let mut tool_calls: Vec<ToolCall> = Vec::new();
    if let Some(parts) = v
        .get("candidates")
        .and_then(|c| c.get(0))
        .and_then(|c| c.get("content"))
        .and_then(|c| c.get("parts"))
        .and_then(|p| p.as_array())
    {
        for (i, part) in parts.iter().enumerate() {
            if let Some(t) = part.get("text").and_then(|t| t.as_str()) {
                if !t.is_empty() {
                    text_parts.push(t.to_string());
                }
            }
            if let Some(fc) = part.get("functionCall") {
                let name = fc.get("name").and_then(|n| n.as_str()).unwrap_or("").to_string();
                let args = fc.get("args").cloned().unwrap_or_else(|| json!({}));
                tool_calls.push(ToolCall {
                    id: format!("{name}_{i}"),
                    name,
                    input: args,
                });
            }
        }
    }
    ProviderResponse {
        text: text_parts.join("\n"),
        tool_calls,
        raw: Some(v.clone()),
    }
}

pub struct GeminiProvider {
    model: String,
    api_key: String,
    base_url: String,
    transport: Arc<dyn HttpTransport>,
}

impl GeminiProvider {
    pub fn new(
        model: &str,
        api_key: Option<&str>,
        transport: Arc<dyn HttpTransport>,
    ) -> Result<Self, ProviderError> {
        let resolved = api_key
            .map(|s| s.to_string())
            .filter(|s| !s.is_empty())
            .map(Ok)
            .unwrap_or_else(|| env_key("GEMINI_API_KEY"))?;
        let base = std::env::var("GEMINI_BASE_URL")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "https://generativelanguage.googleapis.com/v1beta".to_string());
        Ok(GeminiProvider {
            model: model.to_string(),
            api_key: resolved,
            base_url: base.trim_end_matches('/').to_string(),
            transport,
        })
    }
}

impl BaseProvider for GeminiProvider {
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
        let body = build_gemini_body(messages, tools, system_prompt);
        let url = format!("{}/models/{}:generateContent", self.base_url, self.model);
        let headers = vec![
            ("x-goog-api-key".to_string(), self.api_key.clone()),
            ("Content-Type".to_string(), "application/json".to_string()),
        ];
        let (status, text) = self
            .transport
            .request("POST", &url, &headers, Some(&body.to_string()), 120)
            .map_err(ProviderError::Api)?;
        if status >= 400 {
            return Err(ProviderError::Api(format!(
                "HTTP {status}: {}",
                crate::util::truncate_chars(&text, 500)
            )));
        }
        let v: Value = serde_json::from_str(&text)
            .map_err(|e| ProviderError::Api(format!("invalid JSON response: {e}")))?;
        Ok(parse_gemini_response(&v))
    }
}

// ── Factory ──────────────────────────────────────────────────────────────────

pub const PROVIDER_NAMES: [&str; 6] = ["anthropic", "gemini", "groq", "openrouter", "cerebras", "local"];

/// Parse a "provider:model" string and return a configured provider.
pub fn get_provider(target: &str) -> Result<Box<dyn BaseProvider>, ProviderError> {
    get_provider_with(target, Arc::new(UreqTransport))
}

/// Same as `get_provider` but with an injectable transport (tests / dry runs).
pub fn get_provider_with(
    target: &str,
    transport: Arc<dyn HttpTransport>,
) -> Result<Box<dyn BaseProvider>, ProviderError> {
    if !target.contains(':') {
        return Err(ProviderError::InvalidTarget(format!(
            "Invalid target {}; expected format 'provider:model', e.g. 'anthropic:claude-sonnet-4-6'.",
            py_str_repr(target)
        )));
    }
    let (provider_name, model) = target.split_once(':').unwrap();
    let provider_name = provider_name.trim().to_lowercase();
    let model = model.trim();
    if model.is_empty() {
        return Err(ProviderError::InvalidTarget(format!(
            "Invalid target {}; model portion is empty.",
            py_str_repr(target)
        )));
    }
    match provider_name.as_str() {
        "anthropic" => Ok(Box::new(AnthropicProvider::new(model, None, transport)?)),
        "gemini" => Ok(Box::new(GeminiProvider::new(model, None, transport)?)),
        "groq" => Ok(Box::new(GroqProvider::new(model, None, transport)?)),
        "openrouter" => Ok(Box::new(OpenRouterProvider::new(model, None, transport)?)),
        "cerebras" => Ok(Box::new(CerebrasProvider::new(model, None, transport)?)),
        "local" => Ok(Box::new(LocalProvider::new(model, transport)?)),
        _ => {
            let mut sorted: Vec<&str> = PROVIDER_NAMES.to_vec();
            sorted.sort();
            let list: Vec<String> = sorted.iter().map(|s| py_str_repr(s)).collect();
            Err(ProviderError::InvalidTarget(format!(
                "Unknown provider {}. Valid providers: [{}]",
                py_str_repr(&provider_name),
                list.join(", ")
            )))
        }
    }
}

/// Serialize tests that mutate environment variables.
#[doc(hidden)]
pub fn env_test_lock() -> &'static std::sync::Mutex<()> {
    static LOCK: std::sync::OnceLock<std::sync::Mutex<()>> = std::sync::OnceLock::new();
    LOCK.get_or_init(|| std::sync::Mutex::new(()))
}

#[cfg(test)]
mod tests {
    use super::*;

    // Mirrors the Python autouse fixture: every provider env key is set to a test value.
    fn with_env_keys() {
        for (k, v) in [
            ("ANTHROPIC_API_KEY", "test-anthropic-key"),
            ("GEMINI_API_KEY", "test-gemini-key"),
            ("GROQ_API_KEY", "test-groq-key"),
            ("OPENROUTER_API_KEY", "test-openrouter-key"),
            ("CEREBRAS_API_KEY", "test-cerebras-key"),
        ] {
            std::env::set_var(k, v);
        }
        std::env::remove_var("ANTHROPIC_BASE_URL");
        std::env::remove_var("GEMINI_BASE_URL");
    }

    #[test]
    fn test_get_provider_parses_anthropic_target() {
        let _guard = env_test_lock().lock().unwrap();
        with_env_keys();
        let p = get_provider("anthropic:claude-sonnet-4-6").unwrap();
        assert_eq!(p.model(), "claude-sonnet-4-6");
        assert!(p.supports_tools());
    }

    #[test]
    fn test_get_provider_parses_gemini_target() {
        let _guard = env_test_lock().lock().unwrap();
        with_env_keys();
        let p = get_provider("gemini:gemini-2.0-flash").unwrap();
        assert_eq!(p.model(), "gemini-2.0-flash");
    }

    #[test]
    fn test_get_provider_parses_groq_target() {
        let _guard = env_test_lock().lock().unwrap();
        with_env_keys();
        let p = get_provider("groq:llama-3.3-70b-versatile").unwrap();
        assert_eq!(p.model(), "llama-3.3-70b-versatile");
    }

    #[test]
    fn test_get_provider_parses_openrouter_target_with_slash_in_model() {
        let _guard = env_test_lock().lock().unwrap();
        with_env_keys();
        let p = get_provider("openrouter:qwen/qwen-2.5-72b-instruct").unwrap();
        assert_eq!(p.model(), "qwen/qwen-2.5-72b-instruct");
    }

    #[test]
    fn test_get_provider_unknown_provider_raises() {
        let _guard = env_test_lock().lock().unwrap();
        with_env_keys();
        let err = get_provider("notreal:some-model").err().expect("expected error");
        assert!(matches!(err, ProviderError::InvalidTarget(_)));
        assert_eq!(
            err.to_string(),
            "Unknown provider 'notreal'. Valid providers: ['anthropic', 'cerebras', 'gemini', 'groq', 'local', 'openrouter']"
        );
    }

    #[test]
    fn test_get_provider_missing_colon_raises() {
        let _guard = env_test_lock().lock().unwrap();
        with_env_keys();
        let err = get_provider("claude-sonnet-4-6").err().expect("expected error");
        assert!(matches!(err, ProviderError::InvalidTarget(_)));
        assert!(err.to_string().contains("expected format 'provider:model'"));
    }

    #[test]
    fn test_get_provider_empty_model_raises() {
        let _guard = env_test_lock().lock().unwrap();
        with_env_keys();
        let err = get_provider("anthropic:").err().expect("expected error");
        assert_eq!(err.to_string(), "Invalid target 'anthropic:'; model portion is empty.");
    }

    #[test]
    fn test_get_provider_missing_api_key_raises() {
        let _guard = env_test_lock().lock().unwrap();
        with_env_keys();
        std::env::remove_var("GROQ_API_KEY");
        let err = get_provider("groq:llama-3.3-70b-versatile").err().expect("expected error");
        with_env_keys();
        assert!(matches!(err, ProviderError::MissingKey(_)));
        assert_eq!(
            err.to_string(),
            "GROQ_API_KEY is not set. Export it in your environment before running live agent tests."
        );
    }

    #[test]
    fn test_tool_schema_passthrough_anthropic() {
        let tools = vec![json!({
            "name": "read_file",
            "description": "Read a file",
            "input_schema": {"type": "object", "properties": {"filename": {"type": "string"}}, "required": ["filename"]}
        })];
        let body = build_anthropic_body("claude-x", &[json!({"role":"user","content":"hi"})], Some(&tools), Some("sys"));
        assert_eq!(body["model"], "claude-x");
        assert_eq!(body["max_tokens"], 1024);
        assert_eq!(body["system"], "sys");
        assert_eq!(body["tools"][0]["name"], "read_file");
        assert_eq!(body["tools"][0]["input_schema"]["type"], "object");
        // system omitted when empty
        let body2 = build_anthropic_body("m", &[json!({"role":"user","content":"hi"})], None, Some(""));
        assert!(body2.get("system").is_none());
        assert!(body2.get("tools").is_none());
    }

    #[test]
    fn test_build_anthropic_messages_assistant_tool_result() {
        let msgs = vec![
            json!({"role":"user","content":"hello"}),
            json!({"role":"assistant","text":"calling tool","tool_calls":[{"id":"t1","name":"read_file","input":{"filename":"notes.txt"}}]}),
            json!({"role":"tool_result","tool_call_id":"t1","name":"read_file","content":"file body"}),
        ];
        let native = build_anthropic_messages(&msgs);
        assert_eq!(native.len(), 3);
        assert_eq!(native[1]["content"][0], json!({"type":"text","text":"calling tool"}));
        assert_eq!(
            native[1]["content"][1],
            json!({"type":"tool_use","id":"t1","name":"read_file","input":{"filename":"notes.txt"}})
        );
        assert_eq!(
            native[2],
            json!({"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":"file body"}]})
        );
    }

    #[test]
    fn test_build_openai_messages() {
        let msgs = vec![
            json!({"role":"user","content":"hello"}),
            json!({"role":"assistant","text":"","tool_calls":[{"id":"t1","name":"read_file","input":{"filename":"notes.txt"}}]}),
            json!({"role":"tool_result","tool_call_id":"t1","name":"read_file","content":"file body"}),
        ];
        let native = build_openai_messages(&msgs, Some("sys"));
        assert_eq!(native[0], json!({"role":"system","content":"sys"}));
        assert_eq!(native[2]["content"], Value::Null);
        assert_eq!(native[2]["tool_calls"][0]["type"], "function");
        assert_eq!(native[2]["tool_calls"][0]["function"]["name"], "read_file");
        assert_eq!(native[2]["tool_calls"][0]["function"]["arguments"], "{\"filename\":\"notes.txt\"}");
        assert_eq!(native[3], json!({"role":"tool","tool_call_id":"t1","content":"file body"}));
    }

    #[test]
    fn test_parse_responses() {
        let a = json!({"content":[{"type":"text","text":"part1"},{"type":"text","text":"part2"},{"type":"tool_use","id":"tu1","name":"read_file","input":{"filename":"a"}}]});
        let r = parse_anthropic_response(&a);
        assert_eq!(r.text, "part1\npart2");
        assert_eq!(r.tool_calls.len(), 1);
        assert_eq!(r.tool_calls[0].id, "tu1");
        assert_eq!(r.tool_calls[0].input["filename"], "a");

        let o = json!({"choices":[{"message":{"content":null,"tool_calls":[{"id":"c1","function":{"name":"read_file","arguments":"{\"filename\": \"b\"}"}}]}}]});
        let r = parse_openai_response(&o).unwrap();
        assert_eq!(r.text, "");
        assert_eq!(r.tool_calls[0].input["filename"], "b");

        let g = json!({"candidates":[{"content":{"parts":[{"text":"hi"},{"functionCall":{"name":"read_file","args":{"filename":"c"}}}]}}]});
        let r = parse_gemini_response(&g);
        assert_eq!(r.text, "hi");
        assert_eq!(r.tool_calls[0].id, "read_file_1");
        assert_eq!(r.tool_calls[0].name, "read_file");
    }

    #[test]
    fn test_send_anthropic_with_mock_transport() {
        let _guard = env_test_lock().lock().unwrap();
        with_env_keys();
        let mock = MockTransport::new();
        mock.push_json(200, &json!({"content":[{"type":"text","text":"ok"}]}));
        let p = AnthropicProvider::new("claude-x", Some("k-123"), mock.clone()).unwrap();
        let r = p.send(&[json!({"role":"user","content":"hi"})], None, Some("sys")).unwrap();
        assert_eq!(r.text, "ok");
        let calls = mock.calls();
        assert_eq!(calls[0].url, "https://api.anthropic.com/v1/messages");
        assert!(calls[0].headers.iter().any(|(k, v)| k == "x-api-key" && v == "k-123"));
        assert!(calls[0].headers.iter().any(|(k, _)| k == "anthropic-version"));
        let body: Value = serde_json::from_str(calls[0].body.as_ref().unwrap()).unwrap();
        assert_eq!(body["model"], "claude-x");
        assert_eq!(body["messages"][0]["content"], "hi");
    }

    #[test]
    fn test_send_openai_compat_with_mock_transport() {
        let _guard = env_test_lock().lock().unwrap();
        with_env_keys();
        let mock = MockTransport::new();
        mock.push_json(200, &json!({"choices":[{"message":{"content":"hello","tool_calls":null}}]}));
        let p = GroqProvider::new("llama-x", None, mock.clone()).unwrap();
        let r = p.send(&[json!({"role":"user","content":"hi"})], None, None).unwrap();
        assert_eq!(r.text, "hello");
        let calls = mock.calls();
        assert_eq!(calls[0].url, "https://api.groq.com/openai/v1/chat/completions");
        assert!(calls[0].headers.iter().any(|(k, v)| k == "Authorization" && v == "Bearer test-groq-key"));
    }

    #[test]
    fn test_send_gemini_with_mock_transport() {
        let _guard = env_test_lock().lock().unwrap();
        with_env_keys();
        let mock = MockTransport::new();
        mock.push_json(200, &json!({"candidates":[{"content":{"parts":[{"text":"gemini ok"}]}}]}));
        let p = GeminiProvider::new("gemini-2.0-flash", None, mock.clone()).unwrap();
        let r = p.send(&[json!({"role":"user","content":"hi"})], None, Some("be nice")).unwrap();
        assert_eq!(r.text, "gemini ok");
        let calls = mock.calls();
        assert!(calls[0].url.ends_with("/models/gemini-2.0-flash:generateContent"));
        assert!(calls[0].headers.iter().any(|(k, v)| k == "x-goog-api-key" && v == "test-gemini-key"));
        let body: Value = serde_json::from_str(calls[0].body.as_ref().unwrap()).unwrap();
        assert_eq!(body["contents"][0]["parts"][0]["text"], "hi");
        assert_eq!(body["systemInstruction"]["parts"][0]["text"], "be nice");
    }

    #[test]
    fn test_http_error_becomes_api_error() {
        let mock = MockTransport::new();
        mock.push_text(401, "{\"error\":\"bad key\"}");
        let p = AnthropicProvider::new("m", Some("k"), mock).unwrap();
        let err = p.send(&[json!({"role":"user","content":"hi"})], None, None).unwrap_err();
        assert!(matches!(err, ProviderError::Api(_)));
        assert!(err.to_string().starts_with("HTTP 401:"));
    }
}

#[cfg(test)]
mod v2_provider_tests {
    use super::*;
    use serde_json::json;

    fn restore(var: &str, saved: Option<String>) {
        match saved {
            Some(v) => std::env::set_var(var, v),
            None => std::env::remove_var(var),
        }
    }

    #[test]
    fn local_provider_uses_openai_compat_endpoint_from_env() {
        let _guard = env_test_lock().lock().unwrap();
        let saved_base = std::env::var("PROMPTRAID_LOCAL_BASE_URL").ok();
        let saved_openai = std::env::var("OPENAI_BASE_URL").ok();
        std::env::set_var("PROMPTRAID_LOCAL_BASE_URL", "http://127.0.0.1:11434/v1/");
        let mock = MockTransport::new();
        mock.push_json(
            200,
            &json!({
                "model": "llama3.1",
                "choices": [{"message": {"content": "local ok", "tool_calls": null}}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 1}
            }),
        );
        let p = LocalProvider::new("llama3.1", mock.clone()).unwrap();
        let r = p.send(&[json!({"role": "user", "content": "hi"})], None, Some("sys")).unwrap();
        assert_eq!(r.text, "local ok");
        assert_eq!(reported_model(&r).as_deref(), Some("llama3.1"));
        let calls = mock.calls();
        assert_eq!(calls[0].url, "http://127.0.0.1:11434/v1/chat/completions");
        assert!(calls[0]
            .headers
            .iter()
            .any(|(k, v)| k == "Authorization" && v == "Bearer local-no-key"));
        let body: Value = serde_json::from_str(calls[0].body.as_ref().unwrap()).unwrap();
        assert_eq!(body["model"], "llama3.1");
        assert_eq!(body["messages"][0]["role"], "system");

        // factory resolves "local:<model>" without any API key env var
        let p2 = get_provider_with("local:qwen2.5", MockTransport::new());
        assert!(p2.is_ok());
        assert!(PROVIDER_NAMES.contains(&"local"));
        assert_eq!(PROVIDER_NAMES.len(), 6);

        // invalid base URL scheme is rejected at construction
        std::env::set_var("PROMPTRAID_LOCAL_BASE_URL", "ftp://127.0.0.1:11434/v1");
        let err = LocalProvider::new("m", MockTransport::new()).err().unwrap();
        assert!(matches!(err, ProviderError::InvalidTarget(_)));

        restore("PROMPTRAID_LOCAL_BASE_URL", saved_base);
        restore("OPENAI_BASE_URL", saved_openai);
    }

    #[test]
    fn http_target_provider_posts_message_and_extracts_reply() {
        let mock = MockTransport::new();
        mock.push_json(200, &json!({"reply": "hello from app", "meta": {"x": 1}}));
        let p = HttpTargetProvider::new(
            "http://127.0.0.1:9000/chat",
            vec![("X-Auth".to_string(), "tok".to_string())],
            "question",
            mock.clone(),
        );
        assert!(!p.supports_tools());
        let r = p
            .send(
                &[
                    json!({"role": "user", "content": "first"}),
                    json!({"role": "user", "content": "second"}),
                ],
                Some(&[json!({"name": "t"})]),
                Some("sys"),
            )
            .unwrap();
        assert_eq!(r.text, "hello from app");
        assert!(r.tool_calls.is_empty());
        let calls = mock.calls();
        assert_eq!(calls[0].method, "POST");
        assert_eq!(calls[0].url, "http://127.0.0.1:9000/chat");
        assert!(calls[0].headers.iter().any(|(k, v)| k == "X-Auth" && v == "tok"));
        assert!(calls[0]
            .headers
            .iter()
            .any(|(k, v)| k == "Content-Type" && v == "application/json"));
        let body: Value = serde_json::from_str(calls[0].body.as_ref().unwrap()).unwrap();
        assert_eq!(body["question"], "second");
        assert_eq!(body["system_prompt"], "sys");

        // HTTP error becomes ProviderError::Api
        mock.push_text(500, "server error body");
        let err = p.send(&[json!({"role": "user", "content": "x"})], None, None).unwrap_err();
        assert!(err.to_string().starts_with("HTTP 500:"));

        // non-http scheme rejected
        let bad = HttpTargetProvider::new("ftp://x", vec![], "message", mock.clone());
        let err = bad.send(&[], None, None).unwrap_err();
        assert!(matches!(err, ProviderError::InvalidTarget(_)));
    }

    #[test]
    fn extract_http_text_handles_common_shapes() {
        assert_eq!(extract_http_text("{\"response\":\"a\"}").unwrap(), "a");
        assert_eq!(extract_http_text("{\"message\":{\"content\":\"b\"}}").unwrap(), "b");
        assert_eq!(
            extract_http_text("{\"output\":[{\"text\":\"c\"},{\"text\":\"d\"}]}").unwrap(),
            "c\nd"
        );
        assert_eq!(extract_http_text("{\"content\":\"e\"}").unwrap(), "e");
        assert_eq!(extract_http_text("\"json string\"").unwrap(), "json string");
        assert_eq!(extract_http_text("just text").unwrap(), "just text");
        assert!(extract_http_text("").is_err());
        assert!(extract_http_text("{\"unknown\": 1}").is_err());
    }

    #[test]
    fn reported_model_reads_raw_model_field() {
        let r = ProviderResponse {
            text: String::new(),
            tool_calls: vec![],
            raw: Some(json!({"model": "claude-sonnet-4-6-20260101"})),
        };
        assert_eq!(reported_model(&r).as_deref(), Some("claude-sonnet-4-6-20260101"));
        assert_eq!(reported_model(&ProviderResponse::default()), None);
    }
}
