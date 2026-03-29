use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::fmt::Debug;
use futures_util::stream::BoxStream;
use std::hash::{Hash, Hasher};

pub mod openai;
pub mod anthropic;
pub mod gemini;
pub mod mistral;
pub mod cohere;
pub mod perplexity;
pub mod together;
pub mod ollama;

// ─── Tool Call Types ───────────────────────────────────────────────────────────

/// A tool definition sent in the request (OpenAI-compatible format).
#[derive(Debug, Serialize, Deserialize, Clone, Hash)]
pub struct ToolDefinition {
    #[serde(rename = "type")]
    pub tool_type: String, // always "function"
    pub function: ToolFunction,
}

/// Function metadata inside a tool definition.
#[derive(Debug, Serialize, Deserialize, Clone, Hash)]
pub struct ToolFunction {
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parameters: Option<serde_json::Value>,
}

/// Controls how the model uses tools.
#[derive(Debug, Serialize, Deserialize, Clone, Hash)]
#[serde(rename_all = "snake_case")]
pub enum ToolChoice {
    None,
    Auto,
    Required,
    Function { name: String },
}

/// A tool call emitted by the model in a response.
#[derive(Debug, Serialize, Deserialize, Clone, Hash)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub call_type: String, // always "function"
    pub function: ToolCallFunction,
}

/// Function invocation details inside a tool call.
#[derive(Debug, Serialize, Deserialize, Clone, Hash)]
pub struct ToolCallFunction {
    pub name: String,
    pub arguments: String, // raw JSON string
}

// ─── Core Request / Response Types ─────────────────────────────────────────────

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub stream: bool,
    pub temperature: Option<f32>,
    pub max_tokens: Option<u32>,
    /// Tools the model can call.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<ToolDefinition>>,
    /// How the model should choose tools.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<ToolChoice>,
}

impl Hash for ChatRequest {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.model.hash(state);
        for msg in &self.messages {
            msg.hash(state);
        }
        self.stream.hash(state);
        if let Some(t) = self.temperature {
            t.to_bits().hash(state);
        }
        self.max_tokens.hash(state);
        // Hash tools and tool_choice for cache correctness
        self.tools.hash(state);
        self.tool_choice.hash(state);
    }
}

/// Content block in Anthropic-style array content.
#[derive(Debug, Serialize, Deserialize, Clone, Hash)]
#[serde(tag = "type")]
pub enum ContentBlock {
    #[serde(rename = "text")]
    Text { text: String },
    #[serde(rename = "tool_use")]
    ToolUse {
        id: String,
        name: String,
        input: serde_json::Value,
    },
    #[serde(rename = "tool_result")]
    ToolResult {
        tool_use_id: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        content: Option<serde_json::Value>,
        #[serde(skip_serializing_if = "Option::is_none")]
        is_error: Option<bool>,
    },
    /// Catch-all for unknown content block types (image, document, etc.)
    #[serde(other)]
    Unknown,
}

/// Flexible content that can be a plain string or an array of content blocks.
/// Deserializes from either format; serializes back to the original form.
#[derive(Debug, Clone, Hash)]
pub enum MessageContent {
    /// Plain text content (OpenAI format).
    Text(String),
    /// Array of content blocks (Anthropic/Cline format with tool_use, tool_result, etc.).
    Blocks(Vec<ContentBlock>),
}

impl MessageContent {
    /// Extract all plain text from this content, concatenated with newlines.
    pub fn text_only(&self) -> String {
        match self {
            MessageContent::Text(s) => s.clone(),
            MessageContent::Blocks(blocks) => blocks
                .iter()
                .filter_map(|b| match b {
                    ContentBlock::Text { text } => Some(text.as_str()),
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join("\n"),
        }
    }

    /// Check if this content has any tool_use blocks.
    pub fn has_tool_use(&self) -> bool {
        matches!(self, MessageContent::Blocks(blocks) if blocks.iter().any(|b| matches!(b, ContentBlock::ToolUse { .. })))
    }

    /// Check if this content has any tool_result blocks.
    pub fn has_tool_result(&self) -> bool {
        matches!(self, MessageContent::Blocks(blocks) if blocks.iter().any(|b| matches!(b, ContentBlock::ToolResult { .. })))
    }
}

impl Serialize for MessageContent {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        match self {
            MessageContent::Text(s) => serializer.serialize_str(s),
            MessageContent::Blocks(blocks) => blocks.serialize(serializer),
        }
    }
}

impl<'de> Deserialize<'de> for MessageContent {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let value = serde_json::Value::deserialize(deserializer)?;
        match value {
            serde_json::Value::String(s) => Ok(MessageContent::Text(s)),
            serde_json::Value::Array(arr) => {
                let blocks: Vec<ContentBlock> = serde_json::from_value(serde_json::Value::Array(arr))
                    .map_err(serde::de::Error::custom)?;
                Ok(MessageContent::Blocks(blocks))
            }
            serde_json::Value::Null => Ok(MessageContent::Text(String::new())),
            other => Err(serde::de::Error::custom(format!(
                "expected string or array for content, got: {}",
                other
            ))),
        }
    }
}

#[derive(Debug, Serialize, Deserialize, Clone, Hash)]
pub struct ChatMessage {
    pub role: String,
    /// Content can be a string (OpenAI) or array of content blocks (Anthropic/Cline).
    /// `null` or absent when the assistant message is a tool-call-only response.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<MessageContent>,
    /// Tool calls made by the assistant (only in assistant messages, OpenAI format).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    /// ID of the tool call this message responds to (only in tool messages, OpenAI format).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

impl ChatMessage {
    /// Convenience: create a simple text message.
    pub fn text(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: Some(MessageContent::Text(content.into())),
            tool_calls: None,
            tool_call_id: None,
        }
    }

    /// Create an assistant message that only contains tool calls (no text).
    pub fn tool_calls(calls: Vec<ToolCall>) -> Self {
        Self {
            role: "assistant".to_string(),
            content: None,
            tool_calls: Some(calls),
            tool_call_id: None,
        }
    }

    /// Create a tool result message (OpenAI format).
    pub fn tool_result(tool_call_id: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: "tool".to_string(),
            content: Some(MessageContent::Text(content.into())),
            tool_calls: None,
            tool_call_id: Some(tool_call_id.into()),
        }
    }

    /// Create a message with Anthropic-style content blocks.
    pub fn with_blocks(role: impl Into<String>, blocks: Vec<ContentBlock>) -> Self {
        Self {
            role: role.into(),
            content: Some(MessageContent::Blocks(blocks)),
            tool_calls: None,
            tool_call_id: None,
        }
    }
}

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct ChatResponse {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatChoice>,
    #[serde(default)]
    pub usage: Option<Usage>,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct ChatChoice {
    pub index: u32,
    pub message: ChatMessage,
    #[serde(default)]
    pub finish_reason: Option<String>,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct ChatResponseChunk {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatChunkChoice>,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct ChatChunkChoice {
    pub index: u32,
    pub delta: ChatChunkDelta,
    #[serde(default)]
    pub finish_reason: Option<String>,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct ChatChunkDelta {
    #[serde(default)]
    pub role: Option<String>,
    #[serde(default)]
    pub content: Option<String>,
    /// Tool-call deltas streamed incrementally.
    #[serde(default)]
    pub tool_calls: Option<Vec<ToolCallDelta>>,
}

/// A partial tool call arriving in a streaming chunk.
#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct ToolCallDelta {
    pub index: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
    pub call_type: Option<String>,
    pub function: ToolCallFunctionDelta,
}

/// Partial function data in a streaming tool-call delta.
#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct ToolCallFunctionDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default)]
    pub arguments: String,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct Usage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
}

#[async_trait]
pub trait LlmProvider: Send + Sync + Debug {
    async fn chat_completion(&self, request: ChatRequest) -> anyhow::Result<ChatResponse>;
    async fn chat_completion_stream(&self, request: ChatRequest) -> anyhow::Result<BoxStream<'static, anyhow::Result<ChatResponseChunk>>>;
    async fn health_check(&self) -> anyhow::Result<()>;
    fn name(&self) -> &str;
}
