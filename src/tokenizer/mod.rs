//! Token counting module for Sentinel.
//!
//! Uses tiktoken for GPT-family and Claude models (cl100k_base is close to
//! Claude's actual tokenizer), and a character-ratio heuristic for others.

use crate::provider::{ChatRequest, ChatResponse, MessageContent, ContentBlock};
use tiktoken_rs::{cl100k_base, o200k_base, p50k_base, CoreBPE};
use std::sync::OnceLock;

// ─── Cached Encoders ──────────────────────────────────────────────────────────

fn cl100k() -> &'static CoreBPE {
    static ENC: OnceLock<CoreBPE> = OnceLock::new();
    ENC.get_or_init(|| cl100k_base().expect("cl100k_base init failed"))
}

fn o200k() -> &'static CoreBPE {
    static ENC: OnceLock<CoreBPE> = OnceLock::new();
    ENC.get_or_init(|| o200k_base().expect("o200k_base init failed"))
}

fn p50k() -> &'static CoreBPE {
    static ENC: OnceLock<CoreBPE> = OnceLock::new();
    ENC.get_or_init(|| p50k_base().expect("p50k_base init failed"))
}

// ─── Encoder Selection ────────────────────────────────────────────────────────

/// Tokenizer family for a given model string.
#[derive(Debug, Clone, Copy, PartialEq)]
enum TokenizerKind {
    /// o200k_base: GPT-4o, o1, o3, o4-mini, chatgpt-4o-latest
    O200k,
    /// p50k_base: GPT-3, text-davinci, code-davinci, code-cushman
    P50k,
    /// cl100k_base: GPT-4, GPT-3.5-turbo, Claude (approx), Gemini (approx), and everything else
    Cl100k,
    /// Pure character-ratio fallback (unknown model families)
    Heuristic,
}

fn classify_model(model: &str) -> TokenizerKind {
    let m = model.to_lowercase();

    // ── OpenAI o-series and GPT-4o ──
    if m.contains("gpt-4o") || m.contains("chatgpt-4o") {
        return TokenizerKind::O200k;
    }
    if m.starts_with("o1") || m.starts_with("o3") || m.starts_with("o4") {
        return TokenizerKind::O200k;
    }

    // ── Legacy OpenAI ──
    if m.contains("gpt-3") || m.contains("text-davinci") || m.contains("code-davinci") || m.contains("code-cushman") {
        return TokenizerKind::P50k;
    }

    // ── Claude: cl100k_base is a very close approximation ──
    // Anthropic hasn't published their tokenizer, but empirical testing shows
    // cl100k_base is within ~2% of Claude's actual token counts.
    if m.contains("claude") {
        return TokenizerKind::Cl100k;
    }

    // ── GPT-4 and GPT-3.5-turbo ──
    if m.contains("gpt-4") || m.contains("gpt-3.5") {
        return TokenizerKind::Cl100k;
    }

    // ── xiaomi/mimo: uses a Chinese-focused tokenizer, heuristic works best ──
    if m.contains("mimo") {
        return TokenizerKind::Heuristic;
    }

    // ── Cline / OpenRouter / custom models: use cl100k as reasonable default ──
    // Cline proxies to many model providers; cl100k is the best general approximation.
    if m.contains("minimax") || m.contains("kwaipilot") || m.contains("glm") || m.contains("step") {
        return TokenizerKind::Cl100k;
    }

    // ── Everything else: Mistral, Gemini, Llama, Qwen, DeepSeek, etc. ──
    // cl100k_base is a reasonable default — most modern tokenizers are similar enough
    // for cost estimation purposes. Heuristic only for truly unknown models.
    if m.contains("mistral") || m.contains("mixtral") || m.contains("gemini") || m.contains("llama") || m.contains("qwen") || m.contains("deepseek") || m.contains("command") || m.contains("perplexity") {
        return TokenizerKind::Cl100k;
    }

    // Default: cl100k is a better default than raw heuristic
    TokenizerKind::Cl100k
}

// ─── Core Counting ────────────────────────────────────────────────────────────

/// Heuristic token count for models with no close BPE match.
/// Better than raw chars/4: accounts for whitespace, CJK, punctuation, and code.
fn heuristic_token_count(text: &str) -> u32 {
    if text.is_empty() {
        return 0;
    }

    let mut count = 0u32;
    let mut in_word = false;

    for c in text.chars() {
        if c.is_ascii_alphanumeric() || c == '_' {
            if !in_word {
                count += 1; // new word/token boundary
                in_word = true;
            }
        } else if '\u{4E00}' <= c && c <= '\u{9FFF}' || '\u{3400}' <= c && c <= '\u{4DBF}' {
            // CJK unified + extension A: ~1 token per char
            count += 1;
            in_word = false;
        } else if '\u{3040}' <= c && c <= '\u{30FF}' {
            // Hiragana / Katakana: ~1 token per 2 chars
            count += 1;
            in_word = false;
        } else if c.is_ascii_punctuation() {
            // Punctuation is usually its own token
            count += 1;
            in_word = false;
        } else if c.is_whitespace() {
            in_word = false;
        } else {
            // Other unicode (emoji, special): estimate ~1 token per char
            count += 1;
            in_word = false;
        }
    }

    count
}

/// Count tokens in a string for a specific model.
pub fn count_tokens(text: &str, model: &str) -> u32 {
    if text.is_empty() {
        return 0;
    }

    match classify_model(model) {
        TokenizerKind::O200k => o200k().encode_with_special_tokens(text).len() as u32,
        TokenizerKind::P50k => p50k().encode_with_special_tokens(text).len() as u32,
        TokenizerKind::Cl100k => cl100k().encode_with_special_tokens(text).len() as u32,
        TokenizerKind::Heuristic => heuristic_token_count(text),
    }
}

// ─── Content Block Counting ───────────────────────────────────────────────────

/// Count tokens in a MessageContent (handles both text and content blocks).
fn count_content_tokens(content: &MessageContent, model: &str) -> u32 {
    match content {
        MessageContent::Text(text) => count_tokens(text, model),
        MessageContent::Blocks(blocks) => {
            let mut total = 0u32;
            for block in blocks {
                match block {
                    ContentBlock::Text { text } => {
                        total += count_tokens(text, model);
                    }
                    ContentBlock::ToolUse { name, input, .. } => {
                        total += count_tokens(name, model);
                        total += count_tokens(&input.to_string(), model);
                        total += 10; // structural overhead
                    }
                    ContentBlock::ToolResult { content: Some(val), .. } => {
                        total += count_tokens(&val.to_string(), model);
                        total += 5;
                    }
                    ContentBlock::ToolResult { content: None, .. } => {
                        total += 5;
                    }
                    ContentBlock::Unknown => {
                        total += 5;
                    }
                }
            }
            total
        }
    }
}

// ─── Public API ───────────────────────────────────────────────────────────────

/// Count total input tokens for a ChatRequest.
pub fn count_request_tokens(request: &ChatRequest) -> u32 {
    let model = &request.model;
    let mut total = 0u32;

    // Every request has base overhead (priming tokens, role markers)
    total += 4;

    for message in &request.messages {
        // Per-message overhead: role token + separators (~4 tokens)
        total += 4;

        // Content tokens
        if let Some(ref content) = message.content {
            total += count_content_tokens(content, model);
        }

        // Tool calls in assistant messages (OpenAI format)
        if let Some(ref tool_calls) = message.tool_calls {
            for tc in tool_calls {
                total += count_tokens(&tc.function.name, model);
                total += count_tokens(&tc.function.arguments, model);
                total += 15; // structural overhead for tool_call wrapper
            }
        }

        // Tool response message: tool_call_id
        if let Some(ref id) = message.tool_call_id {
            total += count_tokens(id, model);
        }
    }

    // Tool definitions overhead
    if let Some(ref tools) = request.tools {
        for tool in tools {
            total += 4;
            total += count_tokens(&tool.function.name, model);
            if let Some(ref desc) = tool.function.description {
                total += count_tokens(desc, model);
            }
            if let Some(ref params) = tool.function.parameters {
                total += count_tokens(&params.to_string(), model);
            }
        }
        total += 2; // tools array wrapper
    }

    total
}

/// Count output tokens from a ChatResponse.
/// Prefers provider-reported usage, falls back to content estimation.
pub fn count_response_tokens(response: &ChatResponse) -> u32 {
    // Provider-reported tokens are authoritative
    if let Some(ref usage) = response.usage {
        return usage.completion_tokens;
    }

    // Estimate from response content
    let model = &response.model;
    let mut total = 0u32;

    for choice in &response.choices {
        if let Some(ref content) = choice.message.content {
            total += count_content_tokens(content, model);
        }
        if let Some(ref tool_calls) = choice.message.tool_calls {
            for tc in tool_calls {
                total += count_tokens(&tc.function.name, model);
                total += count_tokens(&tc.function.arguments, model);
                total += 15;
            }
        }
    }

    total
}

// ─── Token Count Result ───────────────────────────────────────────────────────

/// Token counting result for logging.
#[derive(Debug, Clone)]
pub struct TokenCount {
    pub input_tokens: u32,
    pub output_tokens: u32,
    pub total_tokens: u32,
}

impl TokenCount {
    pub fn new(input: u32, output: u32) -> Self {
        Self {
            input_tokens: input,
            output_tokens: output,
            total_tokens: input + output,
        }
    }
}

// ─── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gpt4o_uses_o200k() {
        assert_eq!(classify_model("gpt-4o"), TokenizerKind::O200k);
        assert_eq!(classify_model("chatgpt-4o-latest"), TokenizerKind::O200k);
    }

    #[test]
    fn test_o_series_uses_o200k() {
        assert_eq!(classify_model("o1-preview"), TokenizerKind::O200k);
        assert_eq!(classify_model("o3-mini"), TokenizerKind::O200k);
        assert_eq!(classify_model("o4-mini"), TokenizerKind::O200k);
    }

    #[test]
    fn test_claude_uses_cl100k() {
        assert_eq!(classify_model("claude-3-opus-20240229"), TokenizerKind::Cl100k);
        assert_eq!(classify_model("claude-3-5-sonnet"), TokenizerKind::Cl100k);
        assert_eq!(classify_model("claude-sonnet-4-20250514"), TokenizerKind::Cl100k);
    }

    #[test]
    fn test_gpt4_uses_cl100k() {
        assert_eq!(classify_model("gpt-4"), TokenizerKind::Cl100k);
        assert_eq!(classify_model("gpt-4-turbo"), TokenizerKind::Cl100k);
    }

    #[test]
    fn test_mimo_uses_heuristic() {
        assert_eq!(classify_model("xiaomi/mimo-v2-pro"), TokenizerKind::Heuristic);
    }

    #[test]
    fn test_token_count_english() {
        let text = "Hello, world! This is a test of the tokenizer.";
        let count = count_tokens(text, "gpt-4");
        assert!(count > 5 && count < 20, "Expected ~10 tokens, got {}", count);
    }

    #[test]
    fn test_token_count_claude_similar_to_gpt4() {
        let text = "The quick brown fox jumps over the lazy dog. This is a longer text to test token counting accuracy across different models.";
        let gpt4_count = count_tokens(text, "gpt-4");
        let claude_count = count_tokens(text, "claude-3-opus");
        // cl100k_base should give the same count for both
        assert_eq!(gpt4_count, claude_count);
    }

    #[test]
    fn test_heuristic_cjk() {
        let text = "你好世界这是一个测试";
        let count = heuristic_token_count(text);
        assert!(count >= 8, "CJK should be ~1 token per char, got {}", count);
    }

    #[test]
    fn test_empty_string() {
        assert_eq!(count_tokens("", "gpt-4"), 0);
        assert_eq!(count_tokens("", "claude-3"), 0);
        assert_eq!(count_tokens("", "xiaomi/mimo-v2-pro"), 0);
    }

    #[test]
    fn test_heuristic_code() {
        let code = r#"
fn main() {
    let x = 42;
    println!("Hello, world!");
}
"#;
        let count = heuristic_token_count(code);
        assert!(count > 10, "Code should have reasonable token count, got {}", count);
    }
}
