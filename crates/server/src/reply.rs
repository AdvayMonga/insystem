//! Splits a chat model's output into reasoning, the reply, and tool calls, in the format the
//! model's chat template trains it to write:
//!
//! - **Harmony** (gpt-oss): messages `<|channel|>NAME [to=functions.TOOL] ... <|message|>BODY`
//!   ended by `<|end|>`, `<|call|>` or `<|return|>`. `analysis` is reasoning, `final` the reply,
//!   a message to `functions.TOOL` a tool call whose body is its arguments.
//! - **Hermes** (Qwen3 and others): reasoning in `<think>...</think>`, each tool call a JSON
//!   object `{"name": ..., "arguments": ...}` in `<tool_call>...</tool_call>`, the rest the reply.
//! - **Plain**: everything is the reply.
//!
//! Parsers take token ids as they are generated and return what each step adds, so a stream
//! sends reasoning and reply text as it comes and each tool call once it is complete.

use serde_json::Value;

#[derive(Clone, Debug, PartialEq)]
pub enum Delta {
    Reasoning(String),
    Content(String),
    ToolCall { name: String, arguments: String },
}

/// Decodes token ids to text; the flag keeps special tokens.
pub type Decode<'a> = &'a dyn Fn(&[u32], bool) -> String;

/// Ids decoded so far, and the text of them already returned.
#[derive(Default)]
pub struct Detok {
    pub ids: Vec<u32>,
    sent: usize,
}

impl Detok {
    /// Text the new ids add, held back while it ends inside a multi-byte character.
    pub fn push(&mut self, decode: Decode, toks: &[u32]) -> String {
        self.ids.extend_from_slice(toks);
        let full = decode(&self.ids, false);
        if full.ends_with('\u{FFFD}') || full.len() < self.sent || !full.is_char_boundary(self.sent) {
            return String::new();
        }
        let d = full[self.sent..].to_string();
        self.sent = full.len();
        d
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Format {
    Plain,
    Hermes,
    Harmony,
}

impl Format {
    /// The format a chat template teaches.
    pub fn of_template(template: &str) -> Self {
        if template.contains("<|channel|>") {
            Format::Harmony
        } else if template.contains("<tool_call>") || template.contains("<think>") {
            Format::Hermes
        } else {
            Format::Plain
        }
    }
}

/// The special tokens Harmony uses.
#[derive(Clone, Copy, Debug)]
pub struct HarmonyTokens {
    pub start: u32,
    pub message: u32,
    pub end: u32,
    pub call: u32,
    pub ret: u32,
}

pub enum Parser {
    Plain(Detok),
    Hermes(Hermes),
    Harmony(Harmony),
}

impl Parser {
    /// A parser for a reply that continues `prompt`, the rendered chat prompt.
    pub fn new(format: Format, prompt: &str, harmony: Option<HarmonyTokens>) -> Self {
        match (format, harmony) {
            (Format::Harmony, Some(t)) => Parser::Harmony(Harmony { t, state: HState::Header, header: Vec::new(), body: Detok::default() }),
            (Format::Hermes, _) => Parser::Hermes(Hermes::new(prompt.trim_end().ends_with("<think>"))),
            _ => Parser::Plain(Detok::default()),
        }
    }

    pub fn push(&mut self, decode: Decode, ids: &[u32]) -> Vec<Delta> {
        match self {
            Parser::Plain(d) => content(d.push(decode, ids)),
            Parser::Hermes(h) => {
                let text = h.detok.push(decode, ids);
                h.push(&text)
            }
            Parser::Harmony(h) => ids.iter().flat_map(|&t| h.push(decode, t)).collect(),
        }
    }

    /// What is left when generation ends.
    pub fn finish(&mut self, decode: Decode) -> Vec<Delta> {
        match self {
            Parser::Plain(_) => Vec::new(),
            Parser::Hermes(h) => h.finish(),
            Parser::Harmony(h) => h.finish(decode),
        }
    }
}

fn content(s: String) -> Vec<Delta> {
    if s.is_empty() {
        Vec::new()
    } else {
        vec![Delta::Content(s)]
    }
}

#[derive(Clone, Copy, PartialEq)]
enum HermesState {
    Content,
    Think,
    Tool,
}

pub struct Hermes {
    detok: Detok,
    state: HermesState,
    buf: String,
    /// At the start of a reply segment, where the whitespace after a closing tag is dropped.
    segment_start: bool,
}

impl Hermes {
    fn new(in_think: bool) -> Self {
        Self { detok: Detok::default(), state: if in_think { HermesState::Think } else { HermesState::Content }, buf: String::new(), segment_start: true }
    }

    fn markers(&self) -> &'static [&'static str] {
        match self.state {
            HermesState::Content => &["<think>", "<tool_call>"],
            HermesState::Think => &["</think>"],
            HermesState::Tool => &["</tool_call>"],
        }
    }

    fn emit(&mut self, text: &str, out: &mut Vec<Delta>) {
        let text = if self.segment_start && self.state == HermesState::Content { text.trim_start() } else { text };
        if text.is_empty() {
            return;
        }
        self.segment_start = false;
        match self.state {
            HermesState::Content => out.push(Delta::Content(text.to_string())),
            HermesState::Think => out.push(Delta::Reasoning(text.to_string())),
            HermesState::Tool => unreachable!("tool calls are emitted whole"),
        }
    }

    fn push(&mut self, text: &str) -> Vec<Delta> {
        self.buf.push_str(text);
        let mut out = Vec::new();
        loop {
            let found = self.markers().iter().filter_map(|m| self.buf.find(m).map(|i| (i, *m))).min();
            let Some((i, marker)) = found else { break };
            let before = self.buf[..i].to_string();
            self.buf.drain(..i + marker.len());
            match (self.state, marker) {
                (HermesState::Tool, _) => out.push(tool_call(&before)),
                (_, _) => self.emit(&before, &mut out),
            }
            self.state = match marker {
                "<think>" => HermesState::Think,
                "<tool_call>" => HermesState::Tool,
                _ => HermesState::Content,
            };
            self.segment_start = true;
        }
        // Hold back a tail that may be the start of a marker; a tool call waits for its end.
        if self.state != HermesState::Tool {
            let keep = self.markers().iter().map(|m| partial_suffix(&self.buf, m)).max().unwrap_or(0);
            let ready = self.buf[..self.buf.len() - keep].to_string();
            self.buf.drain(..self.buf.len() - keep);
            self.emit(&ready, &mut out);
        }
        out
    }

    fn finish(&mut self) -> Vec<Delta> {
        let rest = std::mem::take(&mut self.buf);
        let mut out = Vec::new();
        if self.state == HermesState::Tool {
            // An unfinished tool call is returned as text.
            self.state = HermesState::Content;
            self.emit(&format!("<tool_call>{rest}"), &mut out);
        } else {
            self.emit(&rest, &mut out);
        }
        out
    }
}

/// Length of the longest proper prefix of `marker` that `s` ends with.
fn partial_suffix(s: &str, marker: &str) -> usize {
    (1..marker.len()).rev().find(|&n| s.ends_with(&marker[..n])).unwrap_or(0)
}

/// A Hermes tool call body; one that is not `{"name": ..., "arguments": ...}` is returned as text.
fn tool_call(body: &str) -> Delta {
    match serde_json::from_str::<Value>(body.trim()) {
        Ok(v) if v.get("name").and_then(Value::as_str).is_some() => {
            let arguments = match v.get("arguments") {
                Some(Value::String(s)) => s.clone(),
                Some(a) => a.to_string(),
                None => "{}".into(),
            };
            Delta::ToolCall { name: v["name"].as_str().unwrap_or_default().to_string(), arguments }
        }
        _ => Delta::Content(format!("<tool_call>{body}</tool_call>")),
    }
}

enum HState {
    /// Between messages: reading a message's header up to `<|message|>`.
    Header,
    Body(Kind),
}

#[derive(Clone)]
enum Kind {
    Reasoning,
    Content,
    Tool(String),
}

pub struct Harmony {
    t: HarmonyTokens,
    state: HState,
    header: Vec<u32>,
    body: Detok,
}

impl Harmony {
    fn push(&mut self, decode: Decode, tok: u32) -> Vec<Delta> {
        let t = self.t;
        match &self.state {
            HState::Header if tok == t.message => {
                self.state = HState::Body(header_kind(&decode(&self.header, true)));
                self.body = Detok::default();
                Vec::new()
            }
            HState::Header => {
                if tok == t.start {
                    self.header.clear();
                } else {
                    self.header.push(tok);
                }
                Vec::new()
            }
            HState::Body(_) if tok == t.end || tok == t.call || tok == t.ret => self.close(decode),
            HState::Body(kind) => {
                let kind = kind.clone();
                let text = self.body.push(decode, &[tok]);
                match kind {
                    Kind::Tool(_) => Vec::new(),
                    Kind::Reasoning if !text.is_empty() => vec![Delta::Reasoning(text)],
                    Kind::Content => content(text),
                    Kind::Reasoning => Vec::new(),
                }
            }
        }
    }

    /// Ends the current message.
    fn close(&mut self, decode: Decode) -> Vec<Delta> {
        let HState::Body(kind) = std::mem::replace(&mut self.state, HState::Header) else { return Vec::new() };
        self.header.clear();
        match kind {
            Kind::Tool(name) => vec![Delta::ToolCall { name, arguments: decode(&self.body.ids, false).trim().to_string() }],
            _ => Vec::new(),
        }
    }

    fn finish(&mut self, decode: Decode) -> Vec<Delta> {
        self.close(decode)
    }
}

/// What a Harmony header (`<|channel|>commentary to=functions.get_weather <|constrain|>json`,
/// possibly with the recipient first) says the message is.
fn header_kind(header: &str) -> Kind {
    if let Some(i) = header.find("to=") {
        let to: String = header[i + 3..].chars().take_while(|c| !c.is_whitespace() && *c != '<').collect();
        if let Some(name) = to.strip_prefix("functions.") {
            return Kind::Tool(name.to_string());
        }
    }
    let channel: String = header.split("<|channel|>").nth(1).unwrap_or("").chars().take_while(|c| c.is_alphanumeric()).collect();
    match channel.as_str() {
        "analysis" => Kind::Reasoning,
        _ => Kind::Content,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A toy vocabulary: ids 0..=4 are Harmony's specials, the rest map to `words`.
    const SPECIAL: [&str; 5] = ["<|start|>", "<|message|>", "<|end|>", "<|call|>", "<|return|>"];
    const T: HarmonyTokens = HarmonyTokens { start: 0, message: 1, end: 2, call: 3, ret: 4 };

    fn vocab<'a>(words: &'a [&'a str]) -> impl Fn(&[u32], bool) -> String + 'a {
        move |ids: &[u32], keep: bool| {
            ids.iter()
                .map(|&i| match i as usize {
                    i if i < SPECIAL.len() => if keep { SPECIAL[i] } else { "" },
                    i => words[i - SPECIAL.len()],
                })
                .collect()
        }
    }

    fn run(p: &mut Parser, decode: Decode, ids: &[u32]) -> Vec<Delta> {
        let mut out: Vec<Delta> = ids.iter().flat_map(|&i| p.push(decode, &[i])).collect();
        out.extend(p.finish(decode));
        // Merge consecutive text of one kind, as a client does.
        let mut merged: Vec<Delta> = Vec::new();
        for d in out {
            match (merged.last_mut(), d) {
                (Some(Delta::Reasoning(a)), Delta::Reasoning(b)) | (Some(Delta::Content(a)), Delta::Content(b)) => a.push_str(&b),
                (_, d) => merged.push(d),
            }
        }
        merged
    }

    #[test]
    fn harmony_splits_reasoning_reply_and_tool_calls() {
        let words = ["<|channel|>analysis", "Think", " more", "<|channel|>final", "Hi", " there", "<|channel|>commentary to=functions.get_weather <|constrain|>json", "{\"city\":", "\"Paris\"}"];
        let w = |i: u32| i + SPECIAL.len() as u32;
        let decode = vocab(&words);
        let mut p = Parser::new(Format::Harmony, "<|start|>assistant", Some(T));
        let ids = [w(0), 1, w(1), w(2), 2, 0, w(3), 1, w(4), w(5), 4];
        assert_eq!(run(&mut p, &decode, &ids), vec![Delta::Reasoning("Think more".into()), Delta::Content("Hi there".into())]);
        let mut p = Parser::new(Format::Harmony, "<|start|>assistant", Some(T));
        let ids = [w(0), 1, w(1), 2, 0, w(6), 1, w(7), w(8), 3];
        assert_eq!(run(&mut p, &decode, &ids), vec![Delta::Reasoning("Think".into()), Delta::ToolCall { name: "get_weather".into(), arguments: "{\"city\":\"Paris\"}".into() }]);
    }

    fn hermes(prompt: &str, pieces: &[&str]) -> Vec<Delta> {
        let decode = vocab(pieces);
        let ids: Vec<u32> = (0..pieces.len() as u32).map(|i| i + SPECIAL.len() as u32).collect();
        run(&mut Parser::new(Format::Hermes, prompt, None), &decode, &ids)
    }

    #[test]
    fn hermes_splits_reasoning_reply_and_tool_calls() {
        // Markers split across tokens, as a tokenizer may produce them.
        let got = hermes("<|im_start|>assistant\n", &["<thi", "nk>Plan", " it</th", "ink>\n\nCalling.", "<tool_call>\n{\"name\": \"ls\", ", "\"arguments\": {\"path\": \".\"}}\n</tool_call>"]);
        assert_eq!(got, vec![Delta::Reasoning("Plan it".into()), Delta::Content("Calling.".into()), Delta::ToolCall { name: "ls".into(), arguments: "{\"path\":\".\"}".into() }]);
        // A prompt that opens the reasoning block.
        assert_eq!(hermes("<|im_start|>assistant\n<think>\n", &["a", "</think>", "b"]), vec![Delta::Reasoning("a".into()), Delta::Content("b".into())]);
        // Text that only looks like the start of a marker is kept.
        assert_eq!(hermes("", &["x <", "b>"]), vec![Delta::Content("x <b>".into())]);
        // A malformed or unfinished tool call comes back as text.
        assert_eq!(hermes("", &["<tool_call>oops</tool_call>"]), vec![Delta::Content("<tool_call>oops</tool_call>".into())]);
        assert_eq!(hermes("", &["<tool_call>{\"na"]), vec![Delta::Content("<tool_call>{\"na".into())]);
    }

    #[test]
    fn formats_follow_the_template() {
        assert_eq!(Format::of_template("{{ '<|channel|>analysis' }}"), Format::Harmony);
        assert_eq!(Format::of_template("{{ '<tool_call>' }}"), Format::Hermes);
        assert_eq!(Format::of_template("{{ messages }}"), Format::Plain);
    }
}
