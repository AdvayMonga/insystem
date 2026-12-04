//! Structured output: the grammar a chat reply must follow, checked token by token with
//! llguidance.
//!
//! The grammar covers the whole reply in the model's own format, so reasoning stays free text
//! and only the answer is held to the request: a JSON schema (`response_format`), or tool calls
//! (`tool_choice` `required` or a named function).

use insystem_core::{Constraint, Grammar};
use llguidance::api::TopLevelGrammar;
use llguidance::{Matcher, ParserFactory};
use serde_json::{json, Value};
use toktrie_hf_tokenizers::ByteTokenizer;

use crate::reply::Format;

/// What a request holds its reply to.
#[derive(Debug, PartialEq)]
pub enum Target {
    /// Answer text that is JSON meeting this schema.
    Json(Value),
    /// Calls, each to one of these tools: (name, parameters schema); several only when the
    /// flag (`parallel_tool_calls`) allows.
    Tools(Vec<(String, Value)>, bool),
}

/// The target a chat request sets with `response_format` or `tool_choice`, if any.
pub fn target(body: &Value) -> Result<Option<Target>, String> {
    let json = match body.pointer("/response_format/type").and_then(Value::as_str) {
        None | Some("text") => None,
        Some("json_object") => Some(json!({"type": "object"})),
        Some("json_schema") => Some(body.pointer("/response_format/json_schema/schema").cloned().ok_or("response_format json_schema needs json_schema.schema")?),
        Some(t) => return Err(format!("response_format {t} is not supported")),
    };
    let tools: Vec<(String, Value)> = body
        .get("tools")
        .and_then(Value::as_array)
        .map(|ts| {
            ts.iter()
                .filter_map(|t| {
                    let f = t.get("function")?;
                    Some((f.get("name")?.as_str()?.to_string(), f.get("parameters").cloned().unwrap_or_else(|| json!({"type": "object"}))))
                })
                .collect()
        })
        .unwrap_or_default();
    let forced = match body.get("tool_choice") {
        None | Some(Value::Null) => None,
        Some(Value::String(c)) if c == "auto" || c == "none" => None,
        Some(Value::String(c)) if c == "required" => {
            if tools.is_empty() {
                return Err("tool_choice required needs tools".into());
            }
            Some(tools)
        }
        Some(c) => {
            let name = c.pointer("/function/name").and_then(Value::as_str).ok_or(format!("tool_choice {c} is not supported"))?;
            let t = tools.into_iter().find(|t| t.0 == name).ok_or(format!("tool_choice names {name}, which is not in tools"))?;
            Some(vec![t])
        }
    };
    match (json, forced) {
        (Some(_), Some(_)) => Err("response_format and a forced tool_choice cannot be combined".into()),
        (Some(s), None) => Ok(Some(Target::Json(s))),
        (None, Some(t)) => Ok(Some(Target::Tools(t, body.get("parallel_tool_calls").and_then(Value::as_bool).unwrap_or(true)))),
        (None, None) => Ok(None),
    }
}

/// Where the prompt leaves a Hermes reply's reasoning.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Think {
    /// The reply may open a `<think>` block.
    Allowed,
    /// The prompt opened it: the reply starts inside it.
    Open,
    /// The prompt holds a closed one (thinking turned off): the reply has none.
    Done,
}

impl Think {
    pub fn of_prompt(prompt: &str) -> Self {
        let p = prompt.trim_end();
        if p.ends_with("<think>") {
            Think::Open
        } else if p.ends_with("</think>") {
            Think::Done
        } else {
            Think::Allowed
        }
    }
}

/// Whitespace JSON may hold between tokens: a space, or a line break and indentation. Bounded,
/// so a model cannot fill its output with whitespace.
const JSON_WHITESPACE: &str = r"[ \t]|\r?\n[ \t]{0,24}";

/// `s` as a `%json` grammar body, with whitespace bounded.
fn json_body(s: &Value) -> String {
    let mut s = s.clone();
    if let Some(o) = s.as_object_mut() {
        o.entry("x-guidance").or_insert_with(|| json!({"whitespace_pattern": JSON_WHITESPACE}));
    }
    serde_json::to_string(&s).expect("a JSON value serializes")
}

/// The Lark grammar for a reply in `format` that meets `t`, starting from `think`.
pub fn lark(format: Format, think: Think, t: &Target) -> Result<String, String> {
    let schema = json_body;
    match format {
        Format::Plain => match t {
            Target::Json(s) => Ok(format!("start: %json {}\n", schema(s))),
            Target::Tools(..) => Err("this model's chat template has no tool-call format".into()),
        },
        Format::Hermes => {
            // The markers are added tokens, which llguidance matches as special tokens.
            let head = match think {
                Think::Allowed => "start: (<think> TEXT? </think> WS?)? body",
                Think::Open => "start: TEXT? </think> WS? body",
                Think::Done => "start: WS? body",
            };
            let body = match t {
                Target::Json(s) => format!("body: %json {}", schema(s)),
                Target::Tools(ts, parallel) => {
                    let call = json!({"anyOf": ts.iter().map(|(n, p)| json!({
                        "type": "object",
                        "properties": {"name": {"const": n}, "arguments": p},
                        "required": ["name", "arguments"],
                        "additionalProperties": false,
                    })).collect::<Vec<_>>()});
                    let more = if *parallel { " (WS? call)*" } else { "" };
                    format!("body: call{more}\ncall: <tool_call> WS? %json {} WS? </tool_call>", schema(&call))
                }
            };
            Ok(format!("{head}\n{body}\nTEXT: /(?s:.+)/\nWS: /[ \\t\\r\\n]{{1,8}}/\n"))
        }
        Format::Harmony => {
            let answer = match t {
                Target::Json(s) => format!("answer: <|channel|> \"final\" <|message|> %json {}", schema(s)),
                // A Harmony message holds one call.
                Target::Tools(ts, _) => {
                    let calls = ts.iter().enumerate().map(|(i, (n, p))| {
                        let head = serde_json::to_string(&format!("commentary to=functions.{n}")).expect("a string serializes");
                        format!("call{i}: <|channel|> {head} \" \"? (<|constrain|> \"json\")? <|message|> %json {}", schema(p))
                    });
                    let names: Vec<String> = (0..ts.len()).map(|i| format!("call{i}")).collect();
                    format!("answer: {}\n{}", names.join(" | "), calls.collect::<Vec<_>>().join("\n"))
                }
            };
            Ok(format!("start: analysis* answer\nanalysis: <|channel|> \"analysis\" <|message|> TEXT? <|end|> <|start|> \"assistant\"\n{answer}\nTEXT: /(?s:.+)/\n"))
        }
    }
}

/// Builds constraints for one model's vocabulary.
pub struct Grammars {
    factory: ParserFactory,
    eos_bits: Vec<u32>,
}

impl Grammars {
    /// For the tokenizer in `tokenizer_json`; `vocab` is the model's logit width, `eos` the
    /// tokens that end a reply.
    pub fn new(tokenizer_json: &std::path::Path, vocab: usize, eos: &[u32]) -> anyhow::Result<Self> {
        let mut bt = ByteTokenizer::from_file(tokenizer_json)?;
        if !eos.is_empty() {
            bt.set_eos_tokens(eos);
        }
        let env = bt.into_tok_env(Some(vocab))?;
        let factory = ParserFactory::new_simple(&env)?;
        let mut eos_bits = vec![0u32; vocab.div_ceil(32)];
        for &t in eos.iter().filter(|&&t| (t as usize) < vocab) {
            eos_bits[t as usize / 32] |= 1 << (t % 32);
        }
        Ok(Self { factory, eos_bits })
    }

    /// A constraint for the reply described by the Lark grammar `lark`.
    pub fn constraint(&self, lark: &str) -> anyhow::Result<Constraint> {
        let m = Matcher::new(self.factory.create_parser(TopLevelGrammar::from_lark(lark.to_string())));
        if let Some(e) = m.get_error() {
            anyhow::bail!("{e}");
        }
        Ok(Constraint::new(Guided { m, eos_bits: self.eos_bits.clone() }))
    }
}

struct Guided {
    m: Matcher,
    eos_bits: Vec<u32>,
}

impl Grammar for Guided {
    fn allowed(&mut self) -> Vec<u32> {
        match self.m.compute_mask_or_eos() {
            Ok(v) => v.as_slice().to_vec(),
            Err(_) => self.eos_bits.clone(),
        }
    }

    fn accept(&mut self, token: u32) -> bool {
        let _ = self.m.consume_token(token);
        self.m.is_stopped()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn body(v: Value) -> Result<Option<Target>, String> {
        target(&v)
    }

    #[test]
    fn targets() {
        let tools = json!([{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}, {"type": "function", "function": {"name": "g"}}]);
        assert_eq!(body(json!({})), Ok(None));
        assert_eq!(body(json!({"response_format": {"type": "json_object"}})), Ok(Some(Target::Json(json!({"type": "object"})))));
        assert_eq!(body(json!({"response_format": {"type": "json_schema", "json_schema": {"schema": {"type": "integer"}}}})), Ok(Some(Target::Json(json!({"type": "integer"})))));
        assert!(body(json!({"response_format": {"type": "regex"}})).is_err());
        assert_eq!(body(json!({"tools": tools, "tool_choice": "auto"})), Ok(None));
        let Ok(Some(Target::Tools(t, true))) = body(json!({"tools": tools, "tool_choice": "required"})) else { panic!() };
        assert_eq!(t.len(), 2);
        let Ok(Some(Target::Tools(t, false))) = body(json!({"tools": tools, "parallel_tool_calls": false, "tool_choice": {"type": "function", "function": {"name": "g"}}})) else { panic!() };
        assert_eq!(t[0].0, "g");
        assert!(body(json!({"tools": tools, "tool_choice": {"type": "function", "function": {"name": "h"}}})).is_err());
        assert!(body(json!({"tool_choice": "required"})).is_err());
    }

    /// The grammars accept the canonical replies of real tokenizers. Set INSYSTEM_TEST_TOKENIZERS
    /// to a directory holding `qwen3/` and `gpt-oss/` tokenizer directories.
    #[test]
    fn grammars_accept_model_replies() {
        let Ok(root) = std::env::var("INSYSTEM_TEST_TOKENIZERS") else { return };
        let tools = Target::Tools(vec![("get_weather".into(), json!({"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}))], true);
        let json_t = Target::Json(json!({"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}));
        let ws = format!("{{{}\"a\": 3}}", " \n".repeat(30));
        let cases: [(&str, Format, Think, &Target, &str, bool); 9] = [
            ("qwen3", Format::Hermes, Think::Allowed, &json_t, "<think>\nhm\n</think>\n\n{\"a\": 3}", true),
            ("qwen3", Format::Hermes, Think::Allowed, &json_t, "{\"a\": 3}", true),
            ("qwen3", Format::Hermes, Think::Allowed, &json_t, "{\n  \"a\": 3\n}", true),
            ("qwen3", Format::Hermes, Think::Allowed, &json_t, "sure: {\"a\": 3}", false),
            ("qwen3", Format::Hermes, Think::Allowed, &json_t, &ws, false),
            ("qwen3", Format::Hermes, Think::Done, &json_t, "<think>x</think>{\"a\": 3}", false),
            ("qwen3", Format::Hermes, Think::Open, &tools, "ok\n</think>\n\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>", true),
            ("gpt-oss", Format::Harmony, Think::Allowed, &json_t, "<|channel|>analysis<|message|>think<|end|><|start|>assistant<|channel|>final<|message|>{\"a\": 3}", true),
            ("gpt-oss", Format::Harmony, Think::Allowed, &tools, "<|channel|>analysis<|message|>x<|end|><|start|>assistant<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>{\"city\": \"Paris\"}", true),
        ];
        for (model, format, think, t, reply, ok) in cases {
            let path = std::path::PathBuf::from(format!("{root}/{model}/tokenizer.json"));
            let tok = tokenizers::Tokenizer::from_file(&path).unwrap();
            let ids = tok.encode(reply, false).unwrap().get_ids().to_vec();
            let g = Grammars::new(&path, tok.get_vocab_size(true), &[]).unwrap();
            let l = lark(format, think, t).unwrap();
            let c = g.constraint(&l).unwrap_or_else(|e| panic!("{l}\n{e}"));
            let mut all = true;
            for &id in &ids {
                let a = c.allowed();
                if a.get(id as usize / 32).is_none_or(|w| w >> (id % 32) & 1 == 0) {
                    all = false;
                    break;
                }
                c.accept(id);
            }
            assert_eq!(all, ok, "{model}: {reply:?}");
        }
    }
}
