//! Tokenizer and chat template.

use std::path::Path;

use anyhow::Context;
use tokenizers::Tokenizer;

pub struct TextCodec {
    tok: Tokenizer,
    chat_template: Option<String>,
    bos: Option<String>,
    eos: Option<String>,
}

fn token_str(v: Option<&serde_json::Value>) -> Option<String> {
    match v? {
        serde_json::Value::String(s) => Some(s.clone()),
        serde_json::Value::Object(o) => o.get("content").and_then(|c| c.as_str()).map(String::from),
        _ => None,
    }
}

impl TextCodec {
    pub fn load(dir: &Path) -> anyhow::Result<Self> {
        let tok = Tokenizer::from_file(dir.join("tokenizer.json")).map_err(|e| anyhow::anyhow!("tokenizer.json: {e}"))?;
        let cfg: Option<serde_json::Value> = std::fs::read_to_string(dir.join("tokenizer_config.json")).ok().and_then(|s| serde_json::from_str(&s).ok());
        // The template is in `chat_template.jinja` beside the tokenizer, or in its config.
        let chat_template = std::fs::read_to_string(dir.join("chat_template.jinja"))
            .ok()
            .or_else(|| cfg.as_ref().and_then(|c| c.get("chat_template")).and_then(|v| v.as_str()).map(String::from));
        Ok(Self {
            tok,
            chat_template,
            bos: token_str(cfg.as_ref().and_then(|c| c.get("bos_token"))),
            eos: token_str(cfg.as_ref().and_then(|c| c.get("eos_token"))),
        })
    }

    /// Uses `template`, when given, in place of the model's.
    pub fn with_chat_template(mut self, template: Option<String>) -> Self {
        self.chat_template = template.or(self.chat_template);
        self
    }

    pub fn encode(&self, text: &str) -> anyhow::Result<Vec<u32>> {
        Ok(self.tok.encode(text, false).map_err(|e| anyhow::anyhow!("{e}"))?.get_ids().to_vec())
    }

    pub fn decode(&self, ids: &[u32]) -> anyhow::Result<String> {
        self.tok.decode(ids, true).map_err(|e| anyhow::anyhow!("{e}"))
    }

    /// Renders `messages` (and `tools`, when given) with the model's Jinja chat template, ending
    /// with the assistant turn. `kwargs` are further template variables, such as
    /// `reasoning_effort` or `enable_thinking`.
    pub fn chat_prompt(&self, messages: &[serde_json::Value], tools: Option<&serde_json::Value>, kwargs: &serde_json::Map<String, serde_json::Value>) -> anyhow::Result<String> {
        let tpl = self.chat_template.as_deref().context("the model has no chat_template")?;
        let mut env = minijinja::Environment::new();
        minijinja_contrib_pycompat(&mut env);
        env.add_template("chat", tpl)?;
        let mut ctx = kwargs.clone();
        ctx.insert("messages".into(), serde_json::Value::from(messages.to_vec()));
        if let Some(t) = tools {
            ctx.insert("tools".into(), t.clone());
        }
        ctx.insert("add_generation_prompt".into(), true.into());
        ctx.insert("bos_token".into(), self.bos.clone().unwrap_or_default().into());
        ctx.insert("eos_token".into(), self.eos.clone().unwrap_or_default().into());
        Ok(env.get_template("chat")?.render(minijinja::Value::from(minijinja::value::Serde(&ctx)))?)
    }

    /// The reply format the chat template teaches.
    pub fn reply_format(&self) -> crate::reply::Format {
        crate::reply::Format::of_template(self.chat_template.as_deref().unwrap_or(""))
    }

    /// Harmony's special tokens, if the vocabulary has them.
    pub fn harmony_tokens(&self) -> Option<crate::reply::HarmonyTokens> {
        let id = |s: &str| self.tok.token_to_id(s);
        Some(crate::reply::HarmonyTokens { start: id("<|start|>")?, message: id("<|message|>")?, end: id("<|end|>")?, call: id("<|call|>")?, ret: id("<|return|>")? })
    }

    /// Decodes `ids`, keeping special tokens when `keep_special`.
    pub fn decode_with(&self, ids: &[u32], keep_special: bool) -> String {
        self.tok.decode(ids, !keep_special).unwrap_or_default()
    }
}

/// What transformers gives chat templates beyond Jinja: Python's methods on strings, lists and
/// dicts, `tojson` as Python's `json.dumps`, `strftime_now` and `raise_exception`.
fn minijinja_contrib_pycompat(env: &mut minijinja::Environment) {
    use minijinja::value::{Kwargs, Value};
    use minijinja::{Error, ErrorKind};
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    env.add_function("strftime_now", |fmt: String| chrono::Utc::now().format(&fmt).to_string());
    env.add_function("raise_exception", |msg: String| -> Result<Value, Error> { Err(Error::new(ErrorKind::InvalidOperation, msg)) });
    env.add_filter("tojson", |v: Value, kwargs: Kwargs| -> Result<Value, Error> {
        let indent: Option<usize> = kwargs.get("indent")?;
        let json = serde_json::to_value(&v).map_err(|e| Error::new(ErrorKind::InvalidOperation, e.to_string()))?;
        let mut out = String::new();
        py_json(&json, indent, 0, &mut out);
        Ok(Value::from_safe_string(out))
    });
}

/// `json.dumps(v, ensure_ascii=False, indent=indent)`: `", "` and `": "` between items without an
/// indent, newlines and `indent` spaces per level with one.
fn py_json(v: &serde_json::Value, indent: Option<usize>, level: usize, out: &mut String) {
    use serde_json::Value as J;
    let (open_sep, item_sep, close_sep) = match indent {
        Some(n) => (format!("\n{}", " ".repeat(n * (level + 1))), format!(",\n{}", " ".repeat(n * (level + 1))), format!("\n{}", " ".repeat(n * level))),
        None => (String::new(), ", ".into(), String::new()),
    };
    match v {
        J::Array(a) if !a.is_empty() => {
            out.push('[');
            out.push_str(&open_sep);
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push_str(&item_sep);
                }
                py_json(x, indent, level + 1, out);
            }
            out.push_str(&close_sep);
            out.push(']');
        }
        J::Object(o) if !o.is_empty() => {
            out.push('{');
            out.push_str(&open_sep);
            for (i, (k, x)) in o.iter().enumerate() {
                if i > 0 {
                    out.push_str(&item_sep);
                }
                out.push_str(&serde_json::to_string(k).unwrap_or_default());
                out.push_str(": ");
                py_json(x, indent, level + 1, out);
            }
            out.push_str(&close_sep);
            out.push('}');
        }
        J::Number(n) if n.is_f64() => {
            // Python writes whole floats with a trailing ".0".
            let f = n.as_f64().unwrap_or_default();
            out.push_str(&if f.fract() == 0.0 && f.abs() < 1e16 { format!("{f:.1}") } else { n.to_string() });
        }
        other => out.push_str(&serde_json::to_string(other).unwrap_or_default()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tojson_writes_as_python_does() {
        let mut env = minijinja::Environment::new();
        minijinja_contrib_pycompat(&mut env);
        let v = serde_json::json!({"b": [1, 2.0, "x<y"], "a": {}, "c": {"d": null}});
        let render = |t: &str| env.render_str(t, minijinja::context! { v => minijinja::Value::from(minijinja::value::Serde(&v)) }).unwrap();
        assert_eq!(render("{{ v | tojson }}"), r#"{"b": [1, 2.0, "x<y"], "a": {}, "c": {"d": null}}"#);
        assert_eq!(render("{{ v.c | tojson(indent=2) }}"), "{\n  \"d\": null\n}");
        assert_eq!(render("{% for k, x in v.items() %}{{ k }}{% endfor %}"), "bac");
    }

    /// Renders a model's chat template as transformers does. Runs when INSYSTEM_CHAT_MODEL names a
    /// model directory holding `expected_chat.txt`: transformers' `apply_chat_template` of the
    /// messages below with `add_generation_prompt=True`.
    #[test]
    fn chat_template_matches_transformers() {
        let Ok(dir) = std::env::var("INSYSTEM_CHAT_MODEL") else { return };
        let dir = Path::new(&dir);
        let codec = TextCodec::load(dir).unwrap();
        let msgs: Vec<_> = [("system", "You are a coding agent."), ("user", "List the files."), ("assistant", "Sure."), ("user", "Now read main.rs.")].iter().map(|(r, c)| serde_json::json!({"role": r, "content": c})).collect();
        let want = std::fs::read_to_string(dir.join("expected_chat.txt")).unwrap();
        assert_eq!(codec.chat_prompt(&msgs, None, &Default::default()).unwrap(), want);
    }
}

#[cfg(test)]
mod agent_tests {
    use super::*;
    use crate::reply::{Delta, Format, Parser};
    use serde_json::json;

    /// With a real model's tokenizer and template (INSYSTEM_CHAT_MODEL): a prompt with tools and
    /// a past tool call renders, and the model's own way of writing reasoning, a reply and a tool
    /// call parses back into them.
    #[test]
    fn tools_render_and_replies_parse() {
        let Ok(dir) = std::env::var("INSYSTEM_CHAT_MODEL") else { return };
        let codec = TextCodec::load(Path::new(&dir)).unwrap();
        let tools = json!([{"type": "function", "function": {"name": "get_weather", "description": "Weather for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]);
        let msgs = [
            json!({"role": "user", "content": "Weather in Paris?"}),
            json!({"role": "assistant", "content": "", "reasoning_content": "Need the tool.", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}]}),
            json!({"role": "tool", "tool_call_id": "c1", "content": "{\"temp\": 21}"}),
        ];
        let prompt = codec.chat_prompt(&msgs, Some(&tools), &Default::default()).unwrap();
        assert!(prompt.contains("get_weather"), "{prompt}");
        let reply = match codec.reply_format() {
            Format::Harmony => "<|channel|>analysis<|message|>It is warm.<|end|><|start|>assistant<|channel|>final<|message|>21 degrees.<|return|>",
            Format::Hermes => "<think>\nIt is warm.\n</think>\n\n21 degrees.",
            Format::Plain => return,
        };
        let call = match codec.reply_format() {
            Format::Harmony => "<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>{\"city\":\"Lyon\"}<|call|>",
            _ => "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Lyon\"}}\n</tool_call>",
        };
        let decode = |ids: &[u32], keep: bool| codec.decode_with(ids, keep);
        let parse = |text: &str| {
            let mut p = Parser::new(codec.reply_format(), &prompt, codec.harmony_tokens());
            let mut out: Vec<Delta> = codec.encode(text).unwrap().iter().flat_map(|&t| p.push(&decode, &[t])).collect();
            out.extend(p.finish(&decode));
            let (mut r, mut c, mut calls) = (String::new(), String::new(), Vec::new());
            for d in out {
                match d {
                    Delta::Reasoning(t) => r += &t,
                    Delta::Content(t) => c += &t,
                    Delta::ToolCall { name, arguments } => calls.push((name, serde_json::from_str::<serde_json::Value>(&arguments).unwrap())),
                }
            }
            (r.trim().to_string(), c, calls)
        };
        assert_eq!(parse(reply), ("It is warm.".into(), "21 degrees.".into(), vec![]));
        assert_eq!(parse(call).2, vec![("get_weather".to_string(), json!({"city": "Lyon"}))]);
    }

    /// With a real model's template (INSYSTEM_CHAT_MODEL): the prefix warmed after a reply, with
    /// or without reasoning and tool calls, begins the next turn's prompt and holds the reply.
    #[test]
    fn next_turn_prefix_begins_the_next_turn() {
        let Ok(dir) = std::env::var("INSYSTEM_CHAT_MODEL") else { return };
        let codec = TextCodec::load(Path::new(&dir)).unwrap();
        let tools = json!([{"type": "function", "function": {"name": "get_weather", "description": "Weather for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]);
        let user = json!({"role": "user", "content": "Weather in Paris?"});
        let call = json!([{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Lyon\"}"}}]);
        for (reasoning, calls) in [(true, true), (false, true), (true, false), (false, false)] {
            let mut reply = json!({"role": "assistant", "content": if calls { "" } else { "Sunny." }});
            if reasoning {
                reply["reasoning_content"] = "Need the tool.".into();
            }
            let follow = if calls {
                reply["tool_calls"] = call.clone();
                json!({"role": "tool", "tool_call_id": "c1", "content": "{\"temp\": 21}"})
            } else {
                json!({"role": "user", "content": "And Rome?"})
            };
            let chat = json!({"messages": [user], "tools": tools});
            let prefix = crate::http::next_turn_prefix(&codec, &chat, &reply).unwrap();
            let next = crate::http::render_chat(&codec, &json!({"messages": [user, reply, follow], "tools": tools})).unwrap();
            assert!(next.starts_with(&prefix) && prefix.contains(if calls { "Lyon" } else { "Sunny." }), "reasoning {reasoning} calls {calls}\nprefix:\n{prefix}\nnext:\n{next}");
        }
    }
}
