//! One choice of an answer: turns the engine's outputs for one request into what the API
//! returns: text or chat deltas, with stop strings applied and log-probabilities attached.

use insystem_core::RequestOutput;
use serde_json::{json, Value};

use crate::reply::{Decode, Delta, Detok, Parser};

/// Holds back text that may be the start of a stop string, and cuts the text at the first one.
#[derive(Default)]
pub struct StopText {
    stops: Vec<String>,
    held: String,
}

impl StopText {
    pub fn new(stops: Vec<String>) -> Self {
        Self { stops: stops.into_iter().filter(|s| !s.is_empty()).collect(), held: String::new() }
    }

    /// The text that can be released after `s`, and whether a stop string was reached (the
    /// text then ends before it).
    pub fn push(&mut self, s: &str) -> (String, bool) {
        if self.stops.is_empty() {
            return (s.to_string(), false);
        }
        self.held.push_str(s);
        if let Some(pos) = self.stops.iter().filter_map(|st| self.held.find(st.as_str())).min() {
            let out = self.held[..pos].to_string();
            self.held.clear();
            return (out, true);
        }
        // Keep the longest tail that some stop string starts with.
        let longest = self.stops.iter().map(String::len).max().unwrap_or(1);
        let keep = (1..=self.held.len().min(longest - 1))
            .rev()
            .map(|k| self.held.len() - k)
            .find(|&at| self.held.is_char_boundary(at) && self.stops.iter().any(|st| st.starts_with(&self.held[at..])))
            .unwrap_or(self.held.len());
        let out = self.held[..keep].to_string();
        self.held.drain(..keep);
        (out, false)
    }

    /// The text still held, at the end of the output.
    pub fn flush(&mut self) -> String {
        std::mem::take(&mut self.held)
    }
}

/// What one engine output adds to a choice.
#[derive(Default)]
pub struct Piece {
    /// Completion text, or the chat deltas.
    pub text: String,
    pub deltas: Vec<Delta>,
    pub token_ids: Vec<u32>,
    /// Chat log-probability entries (`logprobs.content`), or the completion's parallel lists.
    pub logprobs: Option<Value>,
    pub finish: Option<&'static str>,
}

pub struct Choice {
    pub index: usize,
    /// The engine request computing this choice.
    pub id: u64,
    parser: Option<Parser>,
    det: Detok,
    stop: StopText,
    logprobs: bool,
    pub calls: usize,
    pub n_out: usize,
    pub cached: usize,
    pub finish: Option<&'static str>,
}

impl Choice {
    /// A choice answered as chat when it has a `parser`, else as a completion.
    pub fn new(index: usize, id: u64, parser: Option<Parser>, stops: Vec<String>, logprobs: bool) -> Self {
        Self { index, id, parser, det: Detok::default(), stop: StopText::new(stops), logprobs, calls: 0, n_out: 0, cached: 0, finish: None }
    }

    pub fn is_chat(&self) -> bool {
        self.parser.is_some()
    }

    /// Adds an engine output. A piece whose `finish` is `stop` while the engine still runs the
    /// request means a stop string ended it; the caller aborts the request.
    pub fn push(&mut self, o: &RequestOutput, decode: Decode) -> Piece {
        let mut p = Piece::default();
        if self.finish.is_some() {
            return p;
        }
        self.n_out += o.new_tokens.len();
        self.cached += o.num_cached_tokens;
        p.token_ids = o.new_tokens.clone();
        if self.logprobs {
            p.logprobs = Some(self.logprob_entries(o, decode));
        }
        let done = o.finished.is_some();
        let mut hit = false;
        match &mut self.parser {
            Some(parser) => {
                let mut ds = parser.push(decode, &o.new_tokens);
                if done {
                    ds.extend(parser.finish(decode));
                }
                for d in ds {
                    if hit {
                        break;
                    }
                    match d {
                        Delta::Content(t) => {
                            let (t, h) = self.stop.push(&t);
                            hit = h;
                            if !t.is_empty() {
                                p.deltas.push(Delta::Content(t));
                            }
                        }
                        other => p.deltas.push(other),
                    }
                }
                if done && !hit {
                    let rest = self.stop.flush();
                    if !rest.is_empty() {
                        p.deltas.push(Delta::Content(rest));
                    }
                }
            }
            None => {
                let (t, h) = self.stop.push(&self.det.push(decode, &o.new_tokens));
                hit = h;
                p.text = t;
                if done && !hit {
                    p.text += &self.stop.flush();
                }
            }
        }
        self.calls += p.deltas.iter().filter(|d| matches!(d, Delta::ToolCall { .. })).count();
        p.finish = if hit { Some("stop") } else { o.finished.map(|f| f.as_str()) };
        if p.finish == Some("stop") && self.calls > 0 {
            p.finish = Some("tool_calls");
        }
        self.finish = p.finish;
        p
    }

    fn logprob_entries(&self, o: &RequestOutput, decode: Decode) -> Value {
        let tok = |t: u32| decode(&[t], true);
        if self.is_chat() {
            let entry = |t: u32, lp: f32| {
                let s = tok(t);
                json!({"token": s, "logprob": lp, "bytes": s.as_bytes()})
            };
            Value::Array(
                o.new_tokens
                    .iter()
                    .zip(&o.logprobs)
                    .enumerate()
                    .map(|(i, (&t, &lp))| {
                        let mut e = entry(t, lp);
                        e["top_logprobs"] = o.top_logprobs.get(i).map(|top| top.iter().map(|&(t, lp)| entry(t, lp)).collect()).unwrap_or_default();
                        e
                    })
                    .collect(),
            )
        } else {
            json!({
                "tokens": o.new_tokens.iter().map(|&t| tok(t)).collect::<Vec<_>>(),
                "token_logprobs": o.logprobs,
                "top_logprobs": (0..o.new_tokens.len())
                    .map(|i| o.top_logprobs.get(i).map(|top| top.iter().map(|&(t, lp)| (tok(t), json!(lp))).collect::<serde_json::Map<_, _>>()))
                    .collect::<Vec<_>>(),
            })
        }
    }
}

/// Joins a choice's pieces into one, for a reply that is not streamed.
pub fn join(pieces: Vec<Piece>, chat: bool) -> Piece {
    let mut out = Piece::default();
    let mut lp_chat = Vec::new();
    let (mut toks, mut tlps, mut tops) = (Vec::new(), Vec::new(), Vec::new());
    let mut any_lp = false;
    for p in pieces {
        out.text += &p.text;
        out.deltas.extend(p.deltas);
        out.token_ids.extend(p.token_ids);
        out.finish = p.finish.or(out.finish);
        if let Some(lp) = p.logprobs {
            any_lp = true;
            if chat {
                lp_chat.extend(lp.as_array().cloned().unwrap_or_default());
            } else {
                let arr = |k: &str| lp.get(k).and_then(Value::as_array).cloned().unwrap_or_default();
                toks.extend(arr("tokens"));
                tlps.extend(arr("token_logprobs"));
                tops.extend(arr("top_logprobs"));
            }
        }
    }
    if any_lp {
        out.logprobs = Some(if chat { Value::Array(lp_chat) } else { json!({"tokens": toks, "token_logprobs": tlps, "top_logprobs": tops}) });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(stops: &[&str], parts: &[&str]) -> (String, bool) {
        let mut s = StopText::new(stops.iter().map(|s| s.to_string()).collect());
        let mut out = String::new();
        for p in parts {
            let (t, hit) = s.push(p);
            out += &t;
            if hit {
                return (out, true);
            }
        }
        out += &s.flush();
        (out, false)
    }

    #[test]
    fn stop_strings() {
        assert_eq!(run(&["END"], &["abc", "dE", "NDxyz"]), ("abcd".into(), true));
        assert_eq!(run(&["END"], &["abcE", "Nope"]), ("abcENope".into(), false));
        assert_eq!(run(&["\n\n", "STOP"], &["a\n", "b", "\n", "\nc"]), ("a\nb".into(), true));
        assert_eq!(run(&[], &["x", "y"]), ("xy".into(), false));
        assert_eq!(run(&["é!"], &["café", "é!"]), ("café".into(), true));
    }
}
