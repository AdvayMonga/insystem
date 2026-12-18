//! `POST /v1/responses`: OpenAI's Responses API over the chat path. The request's input items
//! become chat messages; the reply's reasoning, text and tool calls become output items, whole
//! or as the API's typed stream events. Responses are not stored: a request carries its full
//! input (`store` is ignored, `previous_response_id` refused).

use std::convert::Infallible;
use std::sync::atomic::Ordering;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use insystem_core::{Request, RequestOutput};
use serde_json::{json, Map, Value};
use tokio::sync::mpsc as amp;
use tokio_stream::wrappers::UnboundedReceiverStream;
use tokio_stream::StreamExt;

use crate::answer::Choice;
use crate::http::{agent_hints, constraint, err, recv_until, refuse, render_chat, sampling_params, warm_next_turn, Shared};
use crate::metrics::Tracker;
use crate::reply::{Delta, Parser};

/// A message's text from a string or a list of `input_text`/`output_text`/`text` parts.
fn item_text(content: Option<&Value>) -> Result<String, String> {
    match content {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::String(s)) => Ok(s.clone()),
        Some(Value::Array(parts)) => parts
            .iter()
            .map(|p| match (p.get("type").and_then(Value::as_str), p.get("text").and_then(Value::as_str)) {
                (Some("input_text" | "output_text" | "text" | "reasoning_text" | "summary_text"), Some(t)) => Ok(t.to_string()),
                (kind, _) => Err(format!("unsupported content part {kind:?}; only text is accepted")),
            })
            .collect::<Result<Vec<_>, _>>()
            .map(|t| t.concat()),
        Some(other) => Err(format!("unsupported content {other}")),
    }
}

/// The chat completion request a Responses request asks for.
pub fn to_chat(body: &Value) -> Result<Value, String> {
    if body.get("previous_response_id").is_some_and(|v| !v.is_null()) {
        return Err("responses are not stored; send the whole conversation as input instead of previous_response_id".into());
    }
    let mut msgs: Vec<Value> = Vec::new();
    if let Some(i) = body.get("instructions").and_then(Value::as_str) {
        msgs.push(json!({"role": "system", "content": i}));
    }
    match body.get("input") {
        Some(Value::String(s)) => msgs.push(json!({"role": "user", "content": s})),
        Some(Value::Array(items)) => {
            // Reasoning waits for the assistant message or call it belongs to.
            let mut reasoning: Option<String> = None;
            for it in items {
                let kind = it.get("type").and_then(Value::as_str).unwrap_or("message");
                match kind {
                    "message" => {
                        let role = match it.get("role").and_then(Value::as_str).ok_or("a message item needs a role")? {
                            "developer" => "system",
                            r => r,
                        };
                        let mut m = json!({"role": role, "content": item_text(it.get("content"))?});
                        if role == "assistant" {
                            if let Some(r) = reasoning.take() {
                                m["reasoning_content"] = r.into();
                            }
                        }
                        msgs.push(m);
                    }
                    "reasoning" => {
                        let text = item_text(it.get("content")).ok().filter(|t| !t.is_empty()).map_or_else(|| item_text(it.get("summary")), Ok)?;
                        reasoning = Some(reasoning.unwrap_or_default() + &text);
                    }
                    "function_call" => {
                        let call = json!({"id": it.get("call_id"), "type": "function",
                            "function": {"name": it.get("name"), "arguments": it.get("arguments").and_then(Value::as_str).unwrap_or("{}")}});
                        // Calls in a row are one assistant turn.
                        let extend = msgs.last().is_some_and(|m| m["role"] == "assistant" && m.get("tool_calls").is_some() && m["content"] == "");
                        if extend {
                            msgs.last_mut().expect("checked")["tool_calls"].as_array_mut().expect("tool_calls is a list").push(call);
                        } else {
                            let mut m = json!({"role": "assistant", "content": "", "tool_calls": [call]});
                            if let Some(r) = reasoning.take() {
                                m["reasoning_content"] = r.into();
                            }
                            msgs.push(m);
                        }
                    }
                    "function_call_output" => {
                        let out = match it.get("output") {
                            Some(Value::String(s)) => s.clone(),
                            o => item_text(o)?,
                        };
                        msgs.push(json!({"role": "tool", "tool_call_id": it.get("call_id"), "content": out}));
                    }
                    other => return Err(format!("unsupported input item {other}")),
                }
            }
        }
        _ => return Err("input must be a string or a list of items".into()),
    }
    let mut chat = Map::new();
    chat.insert("messages".into(), msgs.into());
    if let Some(tools) = body.get("tools").and_then(Value::as_array) {
        let tools = tools
            .iter()
            .map(|t| match t.get("type").and_then(Value::as_str) {
                Some("function") => Ok(json!({"type": "function", "function": {
                    "name": t.get("name"), "description": t.get("description"), "parameters": t.get("parameters").cloned().unwrap_or_else(|| json!({"type": "object"}))}})),
                other => Err(format!("tool type {other:?} is not supported; only function tools")),
            })
            .collect::<Result<Vec<_>, _>>()?;
        chat.insert("tools".into(), tools.into());
    }
    match body.get("tool_choice") {
        None | Some(Value::Null) => {}
        Some(Value::String(c)) => {
            chat.insert("tool_choice".into(), c.as_str().into());
        }
        Some(c) => {
            let name = c.get("name").ok_or(format!("tool_choice {c} is not supported"))?;
            chat.insert("tool_choice".into(), json!({"type": "function", "function": {"name": name}}));
        }
    }
    match body.pointer("/text/format/type").and_then(Value::as_str) {
        None | Some("text") => {}
        Some("json_object") => {
            chat.insert("response_format".into(), json!({"type": "json_object"}));
        }
        Some("json_schema") => {
            let schema = body.pointer("/text/format/schema").cloned().ok_or("text.format json_schema needs schema")?;
            chat.insert("response_format".into(), json!({"type": "json_schema", "json_schema": {"name": body.pointer("/text/format/name"), "schema": schema}}));
        }
        Some(t) => return Err(format!("text.format {t} is not supported")),
    }
    if let Some(e) = body.pointer("/reasoning/effort") {
        chat.insert("reasoning_effort".into(), e.clone());
    }
    for (from, to) in [("max_output_tokens", "max_tokens"), ("temperature", "temperature"), ("top_p", "top_p"), ("parallel_tool_calls", "parallel_tool_calls"), ("chat_template_kwargs", "chat_template_kwargs"), ("seed", "seed")] {
        if let Some(v) = body.get(from).filter(|v| !v.is_null()) {
            chat.insert(to.into(), v.clone());
        }
    }
    Ok(Value::Object(chat))
}

/// Builds output items from a reply's deltas, in order: reasoning, message text, tool calls.
#[derive(Default)]
struct Items {
    rid: String,
    items: Vec<Value>,
    /// The index of the item being written, and its kind (`reasoning` or `message`).
    open: Option<(usize, &'static str)>,
    seq: u64,
    events: Vec<Event>,
}

impl Items {
    fn event(&mut self, kind: &str, mut data: Value) {
        data["type"] = kind.into();
        data["sequence_number"] = self.seq.into();
        self.seq += 1;
        self.events.push(Event::default().event(kind).data(data.to_string()));
    }

    fn close(&mut self) {
        let Some((i, kind)) = self.open.take() else { return };
        let item = &mut self.items[i];
        item["status"] = "completed".into();
        let text = item.pointer("/content/0/text").cloned().unwrap_or_default();
        let part = item["content"][0].clone();
        let id = item["id"].clone();
        let item = item.clone();
        if kind == "message" {
            self.event("response.output_text.done", json!({"item_id": id, "output_index": i, "content_index": 0, "text": text}));
        } else {
            self.event("response.reasoning_text.done", json!({"item_id": id, "output_index": i, "content_index": 0, "text": text}));
        }
        self.event("response.content_part.done", json!({"item_id": id, "output_index": i, "content_index": 0, "part": part}));
        self.event("response.output_item.done", json!({"output_index": i, "item": item}));
    }

    fn text(&mut self, kind: &'static str, t: &str) {
        if t.is_empty() {
            return;
        }
        if self.open.map(|o| o.1) != Some(kind) {
            self.close();
            let i = self.items.len();
            let (id, part, item) = if kind == "message" {
                let id = format!("msg_{}_{i}", self.rid);
                let part = json!({"type": "output_text", "text": "", "annotations": []});
                (id.clone(), part.clone(), json!({"type": "message", "id": id, "status": "in_progress", "role": "assistant", "content": [part]}))
            } else {
                let id = format!("rs_{}_{i}", self.rid);
                let part = json!({"type": "reasoning_text", "text": ""});
                (id.clone(), part.clone(), json!({"type": "reasoning", "id": id, "status": "in_progress", "summary": [], "content": [part]}))
            };
            self.items.push(item.clone());
            self.open = Some((i, kind));
            self.event("response.output_item.added", json!({"output_index": i, "item": item}));
            self.event("response.content_part.added", json!({"item_id": id, "output_index": i, "content_index": 0, "part": part}));
        }
        let (i, _) = self.open.expect("opened above");
        let id = self.items[i]["id"].clone();
        let cur = self.items[i]["content"][0]["text"].as_str().unwrap_or("").to_string() + t;
        self.items[i]["content"][0]["text"] = cur.into();
        let kind_ev = if kind == "message" { "response.output_text.delta" } else { "response.reasoning_text.delta" };
        self.event(kind_ev, json!({"item_id": id, "output_index": i, "content_index": 0, "delta": t}));
    }

    fn call(&mut self, name: &str, arguments: &str) {
        self.close();
        let i = self.items.len();
        let id = format!("fc_{}_{i}", self.rid);
        let call_id = format!("call_{}_{i}", self.rid);
        let added = json!({"type": "function_call", "id": id, "call_id": call_id, "name": name, "arguments": "", "status": "in_progress"});
        self.event("response.output_item.added", json!({"output_index": i, "item": added}));
        self.event("response.function_call_arguments.delta", json!({"item_id": id, "output_index": i, "delta": arguments}));
        self.event("response.function_call_arguments.done", json!({"item_id": id, "output_index": i, "arguments": arguments}));
        let item = json!({"type": "function_call", "id": id, "call_id": call_id, "name": name, "arguments": arguments, "status": "completed"});
        self.items.push(item.clone());
        self.event("response.output_item.done", json!({"output_index": i, "item": item}));
    }

    fn push(&mut self, deltas: &[Delta]) {
        for d in deltas {
            match d {
                Delta::Reasoning(t) => self.text("reasoning", t),
                Delta::Content(t) => self.text("message", t),
                Delta::ToolCall { name, arguments } => self.call(name, arguments),
            }
        }
    }
}

pub async fn responses(State(app): State<Shared>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if let Some(r) = refuse(&app) {
        return r;
    }
    let Some(codec) = &app.codec else { return err(StatusCode::BAD_REQUEST, "no tokenizer loaded") };
    let chat = match to_chat(&body) {
        Ok(c) => c,
        Err(e) => return err(StatusCode::BAD_REQUEST, e),
    };
    let text = match render_chat(codec, &chat) {
        Ok(t) => t,
        Err(e) => return err(StatusCode::BAD_REQUEST, e),
    };
    let prompt = match codec.encode(&text) {
        Ok(p) => p,
        Err(e) => return err(StatusCode::BAD_REQUEST, e),
    };
    if prompt.len() >= app.max_model_len {
        return err(StatusCode::BAD_REQUEST, format!("the prompt has {} tokens; this server's context is {}", prompt.len(), app.max_model_len));
    }
    let format = codec.reply_format();
    let c = match constraint(&app, &chat, format, crate::grammar::Think::of_prompt(&text)) {
        Ok(c) => c,
        Err(e) => return err(StatusCode::BAD_REQUEST, e),
    };
    let params = match sampling_params(&chat, true, app.max_model_len) {
        Ok(p) => p,
        Err(e) => return err(StatusCode::BAD_REQUEST, e),
    };
    app.transfer.fetch_prefix(&app.engine, &headers, &prompt, None).await;
    let id = app.next_id.fetch_add(1, Ordering::Relaxed);
    let n_prompt = prompt.len();
    let (tx, mut rx) = amp::unbounded_channel::<RequestOutput>();
    let hints = agent_hints(&body);
    if app.engine.add(Request { id, prompt: prompt.clone(), params, cache_salt: None, constraint: c, priority: hints.priority, osl: hints.osl }, tx).is_err() {
        return err(StatusCode::SERVICE_UNAVAILABLE, "engine stopped");
    }
    let mut choice = Choice::new(0, id, Some(Parser::new(format, &text, codec.harmony_tokens())), vec![], false);
    let rid = format!("resp_{id}");
    let mut track = Tracker::new(app.metrics.clone(), rid.clone(), crate::trace::id(&headers), crate::router::session_of(&headers), &prompt);
    let deadline = app.timeout.map(|t| tokio::time::Instant::now() + t);
    let created = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let base = json!({"id": rid, "object": "response", "created_at": created, "model": app.model, "output": [], "status": "in_progress",
        "parallel_tool_calls": chat.get("parallel_tool_calls").and_then(Value::as_bool).unwrap_or(true),
        "tool_choice": body.get("tool_choice").cloned().unwrap_or_else(|| "auto".into()), "tools": body.get("tools").cloned().unwrap_or_else(|| json!([]))});
    let finished = move |items: &Items, choice: &Choice| {
        let mut r = base.clone();
        let length = choice.finish == Some("length");
        r["status"] = if length { "incomplete" } else { "completed" }.into();
        r["incomplete_details"] = if length { json!({"reason": "max_output_tokens"}) } else { Value::Null };
        r["output"] = items.items.clone().into();
        r["usage"] = json!({"input_tokens": n_prompt, "input_tokens_details": {"cached_tokens": choice.cached},
            "output_tokens": choice.n_out, "output_tokens_details": {"reasoning_tokens": 0}, "total_tokens": n_prompt + choice.n_out});
        r
    };
    let stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let mut items = Items { rid: id.to_string(), ..Default::default() };
    // The reply, for warming the next turn.
    let mut reply = Vec::new();
    if !stream {
        let decode = |ids: &[u32], keep: bool| app.codec.as_ref().map(|c| c.decode_with(ids, keep)).unwrap_or_default();
        while choice.finish.is_none() {
            let Ok(next) = recv_until(&mut rx, deadline).await else {
                app.engine.abort(id);
                track.finish("timeout");
                return err(StatusCode::GATEWAY_TIMEOUT, "request timed out");
            };
            let Some(o) = next else { break };
            track.tokens(o.new_tokens.len(), o.num_cached_tokens);
            let p = choice.push(&o, &decode);
            items.push(&p.deltas);
            reply.extend(p.deltas);
        }
        items.close();
        track.finish(choice.finish.unwrap_or("abort"));
        if hints.speculative_prefill && choice.finish.is_some_and(|f| f != "abort") {
            warm_next_turn(&app, &chat, &reply, &rid, None);
        }
        return Json(finished(&items, &choice)).into_response();
    }
    let (etx, erx) = amp::unbounded_channel::<Event>();
    let app2 = app.clone();
    let start = finished(&items, &choice);
    tokio::spawn(async move {
        let decode = |ids: &[u32], keep: bool| app2.codec.as_ref().map(|c| c.decode_with(ids, keep)).unwrap_or_default();
        let mut created = start;
        created["status"] = "in_progress".into();
        created.as_object_mut().expect("an object").remove("usage");
        items.event("response.created", json!({"response": created}));
        items.event("response.in_progress", json!({"response": created}));
        let send = |items: &mut Items| std::mem::take(&mut items.events).into_iter().all(|e| etx.send(e).is_ok());
        send(&mut items);
        while choice.finish.is_none() {
            let Ok(next) = recv_until(&mut rx, deadline).await else {
                app2.engine.abort(id);
                track.finish("timeout");
                items.event("error", json!({"code": "timeout", "message": "request timed out"}));
                send(&mut items);
                return;
            };
            let Some(o) = next else { return };
            track.tokens(o.new_tokens.len(), o.num_cached_tokens);
            let p = choice.push(&o, &decode);
            items.push(&p.deltas);
            reply.extend(p.deltas);
            if !send(&mut items) {
                app2.engine.abort(id);
                return;
            }
        }
        items.close();
        track.finish(choice.finish.unwrap_or("abort"));
        if hints.speculative_prefill && choice.finish.is_some_and(|f| f != "abort") {
            warm_next_turn(&app2, &chat, &reply, &rid, None);
        }
        let done = finished(&items, &choice);
        let kind = if done["status"] == "incomplete" { "response.incomplete" } else { "response.completed" };
        items.event(kind, json!({"response": done}));
        send(&mut items);
    });
    Sse::new(UnboundedReceiverStream::new(erx).map(Ok::<Event, Infallible>)).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn input_items_become_chat_messages() {
        let body = json!({
            "instructions": "be brief",
            "input": [
                {"role": "user", "content": [{"type": "input_text", "text": "weather?"}]},
                {"type": "reasoning", "summary": [{"type": "summary_text", "text": "need a tool"}]},
                {"type": "function_call", "call_id": "c1", "name": "get_weather", "arguments": "{\"city\":\"Paris\"}"},
                {"type": "function_call", "call_id": "c2", "name": "get_weather", "arguments": "{\"city\":\"Rome\"}"},
                {"type": "function_call_output", "call_id": "c1", "output": "sunny"},
                {"type": "function_call_output", "call_id": "c2", "output": "rain"},
                {"type": "message", "role": "developer", "content": "answer in French"},
            ],
            "tools": [{"type": "function", "name": "get_weather", "parameters": {"type": "object"}}],
            "tool_choice": {"type": "function", "name": "get_weather"},
            "text": {"format": {"type": "json_schema", "name": "x", "schema": {"type": "object"}}},
            "max_output_tokens": 50,
            "reasoning": {"effort": "low"},
        });
        let c = to_chat(&body).unwrap();
        let roles: Vec<&str> = c["messages"].as_array().unwrap().iter().map(|m| m["role"].as_str().unwrap()).collect();
        assert_eq!(roles, ["system", "user", "assistant", "tool", "tool", "system"]);
        assert_eq!(c["messages"][2]["tool_calls"].as_array().unwrap().len(), 2);
        assert_eq!(c["messages"][2]["reasoning_content"], "need a tool");
        assert_eq!(c["tools"][0]["function"]["name"], "get_weather");
        assert_eq!(c["tool_choice"]["function"]["name"], "get_weather");
        assert_eq!(c["response_format"]["type"], "json_schema");
        assert_eq!((c["max_tokens"].as_u64(), c["reasoning_effort"].as_str()), (Some(50), Some("low")));
        assert!(to_chat(&json!({"input": "hi", "previous_response_id": "resp_1"})).is_err());
        assert!(to_chat(&json!({"input": "hi", "tools": [{"type": "web_search"}]})).is_err());
    }

    #[test]
    fn items_follow_the_reply() {
        let mut it = Items { rid: "1".into(), ..Default::default() };
        it.push(&[Delta::Reasoning("think".into()), Delta::Reasoning("ing".into()), Delta::Content("hi".into()), Delta::ToolCall { name: "f".into(), arguments: "{}".into() }]);
        it.close();
        let kinds: Vec<&str> = it.items.iter().map(|i| i["type"].as_str().unwrap()).collect();
        assert_eq!(kinds, ["reasoning", "message", "function_call"]);
        assert_eq!(it.items[0]["content"][0]["text"], "thinking");
        assert!(it.items.iter().all(|i| i["status"] == "completed"));
        let events: Vec<String> = it.events.iter().map(|e| format!("{e:?}")).collect();
        assert!(events.iter().filter(|e| e.contains("response.output_item.done")).count() == 3, "{events:?}");
    }
}
