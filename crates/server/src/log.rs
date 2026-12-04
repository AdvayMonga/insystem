//! Log lines on stderr: `message key=value ...`, or one JSON object per line with `--log-json`.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{Map, Value};

static JSON: AtomicBool = AtomicBool::new(false);

pub fn set_json(on: bool) {
    JSON.store(on, Ordering::Relaxed);
}

/// Writes one line at `level` with `msg` and the fields of `fields` (an object, or null).
pub fn log(level: &str, msg: &str, fields: Value) {
    let fields = match fields {
        Value::Object(m) => m,
        _ => Map::new(),
    };
    if JSON.load(Ordering::Relaxed) {
        let mut o = Map::new();
        o.insert("ts".into(), SystemTime::now().duration_since(UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64()).into());
        o.insert("level".into(), level.into());
        o.insert("msg".into(), msg.into());
        o.extend(fields);
        eprintln!("{}", Value::Object(o));
    } else {
        let kv: String = fields.iter().map(|(k, v)| format!(" {k}={}", v.as_str().map_or_else(|| v.to_string(), String::from))).collect();
        let tag = if level == "info" { String::new() } else { format!("{level}: ") };
        eprintln!("{tag}{msg}{kv}");
    }
}

pub fn info(msg: &str, fields: Value) {
    log("info", msg, fields);
}

pub fn warn(msg: &str, fields: Value) {
    log("warn", msg, fields);
}

pub fn error(msg: &str, fields: Value) {
    log("error", msg, fields);
}
