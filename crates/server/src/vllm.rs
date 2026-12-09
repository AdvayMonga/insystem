//! `vllm serve MODEL [vLLM flags]`: when the binary is run under the name `vllm`, its arguments
//! are rewritten to `insystem serve` ones, so a deployment's vLLM command starts unchanged.
//! Flags insystem has are mapped, flags that would change results or safety if dropped are
//! refused, and the rest are ignored with a warning.

use std::ffi::OsString;

use anyhow::{bail, ensure, Context};
use serde_json::json;

/// vLLM flags that take one value and mean the same here.
const SAME: &[&str] = &[
    "--tensor-parallel-size",
    "--max-num-seqs",
    "--gpu-memory-utilization",
    "--max-model-len",
    "--max-num-batched-tokens",
    "--download-dir",
    "--revision",
    "--chat-template",
    "--ssl-keyfile",
    "--ssl-certfile",
];

/// vLLM flags insystem has no equivalent of and must not drop silently.
const REFUSED: &[(&str, &str)] = &[
    ("--quantization", "weights are served in the precision they are stored in"),
    ("--tokenizer", "the model's own tokenizer is used"),
];

/// Tool-call formats insystem parses; it picks one from the chat template.
const TOOL_PARSERS: &[&str] = &["openai", "hermes"];

/// `args` as given, unless the program was run as `vllm`: then the `insystem serve` arguments
/// its vLLM command means.
pub fn translate(args: Vec<OsString>) -> anyhow::Result<Vec<OsString>> {
    let is_vllm = args.first().is_some_and(|a| std::path::Path::new(a).file_stem().is_some_and(|s| s == "vllm"));
    if !is_vllm {
        return Ok(args);
    }
    let strs: Vec<String> = args.iter().skip(1).map(|a| a.to_string_lossy().into_owned()).collect();
    let api_key = std::env::var("VLLM_API_KEY").ok().filter(|k| !k.is_empty());
    let (out, ignored) = serve_args(&strs, api_key)?;
    if !ignored.is_empty() {
        crate::log::warn("vLLM flags with no insystem equivalent were ignored", json!({"flags": ignored}));
    }
    Ok(out.into_iter().map(OsString::from).collect())
}

/// The insystem arguments for vLLM's `serve ...`, and the flags that were ignored.
fn serve_args(args: &[String], env_api_key: Option<String>) -> anyhow::Result<(Vec<String>, Vec<String>)> {
    ensure!(args.first().is_some_and(|a| a == "serve"), "run as `vllm`, only `vllm serve MODEL [flags]` is supported");
    // `--flag=value` and `--flag value` read the same.
    let mut args: Vec<String> = args[1..].iter().flat_map(|a| match a.split_once('=') {
        Some((f, v)) if f.starts_with("--") => vec![f.to_string(), v.to_string()],
        _ => vec![a.clone()],
    }).collect();
    // The model may also come last, after the flags.
    let leads = args.first().is_some_and(|a| !a.starts_with('-'));
    let trailing = if !leads && !args.iter().any(|a| a == "--model") { args.pop_if(|a| !a.starts_with('-')) } else { None };
    let mut it = args.into_iter().peekable();
    let mut out = vec!["insystem".to_string(), "serve".into(), "--vllm-metrics".into()];
    let (mut host, mut port) = ("0.0.0.0".to_string(), "8000".to_string());
    let (mut model, mut api_key, mut ignored) = (trailing, env_api_key, Vec::new());
    if let Some(m) = it.next_if(|a| !a.starts_with('-')) {
        model = Some(m);
    }
    while let Some(raw) = it.next() {
        let flag = match raw.as_str() {
            "-tp" => "--tensor-parallel-size".to_string(),
            "-q" => "--quantization".to_string(),
            f => f.replace('_', "-"),
        };
        let mut values = Vec::new();
        while let Some(v) = it.next_if(|a| !a.starts_with('-') || a.parse::<f64>().is_ok()) {
            values.push(v);
        }
        let one = || -> anyhow::Result<&String> {
            ensure!(values.len() == 1, "{flag} takes one value");
            Ok(&values[0])
        };
        if let Some((_, why)) = REFUSED.iter().find(|(f, _)| *f == flag) {
            bail!("{flag}: {why}");
        }
        match flag.as_str() {
            "--model" => model = Some(one()?.clone()),
            "--host" => host = one()?.clone(),
            "--port" => port = one()?.clone(),
            "--api-key" => api_key = Some(one()?.clone()),
            f if SAME.contains(&f) => out.extend([flag.clone(), one()?.clone()]),
            "--served-model-name" => {
                ensure!(!values.is_empty(), "--served-model-name takes a name");
                out.extend(values.iter().flat_map(|v| ["--served-model-name".to_string(), v.clone()]));
            }
            // Prefix caching is on unless turned off; the tool parser comes from the template.
            "--enable-prefix-caching" | "--enable-auto-tool-choice" | "--enable-lora" => {}
            // One adapter, merged into the weights: every request gets it, under its name too.
            "--lora-modules" => {
                let (name, path) = one().ok().and_then(|m| m.split_once('=')).context("--lora-modules takes one NAME=PATH: a single adapter is merged at load")?;
                out.extend(["--lora", path, "--served-model-name", name].map(String::from));
            }
            "--no-enable-prefix-caching" => out.push("--no-prefix-caching".into()),
            "--tool-call-parser" => {
                let p = one()?;
                ensure!(TOOL_PARSERS.contains(&p.as_str()), "--tool-call-parser {p}: tool calls are parsed as {TOOL_PARSERS:?} only, chosen from the chat template");
            }
            "--kv-cache-dtype" => ensure!(one()? == "auto", "--kv-cache-dtype {}: the KV cache is bf16", values[0]),
            "--dtype" => ensure!(["auto", "bfloat16"].contains(&one()?.as_str()), "--dtype {}: weights run as bf16", values[0]),
            "--speculative-config" => {
                let cfg: serde_json::Value = serde_json::from_str(one()?).context("--speculative-config")?;
                ensure!(cfg["method"] == "ngram", "--speculative-config: only the ngram method is supported");
                let k = cfg["num_speculative_tokens"].as_u64().context("--speculative-config needs num_speculative_tokens")?;
                out.extend(["--num-speculative-tokens".to_string(), k.to_string()]);
            }
            _ => ignored.push(flag),
        }
    }
    out.extend(["--model".to_string(), model.context("no model given: `vllm serve MODEL` or `--model MODEL`")?]);
    let host = if host.contains(':') { format!("[{host}]") } else { host };
    out.extend(["--addr".to_string(), format!("{host}:{port}")]);
    if let Some(k) = api_key {
        out.extend(["--api-key".to_string(), k]);
    }
    Ok((out, ignored))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(cmd: &str) -> anyhow::Result<(Vec<String>, Vec<String>)> {
        serve_args(&cmd.split(' ').map(String::from).collect::<Vec<_>>(), None)
    }

    #[test]
    fn maps_a_vllm_command() {
        let (out, ignored) = run("serve openai/gpt-oss-20b --port 9000 --max_num_seqs=32 -tp 1 --served-model-name a b --enable-prefix-caching --trust-remote-code --seed 1 --tool-call-parser openai --enable-auto-tool-choice").unwrap();
        let line = out.join(" ");
        for want in ["insystem serve --vllm-metrics", "--max-num-seqs 32", "--tensor-parallel-size 1", "--served-model-name a --served-model-name b", "--model openai/gpt-oss-20b", "--addr 0.0.0.0:9000"] {
            assert!(line.contains(want), "{want} not in {line}");
        }
        assert_eq!(ignored, ["--trust-remote-code", "--seed"]);
    }

    #[test]
    fn model_last_and_ipv6_host() {
        let line = run("serve --host :: --port 9000 --trust-remote-code org/m").unwrap().0.join(" ");
        assert!(line.contains("--model org/m") && line.contains("--addr [::]:9000"), "{line}");
        assert!(run("serve --port 9000 8001 --model m").is_err());
    }

    #[test]
    fn speculative_config_and_api_key() {
        let args = ["serve", "--model", "/m", "--speculative-config", r#"{"method": "ngram", "num_speculative_tokens": 4}"#].map(String::from);
        let line = serve_args(&args, Some("k".into())).unwrap().0.join(" ");
        assert!(line.contains("--num-speculative-tokens 4") && line.ends_with("--api-key k"), "{line}");
    }

    #[test]
    fn refuses_what_it_cannot_honor() {
        for cmd in ["serve m --lora-modules a=x b=y", "serve m -q awq", "serve m --kv-cache-dtype fp8", "serve m --tool-call-parser mistral", "serve", "chat m"] {
            assert!(run(cmd).is_err(), "{cmd}");
        }
    }
}
