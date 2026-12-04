//! `--config FILE.toml`: flags of the subcommand as TOML keys, so a deployment keeps its settings
//! in one file. Keys are flag names (`max-num-seqs` or `max_num_seqs`); `true` turns a switch on,
//! an array repeats the flag. Flags given on the command line override the file; for flags that
//! take a list, the file's values and the command line's are combined.
//!
//! ```toml
//! model = "/model"
//! device = "cuda"
//! kv-cache-gb = 80
//! ```

use std::ffi::OsString;

use anyhow::{bail, Context};

/// The process arguments with `--config FILE` replaced by the file's flags, placed right after
/// the subcommand so that later command-line flags override them.
pub fn expand(args: Vec<OsString>) -> anyhow::Result<Vec<OsString>> {
    let mut out = Vec::with_capacity(args.len());
    let mut path = None;
    let mut it = args.into_iter();
    while let Some(a) = it.next() {
        match a.to_str() {
            Some("--config") => path = Some(it.next().context("--config needs a file")?),
            Some(s) if s.starts_with("--config=") => path = Some(OsString::from(&s["--config=".len()..])),
            _ => out.push(a),
        }
    }
    let Some(path) = path else { return Ok(out) };
    let text = std::fs::read_to_string(&path).with_context(|| format!("config {}", path.to_string_lossy()))?;
    let flags = flags(&text).with_context(|| format!("config {}", path.to_string_lossy()))?;
    let at = 2.min(out.len());
    out.splice(at..at, flags.into_iter().map(OsString::from));
    Ok(out)
}

fn flags(text: &str) -> anyhow::Result<Vec<String>> {
    let table: toml::Table = toml::from_str(text)?;
    let mut out = Vec::new();
    for (k, v) in table {
        let flag = format!("--{}", k.replace('_', "-"));
        let values = match v {
            toml::Value::Array(a) => a,
            v => vec![v],
        };
        for v in values {
            match v {
                toml::Value::Boolean(true) => out.push(flag.clone()),
                toml::Value::Boolean(false) => {}
                toml::Value::String(s) => out.push(format!("{flag}={s}")),
                toml::Value::Integer(i) => out.push(format!("{flag}={i}")),
                toml::Value::Float(f) => out.push(format!("{flag}={f}")),
                other => bail!("{k}: unsupported value {other}"),
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn os(v: &[&str]) -> Vec<OsString> {
        v.iter().map(OsString::from).collect()
    }

    #[test]
    fn file_flags_go_after_the_subcommand() {
        let dir = std::env::temp_dir().join(format!("insystem-config-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("c.toml");
        std::fs::write(&f, "model = \"/m\"\nmax_num_seqs = 8\nkv-cache-gb = 1.5\nno-prefix-caching = true\nengine = [\"a\", \"b\"]\n").unwrap();
        let got = expand(os(&["insystem", "serve", "--config", f.to_str().unwrap(), "--max-num-seqs", "4"])).unwrap();
        let got: Vec<_> = got.iter().map(|s| s.to_str().unwrap()).collect();
        assert_eq!(&got[..2], ["insystem", "serve"]);
        assert_eq!(&got[got.len() - 2..], ["--max-num-seqs", "4"]);
        for want in ["--model=/m", "--max-num-seqs=8", "--kv-cache-gb=1.5", "--no-prefix-caching", "--engine=a", "--engine=b"] {
            assert!(got.contains(&want), "{want} missing from {got:?}");
        }
    }
}
