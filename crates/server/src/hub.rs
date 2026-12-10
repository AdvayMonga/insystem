//! Models named by a Hugging Face id (`org/name`): found in, or downloaded into, the Hugging
//! Face hub cache, in its own layout, so a cache another server filled is used as it is.

use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{ensure, Context};
use futures_util::StreamExt;
use serde_json::{json, Value};

/// The hub cache: `HF_HUB_CACHE`, or `hub` under `HF_HOME` (default `~/.cache/huggingface`).
fn cache_dir() -> PathBuf {
    let var = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
    var("HF_HUB_CACHE").unwrap_or_else(|| var("HF_HOME").unwrap_or_else(|| var("HOME").unwrap_or_default().join(".cache/huggingface")).join("hub"))
}

/// Files of a repository the engine reads: top-level configs, templates and weights.
fn wanted(name: &str) -> bool {
    !name.contains('/') && [".json", ".jinja", ".safetensors"].iter().any(|e| name.ends_with(e))
}

/// `files` with one set of weights: the shards an index names, else `model.safetensors`, else
/// every weight file there is.
fn one_weight_set(files: Vec<&str>) -> Vec<&str> {
    let weights = |f: &str| f.ends_with(".safetensors");
    let keep: Box<dyn Fn(&str) -> bool> = if files.contains(&"model.safetensors.index.json") {
        Box::new(|f| f.starts_with("model-"))
    } else if files.contains(&"model.safetensors") {
        Box::new(|f| f == "model.safetensors")
    } else {
        Box::new(|_| true)
    };
    files.into_iter().filter(|f| !weights(f) || keep(f)).collect()
}

/// The directory of `model`: itself if it is one, else the snapshot of that Hugging Face
/// repository at `revision`, downloading the files it lacks, its weights only if `weights`.
pub fn resolve(model: &Path, download_dir: Option<PathBuf>, revision: &str, weights: bool) -> anyhow::Result<PathBuf> {
    if model.exists() {
        return Ok(model.to_path_buf());
    }
    let id = model.to_str().filter(|s| s.split('/').count() == 2 && !s.starts_with(['.', '/'])).with_context(|| format!("model {}: not a directory or a Hugging Face `org/name`", model.display()))?;
    let repo = download_dir.unwrap_or_else(cache_dir).join(format!("models--{}", id.replace('/', "--")));
    let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build()?;
    match rt.block_on(fetch(id, &repo, revision, weights)) {
        Ok(dir) => Ok(dir),
        Err(e) => {
            // No network or no access: serve what an earlier run or another server cached.
            let cached = std::fs::read_to_string(repo.join("refs").join(revision)).ok().map(|sha| repo.join("snapshots").join(sha.trim()));
            let dir = cached.filter(|d| d.join(if weights { "config.json" } else { "tokenizer.json" }).exists()).ok_or(e).with_context(|| format!("downloading {id}"))?;
            crate::log::warn("Hugging Face not reached; serving the cached snapshot", json!({"model": id, "dir": dir}));
            Ok(dir)
        }
    }
}

async fn fetch(id: &str, repo: &Path, revision: &str, weights: bool) -> anyhow::Result<PathBuf> {
    let endpoint = std::env::var("HF_ENDPOINT").unwrap_or_else(|_| "https://huggingface.co".into());
    let token = ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"].iter().find_map(|k| std::env::var(k).ok().filter(|t| !t.is_empty()));
    let secs = std::time::Duration::from_secs;
    let client = reqwest::Client::builder().connect_timeout(secs(30)).read_timeout(secs(120)).build()?;
    let get = |url: String| {
        let r = client.get(url);
        match &token {
            Some(t) => r.bearer_auth(t),
            None => r,
        }
    };
    let info = get(format!("{endpoint}/api/models/{id}/revision/{revision}")).send().await?.error_for_status()?.bytes().await?;
    let info: Value = serde_json::from_slice(&info)?;
    let sha = info["sha"].as_str().context("no sha in the repository listing")?;
    ensure!(sha.bytes().all(|b| b.is_ascii_hexdigit()), "unexpected sha {sha}");
    let files: Vec<&str> = info["siblings"].as_array().context("no file listing")?.iter().filter_map(|s| s["rfilename"].as_str()).filter(|f| wanted(f) && (weights || !f.ends_with(".safetensors"))).collect();
    let files = one_weight_set(files);
    let dir = repo.join("snapshots").join(sha);
    std::fs::create_dir_all(&dir)?;
    let missing: Vec<&str> = files.into_iter().filter(|f| !dir.join(f).exists()).collect();
    if !missing.is_empty() {
        crate::log::info("downloading", json!({"model": id, "revision": sha, "files": missing.len(), "to": dir}));
    }
    futures_util::future::try_join_all(missing.iter().map(|f| {
        let (req, to, dir) = (get(format!("{endpoint}/{id}/resolve/{sha}/{f}")), dir.join(f), &dir);
        async move {
            // Written beside its place under this process's own name and renamed, so a file
            // that exists is whole even when engines start together on one cache.
            let part = dir.join(format!("{f}.{}.incomplete", std::process::id()));
            let mut out = std::fs::File::create(&part)?;
            let mut body = req.send().await?.error_for_status()?.bytes_stream();
            while let Some(chunk) = body.next().await {
                out.write_all(&chunk?)?;
            }
            std::fs::rename(&part, &to).with_context(|| to.display().to_string())
        }
    }))
    .await?;
    std::fs::create_dir_all(repo.join("refs"))?;
    std::fs::write(repo.join("refs").join(revision), sha)?;
    Ok(dir)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_directories_and_picks_top_level_files() {
        let d = std::env::temp_dir();
        assert_eq!(resolve(&d, None, "main", true).unwrap(), d);
        assert!(resolve(Path::new("/no/such/dir"), None, "main", true).is_err());
        assert!(wanted("model-00001-of-00003.safetensors") && wanted("chat_template.jinja") && wanted("config.json"));
        assert!(!wanted("original/model.safetensors") && !wanted("README.md"));
        let shards = ["config.json", "model.safetensors.index.json", "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"];
        assert_eq!(one_weight_set([&shards[..], &["model.fp16.safetensors"]].concat()), shards);
        assert_eq!(one_weight_set(vec!["model.safetensors", "adapter.safetensors", "config.json"]), ["model.safetensors", "config.json"]);
        assert_eq!(one_weight_set(vec!["a.safetensors", "b.safetensors"]).len(), 2);
    }
}
