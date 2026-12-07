//! The model library: one folder per model under the models root. Files are served by name
//! from the folder's listing only (no path from a request reaches the file system), as single
//! byte ranges or as batches of spans streamed back to back.

use crate::body::Body;
use crate::{ffi, status};
use bytes::Bytes;
use hyper::header::{self, HeaderValue};
use hyper::{Response, StatusCode};
use serde::Serialize;
use std::collections::HashMap;
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[derive(Serialize, Clone)]
pub struct FileMeta {
    pub name: String,
    pub size: u64,
}

#[derive(Serialize, Clone)]
pub struct Model {
    pub id: String,
    pub files: Vec<FileMeta>,
    /// An oracle test model (tools/oracle writes expect.json beside it): random weights.
    #[serde(rename = "testFixture")]
    pub test_fixture: bool,
}

pub struct Models {
    root: PathBuf,
    handles: Mutex<HashMap<PathBuf, u32>>,
    /// Recent folder listings: engines send a batch per layer, and walking the folder for each
    /// one would cost more than the read.
    listings: Mutex<HashMap<String, Listing>>,
}

/// When a folder was walked, and the model found there (None: no model).
type Listing = (Instant, Option<Arc<Model>>);

/// How long a folder listing is trusted before it is walked again.
const LISTING_TTL: Duration = Duration::from_secs(2);

/// Files a model needs (the SDK's `isModelFile`).
fn is_model_file(name: &str) -> bool {
    let base = name.rsplit('/').next().unwrap_or(name);
    base.ends_with(".safetensors")
        || base.ends_with(".gguf")
        || base == "chat_template.jinja"
        || matches!(
            base,
            "config.json"
                | "generation_config.json"
                | "tokenizer.json"
                | "tokenizer_config.json"
                | "special_tokens_map.json"
                | "model.safetensors.index.json"
                | "preprocessor_config.json"
        )
}

fn walk(dir: &Path, prefix: &str, out: &mut Vec<FileMeta>) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for e in rd.flatten() {
        let name = format!("{prefix}{}", e.file_name().to_string_lossy());
        match e.file_type() {
            Ok(t) if t.is_dir() => walk(&e.path(), &format!("{name}/"), out),
            Ok(t) if t.is_file() && is_model_file(&name) => out.push(FileMeta {
                size: e.metadata().map(|m| m.len()).unwrap_or(0),
                name,
            }),
            _ => {}
        }
    }
}

/// Largest read per HTTP frame: bounds read-ahead memory per stream.
const CHUNK: u64 = 4 << 20;
/// The first frame is small so it leaves at once; later frames grow to `CHUNK`.
const FIRST_CHUNK: u64 = 256 << 10;

/// Read buffers recycled across frames, so steady streaming does not fault in fresh pages.
static BUFFERS: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());

/// A frame's bytes; the buffer goes back to `BUFFERS` once hyper has written it.
struct Pooled(Vec<u8>);

impl AsRef<[u8]> for Pooled {
    fn as_ref(&self) -> &[u8] {
        &self.0
    }
}

impl Drop for Pooled {
    fn drop(&mut self) {
        let buf = std::mem::take(&mut self.0);
        if let Ok(mut pool) = BUFFERS.lock()
            && pool.len() < 16
        {
            pool.push(buf);
        }
    }
}

impl Models {
    pub fn new(root: PathBuf) -> Models {
        Models {
            root,
            handles: Mutex::new(HashMap::new()),
            listings: Mutex::new(HashMap::new()),
        }
    }

    pub fn list(&self) -> Vec<Model> {
        let mut out = Vec::new();
        if let Ok(rd) = std::fs::read_dir(&self.root) {
            for e in rd
                .flatten()
                .filter(|e| e.file_type().is_ok_and(|t| t.is_dir()))
            {
                if let Some(m) = self.get(&e.file_name().to_string_lossy()) {
                    out.push((*m).clone());
                }
            }
        }
        out.sort_by(|a, b| a.id.cmp(&b.id));
        out
    }

    pub fn get(&self, id: &str) -> Option<Arc<Model>> {
        if id.is_empty() || id.contains(['/', '\\']) || id == "." || id == ".." {
            return None;
        }
        if let Some((at, m)) = self.listings.lock().ok()?.get(id)
            && at.elapsed() < LISTING_TTL
        {
            return m.clone();
        }
        let mut files = Vec::new();
        walk(&self.root.join(id), "", &mut files);
        files.sort_by(|a, b| a.name.cmp(&b.name));
        let m = (!files.is_empty()).then(|| {
            Arc::new(Model {
                id: id.to_owned(),
                files,
                test_fixture: self.root.join(id).join("expect.json").is_file(),
            })
        });
        self.listings
            .lock()
            .ok()?
            .insert(id.to_owned(), (Instant::now(), m.clone()));
        m
    }

    pub fn dir(&self, id: &str) -> Option<PathBuf> {
        self.get(id).map(|_| self.root.join(id))
    }

    fn handle(&self, path: PathBuf) -> Option<u32> {
        let mut map = self.handles.lock().ok()?;
        if let Some(&h) = map.get(&path) {
            return Some(h);
        }
        let h = ffi::open(path.to_str()?)?;
        map.insert(path, h);
        Some(h)
    }

    /// Stream `(handle, offset, len)` spans in order, reading ahead two frames on the blocking pool.
    fn stream(spans: Vec<(u32, u64, u64)>) -> Body {
        let (tx, body) = Body::channel(2);
        tokio::task::spawn_blocking(move || {
            let send = |batch: &[(u32, u64, u64)]| {
                if tx.is_closed() {
                    return false;
                }
                let mut buf = BUFFERS
                    .lock()
                    .ok()
                    .and_then(|mut p| p.pop())
                    .unwrap_or_default();
                ffi::read_into(batch, &mut buf)
                    && tx.blocking_send(Bytes::from_owner(Pooled(buf))).is_ok()
            };
            let mut batch: Vec<(u32, u64, u64)> = Vec::new();
            let mut size = 0;
            let mut limit = FIRST_CHUNK;
            for (h, off, len) in spans {
                let mut at = 0;
                while at < len {
                    let n = (len - at).min(limit - size);
                    batch.push((h, off + at, n));
                    size += n;
                    at += n;
                    if size == limit {
                        if !send(&batch) {
                            return;
                        }
                        batch.clear();
                        size = 0;
                        limit = (limit * 4).min(CHUNK);
                    }
                }
            }
            if !batch.is_empty() {
                send(&batch);
            }
        });
        body
    }

    pub async fn serve_file(
        &self,
        id: &str,
        name: &str,
        range: Option<&HeaderValue>,
        head: bool,
        download: bool,
    ) -> Response<Body> {
        let Some(m) = self.get(id) else {
            return status(StatusCode::NOT_FOUND, "no such model");
        };
        let Some(f) = m.files.iter().find(|f| f.name == name) else {
            return status(StatusCode::NOT_FOUND, "no such file");
        };
        let Some(h) = self.handle(self.root.join(id).join(name)) else {
            return status(StatusCode::INTERNAL_SERVER_ERROR, "cannot open file");
        };
        let (start, end, partial) = match range
            .and_then(|r| r.to_str().ok())
            .map(|r| parse_range(r, f.size))
        {
            None => (0, f.size, false),
            Some(Some((a, b))) => (a, b, true),
            Some(None) => {
                let mut r = status(StatusCode::RANGE_NOT_SATISFIABLE, "bad range");
                r.headers_mut().insert(
                    header::CONTENT_RANGE,
                    format!("bytes */{}", f.size).parse().unwrap(),
                );
                return r;
            }
        };
        let len = end - start;
        let mut res = Response::new(if head || len == 0 {
            Body::full(Bytes::new())
        } else {
            Self::stream(vec![(h, start, len)])
        });
        let hd = res.headers_mut();
        hd.insert(header::CONTENT_LENGTH, len.into());
        hd.insert(header::ACCEPT_RANGES, "bytes".parse().unwrap());
        hd.insert(
            header::CONTENT_TYPE,
            "application/octet-stream".parse().unwrap(),
        );
        if download {
            let base = name.rsplit('/').next().unwrap_or(name).replace('"', "");
            hd.insert(
                header::CONTENT_DISPOSITION,
                format!("attachment; filename=\"{base}\"").parse().unwrap(),
            );
        }
        if partial {
            hd.insert(
                header::CONTENT_RANGE,
                format!("bytes {start}-{}/{}", end - 1, f.size)
                    .parse()
                    .unwrap(),
            );
            *res.status_mut() = StatusCode::PARTIAL_CONTENT;
        }
        res
    }

    /// Body: little-endian u64 triples (file index, offset, length). Reply: the spans' bytes.
    pub async fn serve_batch(&self, id: &str, body: &[u8]) -> Response<Body> {
        let Some(m) = self.get(id) else {
            return status(StatusCode::NOT_FOUND, "no such model");
        };
        if !body.len().is_multiple_of(24) {
            return status(StatusCode::BAD_REQUEST, "batch body must be u64 triples");
        }
        let mut spans = Vec::with_capacity(body.len() / 24);
        let mut total = 0u64;
        for t in body.as_chunks::<24>().0 {
            let u = |i: usize| u64::from_le_bytes(t[i * 8..i * 8 + 8].try_into().unwrap());
            let (file, off, len) = (u(0), u(1), u(2));
            let Some(f) = usize::try_from(file).ok().and_then(|i| m.files.get(i)) else {
                return status(StatusCode::BAD_REQUEST, "bad file index");
            };
            if off.checked_add(len).is_none_or(|e| e > f.size) {
                return status(StatusCode::BAD_REQUEST, "span past end of file");
            }
            let Some(h) = self.handle(self.root.join(id).join(&f.name)) else {
                return status(StatusCode::INTERNAL_SERVER_ERROR, "cannot open file");
            };
            spans.push((h, off, len));
            total += len;
        }
        let mut res = Response::new(Self::stream(spans));
        res.headers_mut()
            .insert(header::CONTENT_LENGTH, total.into());
        res.headers_mut().insert(
            header::CONTENT_TYPE,
            "application/octet-stream".parse().unwrap(),
        );
        res
    }
}

/// `bytes=a-b`, `bytes=a-` or `bytes=-n` against a file of `size` bytes: [start, end).
pub fn parse_range(r: &str, size: u64) -> Option<(u64, u64)> {
    let spec = r.strip_prefix("bytes=")?.split(',').next()?.trim();
    let (a, b) = spec.split_once('-')?;
    let (start, end) = if a.is_empty() {
        let n: u64 = b.parse().ok()?;
        (size.saturating_sub(n), size)
    } else {
        let s: u64 = a.parse().ok()?;
        let e = if b.is_empty() {
            size
        } else {
            b.parse::<u64>().ok()?.saturating_add(1).min(size)
        };
        (s, e)
    };
    (start < end).then_some((start, end))
}

pub fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%'
            && i + 2 < b.len()
            && let Ok(v) =
                u8::from_str_radix(std::str::from_utf8(&b[i + 1..i + 3]).unwrap_or("zz"), 16)
        {
            out.push(v);
            i += 3;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// The UI: files under `root`, with `index.html` for client-side routes.
pub async fn serve_static(root: &Path, path: &str) -> Response<Body> {
    let rel = percent_decode(path.trim_start_matches('/'));
    // Only plain relative components: no `..`, roots, drive prefixes or backslash tricks.
    if rel.contains('\\')
        || !Path::new(&rel)
            .components()
            .all(|c| matches!(c, Component::Normal(_)))
    {
        return status(StatusCode::BAD_REQUEST, "bad path");
    }
    let mut file = root.join(if rel.is_empty() { "index.html" } else { &rel });
    if !file.is_file() {
        file = root.join("index.html");
    }
    let Ok(bytes) = tokio::task::spawn_blocking(move || std::fs::read(&file).map(|b| (b, file)))
        .await
        .unwrap_or_else(|e| Err(std::io::Error::other(e)))
    else {
        return status(StatusCode::NOT_FOUND, "UI not built: run `pnpm build`");
    };
    let (data, file) = bytes;
    let ext = file.extension().and_then(|e| e.to_str()).unwrap_or("");
    let ty = match ext {
        "html" => "text/html; charset=utf-8",
        "js" | "mjs" => "text/javascript",
        "css" => "text/css",
        "wasm" => "application/wasm",
        "json" | "map" => "application/json",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "woff2" => "font/woff2",
        "ico" => "image/x-icon",
        _ => "application/octet-stream",
    };
    let mut res = Response::new(Body::full(Bytes::from(data)));
    res.headers_mut()
        .insert(header::CONTENT_TYPE, ty.parse().unwrap());
    let cache = if file.ends_with("index.html") {
        "no-cache"
    } else {
        "public, max-age=3600"
    };
    res.headers_mut()
        .insert(header::CACHE_CONTROL, cache.parse().unwrap());
    res
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges() {
        assert_eq!(parse_range("bytes=0-99", 1000), Some((0, 100)));
        assert_eq!(parse_range("bytes=900-", 1000), Some((900, 1000)));
        assert_eq!(parse_range("bytes=-10", 1000), Some((990, 1000)));
        assert_eq!(parse_range("bytes=990-5000", 1000), Some((990, 1000)));
        assert_eq!(parse_range("bytes=1000-", 1000), None);
        assert_eq!(parse_range("items=0-1", 1000), None);
    }

    #[test]
    fn ids_cannot_escape_the_root() {
        let m = Models::new(PathBuf::from("."));
        assert!(m.get("..").is_none());
        assert!(m.get("a/b").is_none());
        assert!(m.get("a\\b").is_none());
    }

    #[test]
    fn decode() {
        assert_eq!(percent_decode("a%20b%2Fc"), "a b/c");
        assert_eq!(percent_decode("100%"), "100%");
    }
}
