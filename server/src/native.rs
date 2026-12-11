//! The native engine API: the browser tokenizes and templates; this runs the same engine core
//! natively and streams token ids back as server-sent events.

use crate::body::Body;
use crate::ffi::{Engine, SamplerParams};
use crate::{State, json, status};
use bytes::Bytes;
use hyper::{Response, StatusCode, header};
use serde::Deserialize;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

#[derive(Default)]
pub struct Native {
    engine: Mutex<Option<Loaded>>,
    abort: AtomicBool,
}

struct Loaded {
    engine: Engine,
    max_ctx: u32,
}

#[derive(Deserialize)]
struct Load {
    model: String,
    max_ctx: Option<u64>,
    expert_cache_bytes: Option<u64>,
    dense_cache_bytes: Option<u64>,
    threads: Option<u32>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Sampling {
    temperature: f32,
    top_p: f32,
    min_p: f32,
    top_k: u32,
    repetition_penalty: f32,
    penalty_window: u32,
    seed: Option<u64>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Generate {
    tokens: Vec<u32>,
    from: usize,
    max_tokens: usize,
    stop: Vec<u32>,
    sampling: Sampling,
}

pub async fn handle(state: Arc<State>, op: &str, body: Bytes) -> Response<Body> {
    match op {
        "load" => {
            let Ok(req) = serde_json::from_slice::<Load>(&body) else {
                return status(StatusCode::BAD_REQUEST, "bad load request");
            };
            let Some(dir) = state.models.dir(&req.model) else {
                return status(StatusCode::NOT_FOUND, "no such model");
            };
            let threads = req.threads.unwrap_or_else(|| {
                std::thread::available_parallelism().map_or(1, |n| n.get() as u32)
            });
            let max_ctx = req.max_ctx.unwrap_or(8192);
            let opts = serde_json::json!({ "max_ctx": max_ctx, "expert_cache_bytes": req.expert_cache_bytes.unwrap_or(0), "dense_cache_bytes": req.dense_cache_bytes.unwrap_or(0), "threads": threads }).to_string();
            let st = state.clone();
            let res = tokio::task::spawn_blocking(move || {
                let mut slot = st
                    .native
                    .engine
                    .lock()
                    .map_err(|_| "engine lock poisoned".to_owned())?;
                *slot = None;
                let engine = Engine::load(&dir.to_string_lossy(), &opts, threads)?;
                let info = engine.info();
                *slot = Some(Loaded {
                    engine,
                    max_ctx: max_ctx as u32,
                });
                Ok::<_, String>(info)
            })
            .await;
            match res {
                Ok(Ok(info)) => {
                    let mut r = Response::new(Body::full(Bytes::from(info)));
                    r.headers_mut()
                        .insert(header::CONTENT_TYPE, "application/json".parse().unwrap());
                    r
                }
                Ok(Err(e)) => status(StatusCode::UNPROCESSABLE_ENTITY, &e),
                Err(_) => status(StatusCode::INTERNAL_SERVER_ERROR, "load panicked"),
            }
        }
        "generate" => {
            let Ok(req) = serde_json::from_slice::<Generate>(&body) else {
                return status(StatusCode::BAD_REQUEST, "bad generate request");
            };
            state.native.abort.store(false, Ordering::Release);
            let (tx, body) = Body::channel(64);
            let st = state.clone();
            tokio::task::spawn_blocking(move || {
                let send = |v: serde_json::Value| {
                    tx.blocking_send(Bytes::from(format!("data: {v}\n\n")))
                        .is_ok()
                };
                let Ok(mut guard) = st.native.engine.lock() else {
                    return;
                };
                let Some(l) = guard.as_mut() else {
                    send(serde_json::json!({ "error": "no model loaded" }));
                    return;
                };
                let s = &req.sampling;
                let p = SamplerParams {
                    temperature: s.temperature,
                    top_p: s.top_p,
                    min_p: s.min_p,
                    repetition_penalty: s.repetition_penalty,
                    top_k: s.top_k,
                    penalty_window: s.penalty_window,
                };
                if let Some(seed) = s.seed {
                    l.engine.seed(seed);
                }
                let aborted = || st.native.abort.load(Ordering::Acquire);
                let t0 = std::time::Instant::now();
                let mut pos = req.from;
                while pos < req.tokens.len() && !aborted() {
                    if let Err(e) = l.engine.forward(req.tokens[pos], pos as u32) {
                        send(serde_json::json!({ "error": e }));
                        return;
                    }
                    l.engine.accept(req.tokens[pos]);
                    pos += 1;
                }
                let prefill = t0.elapsed().as_secs_f64();
                let prefilled = pos - req.from.min(pos);
                let t1 = std::time::Instant::now();
                let mut produced = 0usize;
                let mut reason = "length";
                if pos < req.tokens.len() {
                    reason = "abort";
                } else {
                    loop {
                        if aborted() {
                            reason = "abort";
                            break;
                        }
                        let id = l.engine.sample(&p);
                        l.engine.accept(id);
                        produced += 1;
                        if !send(serde_json::json!({ "id": id })) {
                            reason = "abort";
                            break;
                        }
                        if req.stop.contains(&id) {
                            reason = "stop";
                            break;
                        }
                        if produced >= req.max_tokens {
                            break;
                        }
                        if pos as u32 >= l.max_ctx {
                            reason = "context";
                            break;
                        }
                        if let Err(e) = l.engine.forward(id, pos as u32) {
                            send(serde_json::json!({ "error": e }));
                            return;
                        }
                        pos += 1;
                    }
                }
                let decode = t1.elapsed().as_secs_f64();
                send(serde_json::json!({
                    "forwarded": pos,
                    "reason": reason,
                    "prefillPerSecond": if prefilled > 0 { prefilled as f64 / prefill } else { 0.0 },
                    "tokensPerSecond": if produced > 1 { (produced - 1) as f64 / decode } else { 0.0 },
                    "stats": l.engine.stats(),
                }));
            });
            let mut r = Response::new(body);
            r.headers_mut()
                .insert(header::CONTENT_TYPE, "text/event-stream".parse().unwrap());
            r.headers_mut()
                .insert(header::CACHE_CONTROL, "no-cache".parse().unwrap());
            r
        }
        "abort" => {
            state.native.abort.store(true, Ordering::Release);
            json(&serde_json::json!({ "ok": true }))
        }
        "reset" | "unload" => {
            let unload = op == "unload";
            let st = state.clone();
            let _ = tokio::task::spawn_blocking(move || {
                if let Ok(mut g) = st.native.engine.lock() {
                    if unload {
                        // shortcut: the engine core has no teardown yet, so an unloaded model's memory is kept until restart.
                        *g = None;
                    } else if let Some(l) = g.as_mut() {
                        l.engine.reset();
                    }
                }
            })
            .await;
            json(&serde_json::json!({ "ok": true }))
        }
        _ => status(StatusCode::NOT_FOUND, "unknown engine operation"),
    }
}

/// Expert routing counts, little-endian u32s.
pub async fn usage(state: &Arc<State>) -> Response<Body> {
    let st = state.clone();
    let data = tokio::task::spawn_blocking(move || {
        st.native
            .engine
            .lock()
            .ok()
            .and_then(|g| g.as_ref().map(|l| l.engine.usage()))
    })
    .await
    .ok()
    .flatten();
    match data {
        Some(u) => Response::new(Body::full(Bytes::from(
            u.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>(),
        ))),
        None => status(StatusCode::NOT_FOUND, "no model loaded"),
    }
}
