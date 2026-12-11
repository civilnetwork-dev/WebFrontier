//! webfrontier-server: serves model weights to the browser engines (single ranges and batched
//! spans, read by the Zig data plane in parallel), hosts the UI with the cross-origin isolation
//! headers the engines need, and runs the engine core natively for the UI's "native" engine.

mod body;
mod ffi;
mod models;
mod native;
mod sys;

use body::Body;
use bytes::Bytes;
use http_body_util::BodyExt;
use hyper::{Method, Request, Response, StatusCode, header};
use hyper_util::rt::{TokioExecutor, TokioIo};
use std::convert::Infallible;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use tokio::net::{TcpSocket, TcpStream};

/// Where packages/ui/auth-server.ts listens.
const AUTH: &str = "127.0.0.1:7880";

pub struct Config {
    pub models: PathBuf,
    pub ui: PathBuf,
    pub addr: SocketAddr,
}

pub struct State {
    pub cfg: Config,
    pub models: models::Models,
    pub native: native::Native,
    pub health: serde_json::Value,
}

fn parse_args() -> Config {
    let mut cfg = Config {
        models: PathBuf::from("models"),
        ui: PathBuf::from("packages/ui/dist"),
        addr: SocketAddr::from(([127, 0, 0, 1], 7878)),
    };
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let v = args.next().unwrap_or_default();
        match a.as_str() {
            "--models" => cfg.models = PathBuf::from(v),
            "--ui" => cfg.ui = PathBuf::from(v),
            "--listen" => cfg.addr = v.parse().expect("--listen takes host:port"),
            _ => {
                eprintln!(
                    "usage: webfrontier-server [--models DIR] [--ui DIR] [--listen 127.0.0.1:7878]"
                );
                std::process::exit(2);
            }
        }
    }
    cfg
}

/// Headers every response carries: cross-origin isolation for the UI (shared-memory threads),
/// and CORS/CORP so pages on other origins can stream weights from here.
fn decorate(mut res: Response<Body>) -> Response<Body> {
    let h = res.headers_mut();
    h.insert("cross-origin-opener-policy", "same-origin".parse().unwrap());
    h.insert(
        "cross-origin-embedder-policy",
        "require-corp".parse().unwrap(),
    );
    h.insert(
        "cross-origin-resource-policy",
        "cross-origin".parse().unwrap(),
    );
    h.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, "*".parse().unwrap());
    h.insert(
        header::ACCESS_CONTROL_EXPOSE_HEADERS,
        "content-range, content-length, accept-ranges"
            .parse()
            .unwrap(),
    );
    res
}

pub fn status(code: StatusCode, msg: &str) -> Response<Body> {
    let mut r = Response::new(Body::full(Bytes::from(msg.to_owned())));
    *r.status_mut() = code;
    r.headers_mut().insert(
        header::CONTENT_TYPE,
        "text/plain; charset=utf-8".parse().unwrap(),
    );
    r
}

pub fn json(v: &impl serde::Serialize) -> Response<Body> {
    let mut r = Response::new(Body::full(Bytes::from(
        serde_json::to_vec(v).unwrap_or_default(),
    )));
    r.headers_mut()
        .insert(header::CONTENT_TYPE, "application/json".parse().unwrap());
    r
}

async fn body_bytes(
    req: Request<hyper::body::Incoming>,
    limit: usize,
) -> Result<Bytes, Response<Body>> {
    let b = http_body_util::Limited::new(req.into_body(), limit)
        .collect()
        .await
        .map_err(|_| status(StatusCode::PAYLOAD_TOO_LARGE, "request body too large"))?;
    Ok(b.to_bytes())
}

/// Forwards a Hugging Face sign-in request to the better-auth server (`pnpm auth`).
async fn forward_auth(
    req: Request<hyper::body::Incoming>,
) -> Result<Response<Body>, Box<dyn std::error::Error + Send + Sync>> {
    let stream = TcpStream::connect(AUTH).await?;
    let (mut upstream, conn) = hyper::client::conn::http1::handshake(TokioIo::new(stream)).await?;
    tokio::spawn(conn);
    let (mut head, body) = upstream.send_request(req).await?.into_parts();
    let body = http_body_util::Limited::new(body, 1 << 20)
        .collect()
        .await?
        .to_bytes();
    // These describe the connection to the auth server, not this one.
    head.headers.remove(header::CONNECTION);
    head.headers.remove(header::TRANSFER_ENCODING);
    Ok(Response::from_parts(head, Body::full(body)))
}

async fn route(state: Arc<State>, req: Request<hyper::body::Incoming>) -> Response<Body> {
    let path = req.uri().path().to_owned();
    let method = req.method().clone();
    if method == Method::OPTIONS {
        let mut r = status(StatusCode::NO_CONTENT, "");
        let h = r.headers_mut();
        h.insert(
            header::ACCESS_CONTROL_ALLOW_METHODS,
            "GET, HEAD, POST, OPTIONS".parse().unwrap(),
        );
        h.insert(
            header::ACCESS_CONTROL_ALLOW_HEADERS,
            "range, content-type".parse().unwrap(),
        );
        // Chrome's Private Network Access: public pages may reach this local server.
        h.insert(
            "access-control-allow-private-network",
            "true".parse().unwrap(),
        );
        h.insert(header::ACCESS_CONTROL_MAX_AGE, "86400".parse().unwrap());
        return r;
    }
    let segs: Vec<&str> = path.trim_start_matches('/').split('/').collect();
    match (&method, segs.as_slice()) {
        (&Method::GET, ["v1", "health"]) => json(&state.health),
        (&Method::GET, ["v1", "models"]) => {
            json(&serde_json::json!({ "models": state.models.list() }))
        }
        (&Method::GET, ["v1", "models", id] | ["v1", "models", id, ""]) => {
            match state.models.get(&models::percent_decode(id)) {
                Some(m) => json(&serde_json::json!({ "files": m.files, "batch": true })),
                None => status(StatusCode::NOT_FOUND, "no such model"),
            }
        }
        (&Method::GET | &Method::HEAD, ["v1", "models", id, "files", rest @ ..]) => {
            let name = rest.join("/");
            let name = models::percent_decode(&name);
            let download = req.uri().query().is_some_and(|q| {
                q.split('&')
                    .any(|p| p == "download=1" || p == "download=true")
            });
            state
                .models
                .serve_file(
                    &models::percent_decode(id),
                    &name,
                    req.headers().get(header::RANGE),
                    method == Method::HEAD,
                    download,
                )
                .await
        }
        (&Method::POST, ["v1", "models", id, "batch"]) => match body_bytes(req, 1 << 20).await {
            Ok(b) => {
                state
                    .models
                    .serve_batch(&models::percent_decode(id), &b)
                    .await
            }
            Err(r) => r,
        },
        (&Method::POST, ["v1", "engine", op]) => {
            let op = (*op).to_owned();
            match body_bytes(req, 64 << 20).await {
                Ok(b) => native::handle(state.clone(), &op, b).await,
                Err(r) => r,
            }
        }
        (&Method::GET, ["v1", "engine", "usage"]) => native::usage(&state).await,
        (_, ["api", "auth", ..]) => forward_auth(req)
            .await
            .unwrap_or_else(|_| status(StatusCode::BAD_GATEWAY, "sign-in server not running")),
        (&Method::GET | &Method::HEAD, _) => models::serve_static(&state.cfg.ui, &path).await,
        _ => status(StatusCode::NOT_FOUND, "not found"),
    }
}

#[tokio::main]
async fn main() {
    let cfg = parse_args();
    ffi::init();
    let health = sys::health();
    let state = Arc::new(State {
        models: models::Models::new(cfg.models.clone()),
        native: native::Native::default(),
        health,
        cfg,
    });
    // Accepted sockets inherit the send buffer: large enough that a 4 MiB frame goes out in a
    // few writes instead of dozens.
    let socket = if state.cfg.addr.is_ipv4() {
        TcpSocket::new_v4()
    } else {
        TcpSocket::new_v6()
    }
    .expect("cannot create socket");
    let _ = socket.set_send_buffer_size(4 << 20);
    socket.bind(state.cfg.addr).expect("cannot bind");
    let listener = socket.listen(1024).expect("cannot listen");
    eprintln!(
        "webfrontier-server on http://{} (models: {}, ui: {})",
        state.cfg.addr,
        state.cfg.models.display(),
        state.cfg.ui.display()
    );
    loop {
        let (stream, _) = tokio::select! {
            r = listener.accept() => match r { Ok(x) => x, Err(_) => continue },
            _ = tokio::signal::ctrl_c() => break,
        };
        let _ = stream.set_nodelay(true);
        let state = state.clone();
        tokio::spawn(async move {
            let svc = hyper::service::service_fn(move |req| {
                let state = state.clone();
                async move { Ok::<_, Infallible>(decorate(route(state, req).await)) }
            });
            let _ = hyper_util::server::conn::auto::Builder::new(TokioExecutor::new())
                .serve_connection(TokioIo::new(stream), svc)
                .await;
        });
    }
}
