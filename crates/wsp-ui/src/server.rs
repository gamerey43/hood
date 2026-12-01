use std::io::{ErrorKind, Read};
use std::net::SocketAddr;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use serde::Deserialize;
use serde_json::json;
use tiny_http::{Header, Method, Request, Response, Server, StatusCode};
use wsp_core::PatchOp;
use wsp_runtime::Engine;

use crate::assets;
use crate::hub::Hub;

/// One engine behind a loopback-only HTTP surface. No auth because nothing
/// leaves the machine; bind 127.0.0.1 only.
pub struct WorkbenchServer {
    engine: Arc<Mutex<Engine>>,
    hub: Arc<Hub>,
    demo_latency_ms: u64,
}

pub struct RunningServer {
    pub addr: SocketAddr,
    handle: JoinHandle<()>,
}

impl RunningServer {
    pub fn wait(self) {
        let _ = self.handle.join();
    }
}

impl WorkbenchServer {
    pub fn new(engine: Engine) -> Self {
        WorkbenchServer {
            engine: Arc::new(Mutex::new(engine)),
            hub: Arc::new(Hub::new()),
            demo_latency_ms: 0,
        }
    }

    pub fn with_demo_latency(mut self, milliseconds: u64) -> Self {
        self.demo_latency_ms = milliseconds;
        self
    }

    pub fn engine(&self) -> Arc<Mutex<Engine>> {
        self.engine.clone()
    }

    pub fn start(self, port: u16) -> Result<RunningServer, String> {
        let server = Server::http(("127.0.0.1", port)).map_err(|error| error.to_string())?;
        let addr = match server.server_addr() {
            tiny_http::ListenAddr::IP(addr) => addr,
            _ => return Err("the workbench binds TCP loopback only".to_string()),
        };
        let app = Arc::new(self);
        let handle = thread::Builder::new()
            .name("hood-workbench".to_string())
            .spawn(move || {
                for request in server.incoming_requests() {
                    let app = Arc::clone(&app);
                    // Network calls (hub search, chat) must not block the UI.
                    let spawned = thread::Builder::new()
                        .name("hood-request".to_string())
                        .spawn(move || {
                            if let Err(error) = app.handle(request) {
                                eprintln!("hood workbench: {error}");
                            }
                        });
                    if let Err(error) = spawned {
                        eprintln!("hood workbench: cannot serve request: {error}");
                    }
                }
            })
            .map_err(|error| error.to_string())?;
        Ok(RunningServer { addr, handle })
    }

    fn lock(&self) -> MutexGuard<'_, Engine> {
        match self.engine.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    fn handle(&self, mut request: Request) -> Result<(), String> {
        let method = request.method().clone();
        let url = request.url().to_string();
        let mut body = Vec::new();
        let _ = request.as_reader().read_to_end(&mut body);

        let (path, query) = match url.split_once('?') {
            Some((path, query)) => (path.to_string(), query.to_string()),
            None => (url.clone(), String::new()),
        };

        match (method, path.as_str()) {
            (Method::Get, "/") | (Method::Get, "/index.html") => respond(
                request,
                200,
                "text/html; charset=utf-8",
                assets::INDEX.as_bytes().to_vec(),
            ),
            (Method::Get, "/styles.css") => respond(
                request,
                200,
                "text/css; charset=utf-8",
                assets::STYLES.as_bytes().to_vec(),
            ),
            (Method::Get, "/app.js") => respond(
                request,
                200,
                "text/javascript; charset=utf-8",
                assets::APP.as_bytes().to_vec(),
            ),
            (Method::Get, "/favicon.svg") => respond(
                request,
                200,
                "image/svg+xml",
                assets::FAVICON.as_bytes().to_vec(),
            ),
            (Method::Get, "/api/health") => {
                let engine = self.lock();
                respond_json(
                    request,
                    200,
                    &json!({"ok": true, "version": engine.version()}),
                )
            }
            (Method::Get, "/api/state") => {
                let engine = self.lock();
                respond_json(request, 200, &json!({"ok": true, "state": engine.state()}))
            }
            (Method::Get, "/api/tensor") => self.read_tensor(request, &query),
            (Method::Post, "/api/apply") => self.apply(request, &body),
            (Method::Post, "/api/rollback") => {
                self.throttle();
                let mut engine = self.lock();
                match engine.undo() {
                    Ok(outcome) => respond_json(
                        request,
                        200,
                        &json!({"ok": true, "rollback": outcome, "state": engine.state()}),
                    ),
                    Err(error) => respond_error(request, 409, &error.to_string()),
                }
            }
            (Method::Post, "/api/hooks") => self.toggle_hook(request, &body),
            (Method::Post, "/api/infer") => self.infer(request, &body),
            (Method::Post, "/api/checkpoint") => {
                let engine = self.lock();
                match engine.save_checkpoint() {
                    Ok(dir) => respond_json(
                        request,
                        200,
                        &json!({"ok": true, "dir": dir.display().to_string(), "state": engine.state()}),
                    ),
                    Err(error) => respond_error(request, 500, &error.to_string()),
                }
            }
            (Method::Get, "/api/hub/system") => respond_json(request, 200, &self.hub.system()),
            (Method::Get, "/api/hub/search") => {
                let query_text = parse_query(&query).get("q").cloned().unwrap_or_default();
                match self.hub.search(&query_text) {
                    Ok(payload) => respond_json(request, 200, &payload),
                    Err(error) => respond_error(request, 502, &error),
                }
            }
            (Method::Get, "/api/hub/files") => {
                let repo = parse_query(&query).get("repo").cloned().unwrap_or_default();
                match self.hub.files(&repo) {
                    Ok(payload) => respond_json(request, 200, &payload),
                    Err(error) => respond_error(request, 502, &error),
                }
            }
            (Method::Post, "/api/hub/download") => {
                let value = match json_body(&body) {
                    Ok(value) => value,
                    Err(error) => return respond_error(request, 400, &error),
                };
                match self.hub.download(
                    value["repo"].as_str().unwrap_or_default(),
                    value["file"].as_str().unwrap_or_default(),
                ) {
                    Ok(payload) => respond_json(request, 200, &payload),
                    Err(error) => respond_error(request, 400, &error),
                }
            }
            (Method::Get, "/api/hub/jobs") => respond_json(request, 200, &self.hub.jobs()),
            (Method::Post, "/api/hub/cancel") => {
                let value = match json_body(&body) {
                    Ok(value) => value,
                    Err(error) => return respond_error(request, 400, &error),
                };
                let payload = self.hub.cancel(value["id"].as_str().unwrap_or_default());
                respond_json(request, 200, &payload)
            }
            (Method::Get, "/api/hub/library") => respond_json(
                request,
                200,
                &json!({"ok": true, "models": self.hub.library()}),
            ),
            (Method::Post, "/api/hub/remove") => {
                let value = match json_body(&body) {
                    Ok(value) => value,
                    Err(error) => return respond_error(request, 400, &error),
                };
                match self.hub.remove(value["id"].as_str().unwrap_or_default()) {
                    Ok(payload) => respond_json(request, 200, &payload),
                    Err(error) => respond_error(request, 400, &error),
                }
            }
            (Method::Post, "/api/hub/export") => {
                let value = match json_body(&body) {
                    Ok(value) => value,
                    Err(error) => return respond_error(request, 400, &error),
                };
                match self.hub.export(value["id"].as_str().unwrap_or_default()) {
                    Ok(payload) => respond_json(request, 200, &payload),
                    Err(error) => respond_error(request, 400, &error),
                }
            }
            (Method::Post, "/api/hub/load") => {
                let value = match json_body(&body) {
                    Ok(value) => value,
                    Err(error) => return respond_error(request, 400, &error),
                };
                match self.hub.load(value["id"].as_str().unwrap_or_default()) {
                    Ok(payload) => respond_json(
                        request,
                        200,
                        &json!({
                            "ok": true,
                            "loaded": payload["loaded"],
                            "models": self.hub.library(),
                        }),
                    ),
                    Err(error) => respond_error(request, 422, &error),
                }
            }
            (Method::Post, "/api/hub/unload") => {
                self.hub.unload();
                respond_json(
                    request,
                    200,
                    &json!({"ok": true, "loaded": null, "models": self.hub.library()}),
                )
            }
            (Method::Post, "/api/hub/chat/stream") => {
                let value = match json_body(&body) {
                    Ok(value) => value,
                    Err(error) => return respond_error(request, 400, &error),
                };
                self.chat_stream(request, &value["messages"].clone())
            }
            (Method::Post, "/api/hub/chat/stop") => {
                let stopped = self.hub.stop_chat();
                respond_json(request, 200, &json!({ "ok": true, "stopped": stopped }))
            }
            (Method::Post, "/api/hub/engine/install") => match self.hub.install_engine() {
                Ok(payload) => respond_json(request, 200, &payload),
                Err(error) => respond_error(request, 502, &error),
            },
            _ => respond_error(request, 404, "no such route"),
        }
    }

    /// Relays llama.cpp's server-sent events with chunked transfer encoding so
    /// the browser can paint each token instead of waiting for the whole reply.
    fn chat_stream(&self, request: Request, messages: &serde_json::Value) -> Result<(), String> {
        let (upstream, cancel) = match self.hub.chat_stream(messages) {
            Ok(response) => response,
            Err(error) => return respond_error(request, 422, &error),
        };
        let (sender, receiver) = std::sync::mpsc::channel::<Vec<u8>>();
        let hub = Arc::clone(&self.hub);
        let relay_cancel = Arc::clone(&cancel);
        let relay = thread::Builder::new()
            .name("hood-chat-stream".to_string())
            .spawn(move || {
                let mut reader = upstream.into_reader();
                let mut buffer = [0u8; 2048];
                let started = Instant::now();
                loop {
                    // Stop is set by /api/hub/chat/stop or by dropping the
                    // browser connection. Dropping the upstream reader closes
                    // llama.cpp's socket.
                    if relay_cancel.load(Ordering::Relaxed) {
                        break;
                    }
                    if started.elapsed() > Duration::from_secs(240) {
                        if !relay_cancel.load(Ordering::Relaxed) {
                            let _ = sender.send(
                                b"data: {\"error\":\"the local reply took too long\"}\n\n"[..]
                                    .to_vec(),
                            );
                        }
                        break;
                    }
                    match reader.read(&mut buffer) {
                        Ok(0) => break,
                        Ok(count) => {
                            if relay_cancel.load(Ordering::Relaxed) {
                                break;
                            }
                            if sender.send(buffer[..count].to_vec()).is_err() {
                                break;
                            }
                        }
                        // The 250 ms read timeout is also the stop checkpoint.
                        // No token yet is not an error.
                        Err(error)
                            if matches!(
                                error.kind(),
                                ErrorKind::WouldBlock | ErrorKind::TimedOut
                            ) =>
                        {
                            continue;
                        }
                        Err(_) => {
                            if !relay_cancel.load(Ordering::Relaxed) {
                                let _ = sender.send(
                                    b"data: {\"error\":\"the local stream was interrupted\"}\n\n"[..]
                                        .to_vec(),
                                );
                            }
                            break;
                        }
                    }
                }
                hub.finish_chat(&relay_cancel);
            });
        if let Err(error) = relay {
            self.hub.finish_chat(&cancel);
            return Err(format!("cannot relay the stream: {error}"));
        }
        let content_type = Header::from_bytes(
            &b"Content-Type"[..],
            &b"text/event-stream; charset=utf-8"[..],
        )
        .map_err(|_| "cannot build content-type header".to_string())?;
        let cache = Header::from_bytes(&b"Cache-Control"[..], &b"no-store"[..])
            .map_err(|_| "cannot build cache header".to_string())?;
        let response = Response::new(
            StatusCode(200),
            vec![content_type, cache],
            ChannelReader::new(receiver),
            None,
            None,
        );
        request.respond(response).map_err(|error| error.to_string())
    }

    fn throttle(&self) {
        if self.demo_latency_ms > 0 {
            thread::sleep(Duration::from_millis(self.demo_latency_ms));
        }
    }

    fn read_tensor(&self, request: Request, query: &str) -> Result<(), String> {
        let params = parse_query(query);
        let module = params.get("module").cloned().unwrap_or_default();
        let tensor = params.get("tensor").cloned().unwrap_or_default();
        let start = params
            .get("start")
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(0);
        let engine = self.lock();
        let end = params
            .get("end")
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or_else(|| {
                engine
                    .tensor_values(&module, &tensor, 0, 0)
                    .map(|_| 0)
                    .unwrap_or(0)
            });
        let total = engine
            .store()
            .tensor(&module, &tensor)
            .map(|entry| entry.numel())
            .unwrap_or(0);
        let end = if end == 0 {
            total.min(4096)
        } else {
            end.min(total)
        };
        match engine.tensor_values(&module, &tensor, start.min(end), end) {
            Ok(values) => {
                let stats = engine.tensor_stats(&module, &tensor).ok();
                respond_json(
                    request,
                    200,
                    &json!({
                        "ok": true,
                        "module": module,
                        "tensor": tensor,
                        "start": start,
                        "total": total,
                        "values": values,
                        "stats": stats,
                    }),
                )
            }
            Err(error) => respond_error(request, 400, &error.to_string()),
        }
    }

    fn apply(&self, request: Request, body: &[u8]) -> Result<(), String> {
        #[derive(Deserialize)]
        struct ApplyBody {
            ops: Vec<PatchOp>,
        }
        self.throttle();
        let parsed: ApplyBody = match serde_json::from_slice(body) {
            Ok(parsed) => parsed,
            Err(error) => {
                return respond_error(request, 400, &format!("invalid patch payload: {error}"));
            }
        };
        let mut engine = self.lock();
        match engine.apply(parsed.ops) {
            Ok(outcome) => respond_json(
                request,
                200,
                &json!({"ok": true, "outcome": outcome, "state": engine.state()}),
            ),
            Err(error) => respond_error(request, 422, &error.to_string()),
        }
    }

    fn toggle_hook(&self, request: Request, body: &[u8]) -> Result<(), String> {
        #[derive(Deserialize)]
        struct HookBody {
            hook_id: String,
            enabled: bool,
        }
        self.throttle();
        let parsed: HookBody = match serde_json::from_slice(body) {
            Ok(parsed) => parsed,
            Err(error) => {
                return respond_error(request, 400, &format!("invalid hook payload: {error}"));
            }
        };
        let mut engine = self.lock();
        match engine.toggle_hook(&parsed.hook_id, parsed.enabled) {
            Ok(outcome) => respond_json(
                request,
                200,
                &json!({"ok": true, "outcome": outcome, "state": engine.state()}),
            ),
            Err(error) => respond_error(request, 422, &error.to_string()),
        }
    }

    fn infer(&self, request: Request, body: &[u8]) -> Result<(), String> {
        #[derive(Deserialize)]
        struct InferBody {
            prompt: Vec<usize>,
        }
        self.throttle();
        let parsed: InferBody = match serde_json::from_slice(body) {
            Ok(parsed) => parsed,
            Err(error) => {
                return respond_error(request, 400, &format!("invalid inference payload: {error}"));
            }
        };
        let mut engine = self.lock();
        match engine.infer(&parsed.prompt) {
            Ok(run) => respond_json(
                request,
                200,
                &json!({"ok": true, "run": run, "state": engine.state()}),
            ),
            Err(error) => respond_error(request, 422, &error.to_string()),
        }
    }
}

fn json_body(body: &[u8]) -> Result<serde_json::Value, String> {
    serde_json::from_slice(body).map_err(|error| format!("invalid JSON body: {error}"))
}

fn parse_query(query: &str) -> std::collections::HashMap<String, String> {
    let mut params = std::collections::HashMap::new();
    for pair in query.split('&') {
        if let Some((key, value)) = pair.split_once('=') {
            params.insert(percent_decode(key), percent_decode(value));
        }
    }
    params
}

fn percent_decode(value: &str) -> String {
    let bytes = value.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        match bytes[index] {
            b'%' if index + 2 < bytes.len() => {
                let hex = &value[index + 1..index + 3];
                match u8::from_str_radix(hex, 16) {
                    Ok(byte) => {
                        out.push(byte);
                        index += 3;
                    }
                    Err(_) => {
                        out.push(bytes[index]);
                        index += 1;
                    }
                }
            }
            b'+' => {
                out.push(b' ');
                index += 1;
            }
            byte => {
                out.push(byte);
                index += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn respond(request: Request, status: u16, content_type: &str, body: Vec<u8>) -> Result<(), String> {
    let header = Header::from_bytes(&b"Content-Type"[..], content_type.as_bytes())
        .map_err(|_| "cannot build content-type header".to_string())?;
    let cache = Header::from_bytes(&b"Cache-Control"[..], &b"no-store"[..])
        .map_err(|_| "cannot build cache header".to_string())?;
    request
        .respond(
            Response::from_data(body)
                .with_status_code(StatusCode(status))
                .with_header(header)
                .with_header(cache),
        )
        .map_err(|error| error.to_string())
}

fn respond_json<T: serde::Serialize>(
    request: Request,
    status: u16,
    value: &T,
) -> Result<(), String> {
    let body = serde_json::to_vec(value).map_err(|error| error.to_string())?;
    respond(request, status, "application/json; charset=utf-8", body)
}

/// Blocking reader over a channel: tiny_http pulls whatever the relay thread
/// has forwarded and writes it out immediately as a chunk.
struct ChannelReader {
    receiver: std::sync::mpsc::Receiver<Vec<u8>>,
    buffer: Vec<u8>,
    offset: usize,
}

impl ChannelReader {
    fn new(receiver: std::sync::mpsc::Receiver<Vec<u8>>) -> Self {
        ChannelReader {
            receiver,
            buffer: Vec::new(),
            offset: 0,
        }
    }
}

impl std::io::Read for ChannelReader {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        while self.offset >= self.buffer.len() {
            match self.receiver.recv() {
                Ok(chunk) if chunk.is_empty() => return Ok(0),
                Ok(chunk) => {
                    self.buffer = chunk;
                    self.offset = 0;
                }
                Err(_) => return Ok(0),
            }
        }
        let take = out.len().min(self.buffer.len() - self.offset);
        out[..take].copy_from_slice(&self.buffer[self.offset..self.offset + take]);
        self.offset += take;
        Ok(take)
    }
}

fn respond_error(request: Request, status: u16, message: &str) -> Result<(), String> {
    let body = serde_json::to_vec(&json!({"ok": false, "error": message}))
        .map_err(|error| error.to_string())?;
    respond(request, status, "application/json; charset=utf-8", body)
}
