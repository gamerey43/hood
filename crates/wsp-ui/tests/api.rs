use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};

use serde_json::Value;
use wsp_runtime::{BackendChoice, Engine};
use wsp_ui::WorkbenchServer;

fn server() -> (SocketAddr, wsp_ui::RunningServer) {
    let engine = Engine::kitchen(BackendChoice::cpu()).expect("engine");
    let server = WorkbenchServer::new(engine).start(0).expect("bind");
    (server.addr, server)
}

fn request(addr: SocketAddr, method: &str, path: &str, body: Option<&str>) -> (u16, Value) {
    let mut stream = TcpStream::connect(addr).expect("connect");
    let payload = body.unwrap_or("");
    let head = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{payload}",
        payload.len()
    );
    stream.write_all(head.as_bytes()).expect("write request");
    let mut response = String::new();
    stream.read_to_string(&mut response).expect("read response");
    let status = response
        .split_whitespace()
        .nth(1)
        .and_then(|value| value.parse::<u16>().ok())
        .unwrap_or(0);
    let body = response
        .split_once("\r\n\r\n")
        .map(|(_, body)| body.to_string())
        .unwrap_or_default();
    let json = serde_json::from_str(&body).unwrap_or(Value::Null);
    (status, json)
}

#[test]
fn serves_the_workbench_page_and_assets() {
    let (addr, _server) = server();
    let mut stream = TcpStream::connect(addr).expect("connect");
    stream
        .write_all(b"GET / HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
        .expect("write");
    let mut response = String::new();
    stream.read_to_string(&mut response).expect("read");
    assert!(response.starts_with("HTTP/1.1 200"), "response: {response:.80}");
    assert!(response.contains("HOOD"));
    assert!(response.contains("/app.js"));

    let (status, _) = request(addr, "GET", "/api/health", None);
    assert_eq!(status, 200);
}

#[test]
fn state_reports_the_loaded_model_and_inspector_data() {
    let (addr, _server) = server();
    let (status, body) = request(addr, "GET", "/api/state", None);
    assert_eq!(status, 200);
    let state = &body["state"];
    assert_eq!(state["model"]["name"], "kitchen-lean");
    assert_eq!(state["version"], 1);
    assert_eq!(state["backend"]["name"], "cpu");
    assert!(state["tensors"].as_array().map(|list| list.len()).unwrap_or(0) >= 10);
    assert!(state["tables"][0]["entries"].as_array().is_some());
    assert_eq!(state["plan"]["backend"], "cpu");
    assert!(!state["hooks"].as_array().unwrap().is_empty());
}

#[test]
fn tensor_endpoint_returns_bounded_values() {
    let (addr, _server) = server();
    let (status, body) = request(
        addr,
        "GET",
        "/api/tensor?module=out&tensor=w&start=0&end=8",
        None,
    );
    assert_eq!(status, 200);
    assert_eq!(body["values"].as_array().map(|list| list.len()), Some(8));
    assert_eq!(body["total"], 12 * 16);

    let (status, _) = request(
        addr,
        "GET",
        "/api/tensor?module=out&tensor=w&start=0&end=99999",
        None,
    );
    assert_eq!(status, 200);

    let (status, body) = request(addr, "GET", "/api/tensor?module=nope&tensor=x", None);
    assert_eq!(status, 400);
    assert_eq!(body["ok"], false);
}

#[test]
fn small_edit_commits_and_large_edit_is_rejected() {
    let (addr, _server) = server();
    let small = r#"{"ops":[{"op":"add_delta","addr":{"module":"out","tensor":"b","slice":{"kind":"full"},"version":0},"delta":[0.001,0.001,0.001,0.001,0.001,0.001,0.001,0.001,0.001,0.001,0.001,0.001],"scale":1.0}]}"#;
    let (status, body) = request(addr, "POST", "/api/apply", Some(small));
    assert_eq!(status, 200, "body: {body}");
    assert_eq!(body["outcome"]["committed"], true);
    assert_eq!(body["outcome"]["gate"], "drift");
    assert_eq!(body["state"]["version"], 2);

    let values = vec![4.0f32; 12];
    let delta = values
        .iter()
        .map(|value| value.to_string())
        .collect::<Vec<_>>()
        .join(",");
    let large = format!(
        r#"{{"ops":[{{"op":"set_slice","addr":{{"module":"out","tensor":"b","slice":{{"kind":"full"}},"version":0}},"values":[{delta}]}}]}}"#
    );
    let (status, body) = request(addr, "POST", "/api/apply", Some(&large));
    assert_eq!(status, 200, "body: {body}");
    assert_eq!(body["outcome"]["committed"], false);
    assert!(body["outcome"]["reason"].as_str().unwrap().contains("eval gate"));
    assert_eq!(body["state"]["version"], 2);
    assert!(!body["outcome"]["eval"]["regressions"]
        .as_array()
        .unwrap()
        .is_empty());
}

#[test]
fn inference_and_rollback_round_trip() {
    let (addr, _server) = server();
    let (status, body) = request(addr, "POST", "/api/infer", Some(r#"{"prompt":[1,2,3]}"#));
    assert_eq!(status, 200);
    let first = body["run"]["logits"].clone();
    assert_eq!(body["run"]["tokens"].as_array().map(|list| list.len()), Some(3));

    let (status, body) = request(
        addr,
        "POST",
        "/api/apply",
        Some(
            r#"{"ops":[{"op":"add_delta","addr":{"module":"cell","tensor":"decay","slice":{"kind":"full"},"version":0},"delta":[0.002,0.002,0.002,0.002,0.002,0.002,0.002,0.002,0.002,0.002,0.002,0.002,0.002,0.002,0.002,0.002],"scale":1.0}]}"#,
        ),
    );
    assert_eq!(status, 200);
    assert_eq!(body["outcome"]["committed"], true);
    let version = body["state"]["version"].as_u64().unwrap();
    assert_eq!(version, 2);

    let (status, body) = request(addr, "POST", "/api/rollback", Some("{}"));
    assert_eq!(status, 200, "body: {body}");
    assert_eq!(body["rollback"]["version"], 1);

    let (status, body) = request(addr, "POST", "/api/infer", Some(r#"{"prompt":[1,2,3]}"#));
    assert_eq!(status, 200);
    assert_eq!(body["run"]["logits"], first);
}

#[test]
fn hook_toggle_uses_the_health_gate() {
    let (addr, _server) = server();
    let (status, body) = request(
        addr,
        "POST",
        "/api/hooks",
        Some(r#"{"hook_id":"normalize-out","enabled":true}"#),
    );
    assert_eq!(status, 200, "body: {body}");
    assert_eq!(body["outcome"]["committed"], true);
    assert_eq!(body["outcome"]["gate"], "health");
    assert_eq!(body["state"]["active_hooks"], 2);
}

#[test]
fn malformed_requests_are_rejected_with_json() {
    let (addr, _server) = server();
    let (status, body) = request(addr, "POST", "/api/apply", Some("{not json"));
    assert_eq!(status, 400);
    assert_eq!(body["ok"], false);
    assert!(body["error"].as_str().unwrap().contains("invalid patch"));

    let (status, body) = request(addr, "POST", "/api/infer", Some(r#"{"prompt":[99]}"#));
    assert_eq!(status, 422);
    assert_eq!(body["ok"], false);

    let (status, body) = request(addr, "GET", "/nope", None);
    assert_eq!(status, 404);
    assert_eq!(body["ok"], false);
}

#[test]
fn checkpoint_endpoint_writes_a_recoverable_bundle() {
    let (addr, server) = server();
    let _ = server;
    let (status, body) = request(addr, "POST", "/api/checkpoint", Some("{}"));
    assert_eq!(status, 200, "body: {body}");
    let dir = body["dir"].as_str().unwrap();
    assert!(std::path::Path::new(dir).join("index.json").exists());
    assert!(std::path::Path::new(dir).join("weights.bin").exists());
    let _ = std::fs::remove_dir_all(dir);
}
