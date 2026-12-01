//! Terminal client for a running HOOD workbench.
//!
//! Every command is a thin wrapper over the loopback `/api/hub/*` routes, so a
//! person or another agent can load, inspect, chat with and save a downloaded
//! model without a browser.

use std::io::{Read, Write};
use std::time::Duration;

use serde_json::{Value, json};

const USAGE: &str = "\
hood model session commands (talks to a running `hood --headless`):

  hood models                 list installed models (* = loaded)
  hood load <id>              load a model into the local llama.cpp runner
  hood unload                 stop the runner
  hood export <id>            save a copy under the HOOD exports folder
  hood chat <prompt…>         stream a reply from the loaded model

  --port <n>                  workbench port (default 8812)";

pub fn is_command(value: &str) -> bool {
    matches!(
        value,
        "models" | "load" | "unload" | "export" | "chat" | "help"
    )
}

pub fn run(args: Vec<String>) -> Result<(), String> {
    let mut port = 8812;
    let mut rest = Vec::new();
    let mut iterator = args.into_iter();
    while let Some(argument) = iterator.next() {
        if argument == "--port" {
            port = iterator
                .next()
                .ok_or("--port needs a value")?
                .parse()
                .map_err(|_| "--port needs a number")?;
        } else {
            rest.push(argument);
        }
    }
    match rest.first().map(String::as_str).unwrap_or("help") {
        "help" => {
            println!("{USAGE}");
            Ok(())
        }
        "models" => models(port),
        "load" => load(port, rest.get(1).ok_or("load needs a model id")?),
        "unload" => unload(port),
        "export" => export(port, rest.get(1).ok_or("export needs a model id")?),
        "chat" => {
            let prompt = rest[1..].join(" ");
            if prompt.trim().is_empty() {
                return Err("chat needs a prompt".into());
            }
            chat(port, &prompt)
        }
        other => Err(format!("unknown command: {other}\n{USAGE}")),
    }
}

fn base(port: u16) -> String {
    format!("http://127.0.0.1:{port}")
}

fn request(port: u16, route: &str, body: Option<Value>) -> Result<Value, String> {
    let url = format!("{}/api/hub/{route}", base(port));
    let response = match body {
        Some(body) => ureq::post(&url)
            .timeout(Duration::from_secs(30))
            .send_json(body),
        None => ureq::get(&url).timeout(Duration::from_secs(30)).call(),
    }
    .map_err(|error| match error {
        ureq::Error::Status(_, response) => status_error(response),
        other => format!(
            "cannot reach a workbench on 127.0.0.1:{port} ({other}); start one with `hood --headless --port {port}`"
        ),
    })?;
    response
        .into_json()
        .map_err(|error| format!("unreadable response: {error}"))
}

fn status_error(response: ureq::Response) -> String {
    let status = response.status();
    let text = response.into_string().unwrap_or_default();
    let message = serde_json::from_str::<Value>(&text)
        .ok()
        .and_then(|value| value["error"].as_str().map(str::to_string))
        .unwrap_or(text);
    format!("HTTP {status}: {message}")
}

fn size(value: u64) -> String {
    if value >= 1_000_000_000 {
        format!("{:.2} GB", value as f64 / 1e9)
    } else {
        format!("{:.0} MB", value as f64 / 1e6)
    }
}

fn models(port: u16) -> Result<(), String> {
    let payload = request(port, "library", None)?;
    let models = payload["models"].as_array().cloned().unwrap_or_default();
    if models.is_empty() {
        println!("no models installed — download one from the Models panel");
        return Ok(());
    }
    for model in models {
        println!(
            "{} {}  ·  {}  ·  {}  ·  {}",
            if model["loaded"].as_bool().unwrap_or(false) {
                "*"
            } else {
                " "
            },
            model["id"].as_str().unwrap_or(""),
            model["quant"].as_str().unwrap_or(""),
            size(model["size"].as_u64().unwrap_or(0)),
            model["fit"].as_str().unwrap_or(""),
        );
    }
    Ok(())
}

fn load(port: u16, id: &str) -> Result<(), String> {
    let payload = request(port, "load", Some(json!({ "id": id })))?;
    println!(
        "loaded {} on 127.0.0.1:{}",
        id,
        payload["loaded"]["port"].as_u64().unwrap_or(0)
    );
    Ok(())
}

fn unload(port: u16) -> Result<(), String> {
    request(port, "unload", Some(json!({})))?;
    println!("unloaded");
    Ok(())
}

fn export(port: u16, id: &str) -> Result<(), String> {
    let payload = request(port, "export", Some(json!({ "id": id })))?;
    println!(
        "saved a copy to {}",
        payload["path"].as_str().unwrap_or("(unknown path)")
    );
    Ok(())
}

fn chat(port: u16, prompt: &str) -> Result<(), String> {
    let url = format!("{}/api/hub/chat/stream", base(port));
    let response = ureq::post(&url)
        .timeout(Duration::from_secs(240))
        .send_json(json!({
            "messages": [{ "role": "user", "content": prompt }],
        }))
        .map_err(|error| match error {
            ureq::Error::Status(_, response) => status_error(response),
            other => format!(
                "cannot reach a workbench on 127.0.0.1:{port} ({other}); start one with `hood --headless --port {port}`"
            ),
        })?;
    let mut reader = response.into_reader();
    let mut pending = String::new();
    let mut buffer = [0u8; 2048];
    let mut printed = false;
    loop {
        let read = reader
            .read(&mut buffer)
            .map_err(|error| format!("the reply stream stopped: {error}"))?;
        if read == 0 {
            break;
        }
        pending.push_str(&String::from_utf8_lossy(&buffer[..read]));
        while let Some(index) = pending.find('\n') {
            let line: String = pending.drain(..=index).collect();
            stream_line(line.trim(), &mut printed)?;
        }
    }
    if printed {
        println!();
    } else {
        println!("(empty reply)");
    }
    Ok(())
}

fn stream_line(line: &str, printed: &mut bool) -> Result<(), String> {
    let Some(data) = line.strip_prefix("data: ") else {
        return Ok(());
    };
    let data = data.trim();
    if data.is_empty() || data == "[DONE]" {
        return Ok(());
    }
    let chunk: Value =
        serde_json::from_str(data).map_err(|error| format!("bad stream chunk: {error}"))?;
    if let Some(error) = chunk["error"].as_str() {
        return Err(error.to_string());
    }
    if let Some(text) = chunk["choices"][0]["delta"]["content"].as_str() {
        if !text.is_empty() {
            print!("{text}");
            std::io::stdout().flush().ok();
            *printed = true;
        }
    }
    Ok(())
}
