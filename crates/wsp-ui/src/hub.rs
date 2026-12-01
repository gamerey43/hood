//! Local model hub: Hugging Face browse, hardware fit, downloads and GGUF runtime.
//!
//! Everything here is UI-layer plumbing. The core engine stays offline; this
//! module talks to Hugging Face, writes into the app's data folder and drives a
//! pinned llama.cpp `llama-server` over loopback.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant, UNIX_EPOCH};

use serde_json::{Value, json};

const USER_AGENT: &str = "HOOD/0.1 (local weight workbench)";
const HF: &str = "https://huggingface.co";
const ENGINE_BUILD: &str = "b12900";
const ENGINE_URL: &str = "https://github.com/ggml-org/llama.cpp/releases/download/b12900/llama-b12900-bin-macos-arm64.tar.gz";

pub struct Hub {
    root: PathBuf,
    models_dir: PathBuf,
    engine_dir: PathBuf,
    jobs: Mutex<HashMap<String, Job>>,
    runtime: Mutex<Option<Runtime>>,
    chat_cancel: Mutex<Option<Arc<AtomicBool>>>,
    installing: Mutex<InstallState>,
    ram_bytes: u64,
    cores: usize,
}

struct Job {
    repo: String,
    file: String,
    total: u64,
    received: u64,
    state: String,
    error: Option<String>,
    cancel: Arc<AtomicBool>,
}

struct Runtime {
    child: Child,
    port: u16,
    model_id: String,
}

impl Drop for Runtime {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[derive(Default)]
struct InstallState {
    installing: bool,
}

impl Hub {
    pub fn new() -> Self {
        let root = std::env::var_os("HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("."))
            .join("Library/Application Support/HOOD");
        let models_dir = root.join("models");
        let engine_dir = root.join("engine");
        let _ = fs::create_dir_all(&models_dir);
        let _ = fs::create_dir_all(&engine_dir);
        let ram_bytes = command_line("sysctl", &["-n", "hw.memsize"])
            .and_then(|text| text.trim().parse::<u64>().ok())
            .unwrap_or(8 * 1024 * 1024 * 1024);
        Hub {
            root,
            models_dir,
            engine_dir,
            jobs: Mutex::new(HashMap::new()),
            runtime: Mutex::new(None),
            chat_cancel: Mutex::new(None),
            installing: Mutex::new(InstallState::default()),
            ram_bytes,
            cores: std::thread::available_parallelism()
                .map(|value| value.get())
                .unwrap_or(8),
        }
    }

    fn jobs_lock(&self) -> MutexGuard<'_, HashMap<String, Job>> {
        self.jobs
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    fn runtime_lock(&self) -> MutexGuard<'_, Option<Runtime>> {
        self.runtime
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    fn chat_cancel_lock(&self) -> MutexGuard<'_, Option<Arc<AtomicBool>>> {
        self.chat_cancel
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    fn engine_binary(&self) -> Option<PathBuf> {
        let binary = self
            .engine_dir
            .join(format!("llama-{ENGINE_BUILD}"))
            .join("llama-server");
        binary.is_file().then_some(binary)
    }

    pub fn system(&self) -> Value {
        let engine = self.engine_binary();
        json!({
            "ok": true,
            "system": {
                "ram_bytes": self.ram_bytes,
                "free_disk_bytes": free_disk_bytes(),
                "cores": self.cores,
            },
            "engine": {
                "installed": engine.is_some(),
                "build": ENGINE_BUILD,
            },
            "loaded": self.loaded_view(),
        })
    }

    fn loaded_view(&self) -> Value {
        match self.runtime_lock().as_ref() {
            Some(runtime) => json!({
                "id": runtime.model_id,
                "port": runtime.port,
            }),
            None => Value::Null,
        }
    }

    /* ------------------------------------------------------------- hugging face */

    pub fn search(&self, query: &str) -> Result<Value, String> {
        let base = if query.trim().is_empty() {
            format!("{HF}/api/models?filter=gguf&sort=downloads&direction=-1&limit=24")
        } else {
            format!(
                "{HF}/api/models?search={}&filter=gguf&sort=downloads&direction=-1&limit=24",
                encode(query.trim())
            )
        };
        let data = get_json(&base)?;
        let results: Vec<Value> = data
            .as_array()
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .filter(|model| {
                let pipeline = model["pipeline_tag"].as_str().unwrap_or("");
                // Text models only: the runner is an LLM server, not an audio pipeline.
                !(pipeline.contains("audio")
                    || pipeline.contains("speech")
                    || pipeline.contains("text-to-image")
                    || pipeline.contains("image-to-image"))
            })
            .map(|model| {
                json!({
                    "id": model["id"],
                    "downloads": model["downloads"].as_u64().unwrap_or(0),
                })
            })
            .collect();
        Ok(json!({ "ok": true, "results": results }))
    }

    pub fn files(&self, repo: &str) -> Result<Value, String> {
        if !repo.contains('/') || repo.contains("..") {
            return Err(
                "expected a Hugging Face repo id like Qwen/Qwen2.5-0.5B-Instruct-GGUF".into(),
            );
        }
        let data = get_json(&format!("{HF}/api/models/{repo}?blobs=true"))?;
        let gated = !data["gated"].is_null() && data["gated"] != json!(false);
        let candidates: Vec<(String, u64)> = data["siblings"]
            .as_array()
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .filter_map(|sibling| {
                let name = sibling["rfilename"].as_str()?.to_string();
                let lower = name.to_ascii_lowercase();
                if !lower.ends_with(".gguf")
                    || name.contains('/')
                    || name.contains("..")
                    || ["-of-", "mmproj", "mtp", "lora", "adapter", "patch", "embed"]
                        .iter()
                        .any(|needle| lower.contains(needle))
                {
                    return None;
                }
                let size = sibling["size"].as_u64().unwrap_or(0);
                // Weights only: tokenizer stubs, projectors and shard pieces are not runnable here.
                if size < 50_000_000 {
                    return None;
                }
                Some((name, size))
            })
            .collect();
        let mut files: Vec<Value> = candidates
            .into_iter()
            .map(|(name, size)| {
                json!({
                    "id": format!("{}/{}", repo.replace('/', "__"), name),
                    "quant": quant_label(&name),
                    "fit": self.fit(size),
                    "name": name,
                    "size": size,
                    "downloaded": self.model_path(repo, &name).is_file(),
                })
            })
            .collect();
        files.sort_by_key(|file| file["size"].as_u64().unwrap_or(0));
        if let Some(index) = recommended_index(&files) {
            files[index]["recommended"] = json!(true);
        }
        Ok(json!({
            "ok": true,
            "repo": {
                "id": data["id"],
                "downloads": data["downloads"].as_u64().unwrap_or(0),
                "gated": gated,
            },
            "files": files,
        }))
    }

    pub fn download(self: &Arc<Self>, repo: &str, file: &str) -> Result<Value, String> {
        if !repo.contains('/') || repo.contains("..") {
            return Err("invalid repo id".into());
        }
        if !file.ends_with(".gguf") || file.contains('/') || file.contains("..") {
            return Err("invalid GGUF file name".into());
        }
        let id = job_id(repo, file);
        if let Some(job) = self.jobs_lock().get(&id) {
            return Ok(job_view(job));
        }
        let target = self.model_path(repo, file);
        if target.is_file() {
            let total = fs::metadata(&target).map(|meta| meta.len()).unwrap_or(0);
            return Ok(json!({
                "ok": true,
                "job": { "id": id, "repo": repo, "file": file, "total": total, "received": total, "state": "done" }
            }));
        }
        self.jobs_lock().retain(|_, job| job.state == "running");
        let cancel = Arc::new(AtomicBool::new(false));
        let job = Job {
            repo: repo.to_string(),
            file: file.to_string(),
            total: 0,
            received: 0,
            state: "running".into(),
            error: None,
            cancel: Arc::clone(&cancel),
        };
        let view = job_view(&job);
        self.jobs_lock().insert(id.clone(), job);
        let hub = Arc::clone(self);
        let repo = repo.to_string();
        let file = file.to_string();
        thread::Builder::new()
            .name("hood-download".into())
            .spawn(move || hub.run_download(id, repo, file, cancel))
            .map_err(|error| error.to_string())?;
        Ok(json!({ "ok": true, "job": view }))
    }

    fn run_download(
        self: Arc<Self>,
        id: String,
        repo: String,
        file: String,
        cancel: Arc<AtomicBool>,
    ) {
        let target = self.model_path(&repo, &file);
        let part = target.with_extension("gguf.part");
        let result = (|| -> Result<u64, String> {
            if let Some(parent) = target.parent() {
                fs::create_dir_all(parent).map_err(|error| error.to_string())?;
            }
            let url = format!("{HF}/{repo}/resolve/main/{}", encode_path(&file));
            let response = ureq::get(&url)
                .set("User-Agent", USER_AGENT)
                .call()
                .map_err(|error| format!("download failed: {error}"))?;
            let expected = response
                .header("Content-Length")
                .and_then(|value| value.parse::<u64>().ok())
                .unwrap_or(0);
            if expected > 0 {
                self.update_job(&id, |job| job.total = expected);
            }
            let mut reader = response.into_reader();
            let mut out = File::create(&part).map_err(|error| error.to_string())?;
            let mut buffer = vec![0u8; 128 * 1024];
            let mut received: u64 = 0;
            loop {
                if cancel.load(Ordering::Relaxed) {
                    let _ = fs::remove_file(&part);
                    return Err("cancelled".into());
                }
                let read = reader
                    .read(&mut buffer)
                    .map_err(|error| error.to_string())?;
                if read == 0 {
                    break;
                }
                out.write_all(&buffer[..read])
                    .map_err(|error| error.to_string())?;
                received += read as u64;
                self.update_job(&id, |job| job.received = received);
            }
            out.flush().map_err(|error| error.to_string())?;
            drop(out);
            write_sidecar(&target, &repo, &file)?;
            fs::rename(&part, &target).map_err(|error| error.to_string())?;
            Ok(received)
        })();

        match result {
            Ok(_) => {
                self.jobs_lock().remove(&id);
            }
            Err(error) if error == "cancelled" => {
                self.jobs_lock().remove(&id);
            }
            Err(error) => self.update_job(&id, |job| {
                job.state = "error".into();
                job.error = Some(error);
            }),
        }
    }

    fn update_job(&self, id: &str, change: impl FnOnce(&mut Job)) {
        if let Some(job) = self.jobs_lock().get_mut(id) {
            change(job);
        }
    }

    pub fn jobs(&self) -> Value {
        let jobs: Vec<Value> = self.jobs_lock().values().map(job_view).collect();
        json!({ "ok": true, "jobs": jobs })
    }

    pub fn cancel(&self, id: &str) -> Value {
        if let Some(job) = self.jobs_lock().get(id) {
            job.cancel.store(true, Ordering::Relaxed);
        }
        json!({ "ok": true })
    }

    /* ------------------------------------------------------------------ library */

    pub fn library(&self) -> Vec<Value> {
        let mut models = Vec::new();
        collect_gguf(&self.models_dir, &mut models);
        let loaded = self
            .runtime_lock()
            .as_ref()
            .map(|runtime| runtime.model_id.clone());
        let mut entries: Vec<(u64, Value)> = models
            .into_iter()
            .filter_map(|path| {
                let relative = path.strip_prefix(&self.models_dir).ok()?;
                let id = relative.to_string_lossy().replace('\\', "/");
                let meta = fs::metadata(&path).ok()?;
                let sidecar = read_sidecar(&path);
                let file = path.file_name()?.to_string_lossy().to_string();
                let repo = sidecar
                    .as_ref()
                    .and_then(|value| value["repo"].as_str())
                    .map(str::to_string)
                    .unwrap_or_else(|| {
                        relative
                            .parent()
                            .map(|parent| parent.to_string_lossy().replace("__", "/"))
                            .unwrap_or_default()
                    });
                let modified = meta
                    .modified()
                    .ok()
                    .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
                    .map(|duration| duration.as_secs())
                    .unwrap_or(0);
                Some((
                    modified,
                    json!({
                        "id": id,
                        "repo": repo,
                        "file": file,
                        "name": file.trim_end_matches(".gguf").to_string(),
                        "size": meta.len(),
                        "quant": quant_label(&file),
                        "fit": self.fit(meta.len()),
                        "loaded": loaded.as_deref() == Some(id.as_str()),
                    }),
                ))
            })
            .collect();
        entries.sort_by_key(|(modified, _)| *modified);
        entries.reverse();
        entries.into_iter().map(|(_, entry)| entry).collect()
    }

    pub fn remove(&self, id: &str) -> Result<Value, String> {
        let path = self.resolve_model(id)?;
        if self
            .runtime_lock()
            .as_ref()
            .map(|runtime| runtime.model_id == id)
            .unwrap_or(false)
        {
            return Err("unload the model before deleting it".into());
        }
        fs::remove_file(&path).map_err(|error| error.to_string())?;
        let sidecar = PathBuf::from(format!("{}.json", path.display()));
        let _ = fs::remove_file(sidecar);
        Ok(json!({ "ok": true, "library": self.library() }))
    }

    /// Writes a copy of a downloaded model under `exports/`, mirroring its
    /// library path, and returns where it landed.
    pub fn export(&self, id: &str) -> Result<Value, String> {
        let source = self.resolve_model(id)?;
        let relative = source
            .strip_prefix(&self.models_dir)
            .map_err(|_| "model is outside the library".to_string())?;
        let target = self.root.join("exports").join(relative);
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent).map_err(|error| error.to_string())?;
        }
        fs::copy(&source, &target).map_err(|error| format!("cannot save a copy: {error}"))?;
        let size = fs::metadata(&target).map(|meta| meta.len()).unwrap_or(0);
        Ok(json!({
            "ok": true,
            "path": target.display().to_string(),
            "size": size,
        }))
    }

    fn resolve_model(&self, id: &str) -> Result<PathBuf, String> {
        if id.contains("..") || id.starts_with('/') {
            return Err("invalid model id".into());
        }
        let path = self.models_dir.join(id);
        if !path.is_file() {
            return Err("model file not found".into());
        }
        Ok(path)
    }

    fn model_path(&self, repo: &str, file: &str) -> PathBuf {
        self.models_dir.join(repo.replace('/', "__")).join(file)
    }

    /* ------------------------------------------------------------------ runtime */

    pub fn load(&self, id: &str) -> Result<Value, String> {
        let path = self.resolve_model(id)?;
        if self
            .runtime_lock()
            .as_ref()
            .map(|runtime| runtime.model_id == id)
            .unwrap_or(false)
        {
            return Ok(json!({
                "ok": true,
                "loaded": { "id": id, "port": self.runtime_lock().as_ref().map(|r| r.port) }
            }));
        }
        self.unload();
        let binary = self.engine_binary().ok_or_else(|| {
            "the llama.cpp runner is not installed yet — install it from the Models panel"
                .to_string()
        })?;
        let port = free_port()?;
        let log_path = self.root.join("llama-server.log");
        let log = File::create(&log_path).map_err(|error| error.to_string())?;
        let stderr = log.try_clone().map_err(|error| error.to_string())?;
        let mut child = Command::new(&binary)
            .arg("-m")
            .arg(&path)
            .arg("--host")
            .arg("127.0.0.1")
            .arg("--port")
            .arg(port.to_string())
            .arg("-c")
            .arg("4096")
            .arg("-ngl")
            .arg("99")
            .arg("--no-webui")
            .stdout(Stdio::from(log))
            .stderr(Stdio::from(stderr))
            .spawn()
            .map_err(|error| format!("cannot start llama-server: {error}"))?;
        if let Err(error) = wait_ready(&mut child, port, &log_path) {
            let _ = child.kill();
            let _ = child.wait();
            return Err(error);
        }
        *self.runtime_lock() = Some(Runtime {
            child,
            port,
            model_id: id.to_string(),
        });
        Ok(json!({
            "ok": true,
            "loaded": { "id": id, "port": port },
        }))
    }

    pub fn unload(&self) {
        self.stop_chat();
        let mut guard = self.runtime_lock();
        if let Some(runtime) = guard.take() {
            drop(runtime);
        }
    }

    /// Opens a streaming completion and takes the single active chat slot.
    /// The returned flag is set by `stop_chat`; the relay watches it so a
    /// stopped reply stops reading (and closes llama.cpp's connection).
    pub fn chat_stream(
        &self,
        messages: &Value,
    ) -> Result<(ureq::Response, Arc<AtomicBool>), String> {
        let port = self
            .runtime_lock()
            .as_ref()
            .map(|runtime| runtime.port)
            .ok_or_else(|| "no model is loaded".to_string())?;
        let cancel = self.begin_chat();
        let body = json!({
            "messages": messages,
            "max_tokens": 512,
            "temperature": 0.7,
            "stream": true,
        });
        // A short per-read timeout keeps prompt prefill interruptible: the relay
        // wakes up regularly to check the stop flag instead of blocking until
        // llama.cpp writes its first token.
        let agent = ureq::AgentBuilder::new()
            .timeout_read(Duration::from_millis(250))
            .build();
        let started = Instant::now();
        loop {
            if cancel.load(Ordering::Relaxed) {
                self.finish_chat(&cancel);
                return Err("stopped".to_string());
            }
            match agent
                .post(&format!("http://127.0.0.1:{port}/v1/chat/completions"))
                .set("User-Agent", USER_AGENT)
                .send_json(body.clone())
            {
                Ok(response) => return Ok((response, cancel)),
                // The previous slot can still be unwinding after a stop. Its
                // headers may take longer than one 250 ms read to arrive; retry
                // rather than surface a transport timeout to the next turn.
                Err(ureq::Error::Transport(transport))
                    if is_read_timeout(&transport)
                        && started.elapsed() < Duration::from_secs(30) =>
                {
                    thread::sleep(Duration::from_millis(200));
                }
                Err(error) => {
                    self.finish_chat(&cancel);
                    return Err(format!("inference failed: {error}"));
                }
            }
        }
    }

    fn begin_chat(&self) -> Arc<AtomicBool> {
        let cancel = Arc::new(AtomicBool::new(false));
        let mut slot = self.chat_cancel_lock();
        if let Some(previous) = slot.as_ref() {
            previous.store(true, Ordering::Relaxed);
        }
        *slot = Some(Arc::clone(&cancel));
        cancel
    }

    /// Asks the active reply to stop. The relay drops llama.cpp's response (and
    /// with it the HTTP connection) on its next chunk, which ends generation.
    pub fn stop_chat(&self) -> bool {
        let slot = self.chat_cancel_lock();
        let Some(cancel) = slot.as_ref() else {
            return false;
        };
        cancel.store(true, Ordering::Relaxed);
        true
    }

    /// Releases the chat slot, but only if a newer reply has not taken it.
    pub fn finish_chat(&self, cancel: &Arc<AtomicBool>) {
        let mut slot = self.chat_cancel_lock();
        if slot.as_ref().is_some_and(|current| Arc::ptr_eq(current, cancel)) {
            *slot = None;
        }
    }

    pub fn install_engine(&self) -> Result<Value, String> {
        if self.engine_binary().is_some() {
            return Ok(self.system());
        }
        {
            let mut state = self
                .installing
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            if state.installing {
                return Err("the runner is already installing".into());
            }
            state.installing = true;
        }
        let result = (|| -> Result<(), String> {
            let tarball = self.engine_dir.join("engine.tar.gz");
            let response = ureq::get(ENGINE_URL)
                .set("User-Agent", USER_AGENT)
                .call()
                .map_err(|error| format!("runner download failed: {error}"))?;
            let mut reader = response.into_reader();
            let mut out = File::create(&tarball).map_err(|error| error.to_string())?;
            std::io::copy(&mut reader, &mut out).map_err(|error| error.to_string())?;
            out.flush().map_err(|error| error.to_string())?;
            drop(out);
            let status = Command::new("tar")
                .arg("-xzf")
                .arg(&tarball)
                .arg("-C")
                .arg(&self.engine_dir)
                .status()
                .map_err(|error| format!("cannot extract the runner: {error}"))?;
            let _ = fs::remove_file(&tarball);
            if !status.success() {
                return Err("the runner archive did not extract".into());
            }
            if self.engine_binary().is_none() {
                return Err("the runner archive did not contain llama-server".into());
            }
            Ok(())
        })();
        self.installing
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .installing = false;
        result?;
        Ok(self.system())
    }

    fn fit(&self, size: u64) -> &'static str {
        let headroom = (self.ram_bytes as f64 * 0.70) - size as f64;
        if headroom >= 1_500_000_000.0 {
            "fits"
        } else if headroom >= 400_000_000.0 {
            "tight"
        } else {
            "too-big"
        }
    }
}

fn job_id(repo: &str, file: &str) -> String {
    format!("{repo}::{file}")
}

fn job_view(job: &Job) -> Value {
    json!({
        "id": job_id(&job.repo, &job.file),
        "repo": job.repo,
        "file": job.file,
        "total": job.total,
        "received": job.received,
        "state": job.state,
        "error": job.error,
    })
}

fn quant_label(name: &str) -> String {
    let lower = name.to_ascii_lowercase();
    for (needle, label) in [
        ("q2_k", "Q2_K"),
        ("q3_k_s", "Q3_K_S"),
        ("q3_k_m", "Q3_K_M"),
        ("q3_k_l", "Q3_K_L"),
        ("q4_k_s", "Q4_K_S"),
        ("q4_k_m", "Q4_K_M"),
        ("q4_0", "Q4_0"),
        ("q4_1", "Q4_1"),
        ("q5_k_s", "Q5_K_S"),
        ("q5_k_m", "Q5_K_M"),
        ("q5_0", "Q5_0"),
        ("q5_1", "Q5_1"),
        ("q6_k", "Q6_K"),
        ("q8_0", "Q8_0"),
        ("iq4_xs", "IQ4_XS"),
        ("iq3_m", "IQ3_M"),
        ("iq2_m", "IQ2_M"),
    ] {
        if lower.contains(needle) {
            return label.to_string();
        }
    }
    if lower.contains("fp16") || lower.contains("f16") {
        return "F16".into();
    }
    if lower.contains("bf16") {
        return "BF16".into();
    }
    "GGUF".into()
}

fn recommended_index(files: &[Value]) -> Option<usize> {
    if files.is_empty() {
        return None;
    }
    files
        .iter()
        .position(|file| file["quant"] == "Q4_K_M")
        .or_else(|| files.iter().position(|file| file["fit"] == "fits"))
        .or(Some(0))
}

fn collect_gguf(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_gguf(&path, out);
        } else if path
            .extension()
            .map(|ext| ext.to_string_lossy() == "gguf")
            .unwrap_or(false)
        {
            out.push(path);
        }
    }
}

fn read_sidecar(path: &Path) -> Option<Value> {
    let sidecar = PathBuf::from(format!("{}.json", path.display()));
    let text = fs::read_to_string(sidecar).ok()?;
    serde_json::from_str(&text).ok()
}

fn write_sidecar(target: &Path, repo: &str, file: &str) -> Result<(), String> {
    let sidecar = PathBuf::from(format!("{}.json", target.display()));
    let payload = json!({ "repo": repo, "file": file });
    fs::write(
        sidecar,
        serde_json::to_vec_pretty(&payload).map_err(|error| error.to_string())?,
    )
    .map_err(|error| error.to_string())
}

fn free_port() -> Result<u16, String> {
    let listener = TcpListener::bind(("127.0.0.1", 0))
        .map_err(|error| format!("cannot reserve a loopback port: {error}"))?;
    let port = listener
        .local_addr()
        .map_err(|error| error.to_string())?
        .port();
    drop(listener);
    Ok(port)
}

fn wait_ready(child: &mut Child, port: u16, log_path: &Path) -> Result<(), String> {
    let started = Instant::now();
    let agent = ureq::AgentBuilder::new()
        .timeout(Duration::from_secs(2))
        .build();
    loop {
        if let Some(status) = child.try_wait().map_err(|error| error.to_string())? {
            return Err(format!(
                "llama-server exited with {status}{}",
                log_tail(log_path)
            ));
        }
        if started.elapsed() > Duration::from_secs(180) {
            return Err(format!(
                "llama-server did not become ready in 180s{}",
                log_tail(log_path)
            ));
        }
        match agent.get(&format!("http://127.0.0.1:{port}/health")).call() {
            Ok(response) if response.status() == 200 => return Ok(()),
            _ => thread::sleep(Duration::from_millis(250)),
        }
    }
}

fn log_tail(path: &Path) -> String {
    let Ok(text) = fs::read_to_string(path) else {
        return String::new();
    };
    let tail: Vec<&str> = text.lines().rev().take(4).collect();
    if tail.is_empty() {
        String::new()
    } else {
        format!(
            ": {}",
            tail.into_iter().rev().collect::<Vec<_>>().join(" | ")
        )
    }
}

fn is_read_timeout(transport: &ureq::Transport) -> bool {
    let mut source = std::error::Error::source(transport);
    while let Some(error) = source {
        if let Some(io) = error.downcast_ref::<std::io::Error>() {
            if matches!(
                io.kind(),
                std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock
            ) {
                return true;
            }
        }
        source = error.source();
    }
    transport.to_string().contains("timed out reading response")
}

fn get_json(url: &str) -> Result<Value, String> {
    let response = ureq::get(url)
        .set("User-Agent", USER_AGENT)
        .timeout(Duration::from_secs(25))
        .call()
        .map_err(|error| match error {
            ureq::Error::Status(code, _) if code == 401 || code == 403 => {
                "Hugging Face refused this model (it is gated); accept its licence on the site first".to_string()
            }
            ureq::Error::Status(code, _) if code == 404 => "Hugging Face has no such model".to_string(),
            other => format!("Hugging Face request failed: {other}"),
        })?;
    response
        .into_json::<Value>()
        .map_err(|error| format!("unreadable Hugging Face response: {error}"))
}

fn encode(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for byte in value.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(byte as char)
            }
            b' ' => out.push_str("%20"),
            other => out.push_str(&format!("%{other:02X}")),
        }
    }
    out
}

fn encode_path(path: &str) -> String {
    path.split('/').map(encode).collect::<Vec<_>>().join("/")
}

fn command_line(binary: &str, args: &[&str]) -> Option<String> {
    let output = Command::new(binary).args(args).output().ok()?;
    if !output.status.success() {
        return None;
    }
    String::from_utf8(output.stdout).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stopping_an_idle_chat_is_a_no_op() {
        let hub = Hub::new();
        assert!(!hub.stop_chat());
    }

    #[test]
    fn stopping_a_chat_flags_its_stream_and_clears_the_slot() {
        let hub = Hub::new();
        let cancel = hub.begin_chat();
        assert!(hub.stop_chat());
        assert!(cancel.load(Ordering::Relaxed));
        hub.finish_chat(&cancel);
        assert!(!hub.stop_chat());
    }

    #[test]
    fn a_newer_chat_survives_the_previous_relays_finish() {
        let hub = Hub::new();
        let first = hub.begin_chat();
        let second = hub.begin_chat();
        assert!(first.load(Ordering::Relaxed), "starting a reply stops the old one");
        hub.finish_chat(&first);
        assert!(hub.stop_chat(), "the newer chat still owns the slot");
        assert!(second.load(Ordering::Relaxed));
        hub.finish_chat(&second);
        assert!(!hub.stop_chat());
    }
}

fn free_disk_bytes() -> u64 {
    let Ok(output) = Command::new("df").arg("-k").arg("/").output() else {
        return 0;
    };
    let text = String::from_utf8_lossy(&output.stdout);
    text.lines()
        .nth(1)
        .and_then(|line| line.split_whitespace().nth(3))
        .and_then(|value| value.parse::<u64>().ok())
        .map(|kb| kb * 1024)
        .unwrap_or(0)
}
