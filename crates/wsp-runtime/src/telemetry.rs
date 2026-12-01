use serde::Serialize;

#[derive(Debug, Clone, Serialize, Default)]
pub struct Telemetry {
    pub step_ms: f64,
    pub total_steps: u64,
    pub last_latency_ms: f64,
    pub table_hits: usize,
    pub table_misses: usize,
    pub eval_status: String,
    pub memory_bytes: usize,
    pub active_hooks: usize,
    pub latency_history: Vec<f64>,
}

impl Telemetry {
    pub fn note_run(&mut self, step_ms: f64, latency_ms: f64, steps: u64) {
        self.step_ms = step_ms;
        self.last_latency_ms = latency_ms;
        self.total_steps = self.total_steps.saturating_add(steps);
        self.latency_history.push(latency_ms);
        if self.latency_history.len() > 32 {
            self.latency_history.remove(0);
        }
    }
}
