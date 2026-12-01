use std::collections::HashMap;

/// Per-run state. A session holds recurrent state, table hit counters and one
/// reusable scratch buffer. There is deliberately no KV-cache allocator: models
/// that need attention state can carry it through `states` instead.
#[derive(Debug, Clone, Default)]
pub struct ExecutionSession {
    states: HashMap<String, Vec<f32>>,
    scratch: Vec<f32>,
    pub table_hits: usize,
    pub table_misses: usize,
    pub steps: usize,
}

impl ExecutionSession {
    pub fn new() -> Self {
        ExecutionSession::default()
    }

    pub fn reset(&mut self) {
        self.states.clear();
        self.scratch.clear();
        self.table_hits = 0;
        self.table_misses = 0;
        self.steps = 0;
    }

    pub fn state(&self, node: &str) -> Option<&[f32]> {
        self.states.get(node).map(|state| state.as_slice())
    }

    pub fn state_dim(&self, node: &str) -> Option<usize> {
        self.states.get(node).map(|state| state.len())
    }

    /// Returns the recurrent state for `node`, allocating zeros on first touch.
    pub fn state_mut(&mut self, node: &str, dim: usize) -> &mut Vec<f32> {
        self.states
            .entry(node.to_string())
            .or_insert_with(|| vec![0.0; dim])
    }

    pub fn set_state(&mut self, node: &str, state: Vec<f32>) {
        self.states.insert(node.to_string(), state);
    }

    pub fn state_bytes(&self) -> usize {
        self.states.values().map(|state| state.len() * 4).sum()
    }

    pub fn scratch(&mut self, len: usize) -> &mut Vec<f32> {
        self.scratch.clear();
        self.scratch.resize(len, 0.0);
        &mut self.scratch
    }

    pub fn note_table_hit(&mut self) {
        self.table_hits += 1;
    }

    pub fn note_table_miss(&mut self) {
        self.table_misses += 1;
    }

    pub fn note_step(&mut self) {
        self.steps += 1;
    }

    pub fn table_total(&self) -> usize {
        self.table_hits + self.table_misses
    }
}
