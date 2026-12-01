use serde::{Deserialize, Serialize};

use crate::error::EngineError;

pub const DEFAULT_TOLERANCE: f32 = 0.02;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProbeSpec {
    pub id: String,
    pub prompt: Vec<usize>,
    #[serde(default = "default_tolerance")]
    pub tolerance: f32,
}

fn default_tolerance() -> f32 {
    DEFAULT_TOLERANCE
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProbeOutput {
    pub tokens: Vec<usize>,
    pub logits: Vec<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProbeReport {
    pub id: String,
    pub prompt: Vec<usize>,
    pub baseline_tokens: Vec<usize>,
    pub candidate_tokens: Vec<usize>,
    pub max_delta: f32,
    pub tolerance: f32,
    pub passed: bool,
    pub note: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalReport {
    pub passed: bool,
    pub score: f64,
    pub regressions: Vec<String>,
    pub latency_ms: f64,
    pub total: usize,
    pub failed: usize,
    pub probes: Vec<ProbeReport>,
}

#[derive(Debug, Clone)]
pub struct ProbeRun {
    pub report: EvalReport,
    pub outputs: Vec<ProbeOutput>,
}

/// Tensor edits must not move the probes beyond tolerance. Table entries and
/// hook toggles are *intentional* behaviour changes, so the gate verifies health
/// (finite logits, real tokens) and records the drift instead of rejecting the
/// change the user asked for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvalMode {
    Drift,
    Health,
}

impl EvalMode {
    pub fn label(self) -> &'static str {
        match self {
            EvalMode::Drift => "drift",
            EvalMode::Health => "health",
        }
    }
}

/// Deterministic probe suite. The baseline is the active model's own output, so
/// "regression" always means "this candidate moved the probes", not "the test
/// disagreed with a hard-coded answer".
#[derive(Debug, Clone, Default)]
pub struct EvalGate {
    probes: Vec<ProbeSpec>,
    baseline: Vec<ProbeOutput>,
}

impl EvalGate {
    pub fn new(probes: Vec<ProbeSpec>) -> Self {
        EvalGate {
            probes,
            baseline: Vec::new(),
        }
    }

    pub fn probes(&self) -> &[ProbeSpec] {
        &self.probes
    }

    pub fn has_baseline(&self) -> bool {
        !self.baseline.is_empty() && self.baseline.len() == self.probes.len()
    }

    pub fn baseline(&self) -> Vec<ProbeOutput> {
        self.baseline.clone()
    }

    pub fn set_baseline(&mut self, baseline: Vec<ProbeOutput>) {
        self.baseline = baseline;
    }

    pub fn calibrate<F>(&mut self, mut run: F) -> Result<Vec<ProbeOutput>, EngineError>
    where
        F: FnMut(&[usize]) -> Result<ProbeOutput, EngineError>,
    {
        let mut outputs = Vec::with_capacity(self.probes.len());
        for probe in &self.probes {
            outputs.push(run(&probe.prompt)?);
        }
        self.baseline = outputs.clone();
        Ok(outputs)
    }

    pub fn evaluate<F>(&self, run: F) -> Result<ProbeRun, EngineError>
    where
        F: FnMut(&[usize]) -> Result<ProbeOutput, EngineError>,
    {
        self.evaluate_mode(EvalMode::Drift, run)
    }

    pub fn evaluate_mode<F>(&self, mode: EvalMode, mut run: F) -> Result<ProbeRun, EngineError>
    where
        F: FnMut(&[usize]) -> Result<ProbeOutput, EngineError>,
    {
        let started = std::time::Instant::now();
        let mut reports = Vec::with_capacity(self.probes.len());
        let mut outputs = Vec::with_capacity(self.probes.len());
        let mut regressions = Vec::new();
        let mut failed = 0usize;

        for (index, probe) in self.probes.iter().enumerate() {
            let candidate = run(&probe.prompt)?;
            let baseline = self.baseline.get(index);
            let finite = candidate.logits.iter().all(|value| value.is_finite());
            let produced = !candidate.logits.is_empty();
            let mut max_delta = f32::INFINITY;
            let note;
            let mut passed = false;

            match baseline {
                Some(baseline) if baseline.logits.len() != candidate.logits.len() => {
                    note = "logit vector length changed".to_string();
                }
                Some(baseline) if baseline.logits.is_empty() => {
                    note = "probe produced no logits".to_string();
                }
                Some(baseline) => {
                    let mut delta = 0.0f32;
                    for (left, right) in baseline.logits.iter().zip(candidate.logits.iter()) {
                        delta = delta.max((left - right).abs());
                    }
                    max_delta = delta;
                    note = match mode {
                        EvalMode::Drift => {
                            if !finite {
                                "candidate logits contain NaN/Inf".to_string()
                            } else if delta <= probe.tolerance {
                                passed = true;
                                format!("drift {:.4} within {:.4}", delta, probe.tolerance)
                            } else {
                                format!("drift {:.3} exceeds {:.3}", delta, probe.tolerance)
                            }
                        }
                        EvalMode::Health => {
                            if !finite {
                                "candidate logits contain NaN/Inf".to_string()
                            } else if !produced {
                                "probe produced no logits".to_string()
                            } else {
                                passed = true;
                                format!("healthy · drift {:.3} recorded", delta)
                            }
                        }
                    };
                }
                None => {
                    note = "no baseline captured for this probe yet".to_string();
                }
            }

            if !passed {
                failed += 1;
                regressions.push(format!("{}: {note}", probe.id));
            }

            reports.push(ProbeReport {
                id: probe.id.clone(),
                prompt: probe.prompt.clone(),
                baseline_tokens: baseline.map(|b| b.tokens.clone()).unwrap_or_default(),
                candidate_tokens: candidate.tokens.clone(),
                max_delta: if max_delta.is_finite() { max_delta } else { 0.0 },
                tolerance: probe.tolerance,
                passed,
                note,
            });
            outputs.push(candidate);
        }

        let total = self.probes.len();
        let score = if total == 0 {
            1.0
        } else {
            (total - failed) as f64 / total as f64
        };
        let report = EvalReport {
            passed: failed == 0 && total > 0,
            score,
            regressions,
            latency_ms: started.elapsed().as_secs_f64() * 1_000.0,
            total,
            failed,
            probes: reports,
        };
        Ok(ProbeRun { report, outputs })
    }
}
