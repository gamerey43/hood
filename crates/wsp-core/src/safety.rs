/// Finite-value and norm measurements shared by the store and the guard hooks.
pub fn count_non_finite(values: &[f32]) -> (usize, usize) {
    let mut nan = 0;
    let mut inf = 0;
    for value in values {
        if value.is_nan() {
            nan += 1;
        } else if value.is_infinite() {
            inf += 1;
        }
    }
    (nan, inf)
}

pub fn l2_norm(values: &[f32]) -> f32 {
    let mut sum = 0.0f64;
    for value in values {
        if value.is_finite() {
            sum += (*value as f64) * (*value as f64);
        }
    }
    sum.sqrt() as f32
}

pub fn max_abs(values: &[f32]) -> f32 {
    let mut max = 0.0f32;
    for value in values {
        if value.is_finite() {
            max = max.max(value.abs());
        }
    }
    max
}

/// Deterministic splitmix64 — the only randomness in the workspace. No `rand`
/// dependency, no OS entropy, identical weights on every run.
pub struct SplitMix64(u64);

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        SplitMix64(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1).
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u32 << 24) as f32
    }

    /// Approximately normal, bounded to roughly ±3.
    pub fn next_normal(&mut self) -> f32 {
        let mut sum = 0.0f32;
        for _ in 0..6 {
            sum += self.next_f32();
        }
        sum - 3.0
    }
}
