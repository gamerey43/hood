use wsp_core::Tensor;

/// Plain, obviously-correct matrix-vector product. The parity tests compare
/// every optimised kernel against this.
pub fn reference_matvec(weight: &Tensor, input: &[f32], out: &mut [f32]) {
    let rows = weight.shape.rows();
    let cols = weight.shape.row_stride();
    for row in 0..rows {
        let mut sum = 0.0f32;
        for col in 0..cols {
            let index = row * cols + col;
            sum += weight.data[index] * input.get(col).copied().unwrap_or(0.0);
        }
        if let Some(slot) = out.get_mut(row) {
            *slot = sum;
        }
    }
}

pub fn reference_argmax(values: &[f32]) -> usize {
    let mut best = 0usize;
    let mut best_value = f32::NEG_INFINITY;
    for (index, value) in values.iter().enumerate() {
        if *value > best_value {
            best_value = *value;
            best = index;
        }
    }
    best
}
