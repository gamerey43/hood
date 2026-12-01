struct Dims {
  rows: u32,
  cols: u32,
  pad0: u32,
  pad1: u32,
};

@group(0) @binding(0) var<storage, read> weights: array<f32>;
@group(0) @binding(1) var<storage, read> vector: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<uniform> dims: Dims;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let row = gid.x;
  if (row >= dims.rows) {
    return;
  }
  var sum = 0.0;
  var column = 0u;
  loop {
    if (column >= dims.cols) {
      break;
    }
    sum = sum + weights[row * dims.cols + column] * vector[column];
    column = column + 1u;
  }
  output[row] = sum;
}