//! Minimal wgpu projection backend: every `Linear`/`Recurrent`/`Sparse` matvec is
//! dispatched as a WGSL compute shader; gathers, norms, routing, guards and table
//! lookups stay in the shared deterministic interpreter.

#![cfg(feature = "gpu")]

use std::sync::mpsc;

use bytemuck::{Pod, Zeroable};
use wsp_core::{EngineError, ModelGraph, Tensor};

use crate::device::{DeviceKind, DeviceProfile, Layout, Strategy};
use crate::exec::{Kernels, PromptRun, TokenStep};
use crate::plan::ExecutionPlan;
use crate::{ComputeBackend, DeviceCaps, StepRequest};

const WORKGROUP: u32 = 64;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Dims {
    rows: u32,
    cols: u32,
    pad0: u32,
    pad1: u32,
}

struct GpuMatvec<'a> {
    device: &'a wgpu::Device,
    queue: &'a wgpu::Queue,
    pipeline: &'a wgpu::ComputePipeline,
    layout: &'a wgpu::BindGroupLayout,
}

impl Kernels for GpuMatvec<'_> {
    fn matvec(&self, weight: &Tensor, input: &[f32], out: &mut [f32]) {
        let rows = weight.shape.rows();
        let cols = weight.shape.row_stride();
        if rows == 0 || cols == 0 || out.is_empty() {
            out.fill(0.0);
            return;
        }
        if weight.data.len() < rows * cols {
            out.fill(0.0);
            return;
        }

        let mut vector = vec![0.0f32; cols];
        for (slot, value) in vector.iter_mut().zip(input.iter()) {
            *slot = *value;
        }

        let weights = make_buffer(
            self.device,
            self.queue,
            "hood.weights",
            bytemuck::cast_slice(&weight.data[..rows * cols]),
            wgpu::BufferUsages::STORAGE,
        );
        let vector_buffer = make_buffer(
            self.device,
            self.queue,
            "hood.vector",
            bytemuck::cast_slice(&vector),
            wgpu::BufferUsages::STORAGE,
        );
        let output = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hood.output"),
            size: (rows * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let dims = Dims {
            rows: rows as u32,
            cols: cols as u32,
            pad0: 0,
            pad1: 0,
        };
        let dims_buffer = make_buffer(
            self.device,
            self.queue,
            "hood.dims",
            bytemuck::bytes_of(&dims),
            wgpu::BufferUsages::UNIFORM,
        );

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hood.matvec"),
            layout: self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: weights.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: vector_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: output.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: dims_buffer.as_entire_binding(),
                },
            ],
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("hood.matvec"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("hood.matvec"),
                timestamp_writes: None,
            });
            pass.set_pipeline(self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(rows.div_ceil(WORKGROUP as usize) as u32, 1, 1);
        }

        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hood.readback"),
            size: (rows * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        encoder.copy_buffer_to_buffer(&output, 0, &staging, 0, (rows * 4) as u64);
        self.queue.submit(Some(encoder.finish()));

        let slice = staging.slice(..);
        let (sender, receiver) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        if self
            .device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .is_err()
        {
            out.fill(0.0);
            return;
        }
        match receiver.recv() {
            Ok(Ok(())) => {}
            _ => {
                out.fill(0.0);
                return;
            }
        }
        match slice.get_mapped_range() {
            Ok(data) => {
                let values: &[f32] = bytemuck::cast_slice(&data);
                for (slot, value) in out.iter_mut().take(rows).zip(values.iter()) {
                    *slot = *value;
                }
            }
            Err(_) => out.fill(0.0),
        }
        staging.unmap();
    }
}

fn make_buffer(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    bytes: &[u8],
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    let size = bytes.len().max(4) as u64;
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: usage | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    if !bytes.is_empty() {
        queue.write_buffer(&buffer, 0, bytes);
    }
    buffer
}

pub struct GpuBackend {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    profile: DeviceProfile,
    plan: ExecutionPlan,
}

impl GpuBackend {
    pub fn new(graph: &ModelGraph, prefer_gpu: bool) -> Result<Self, EngineError> {
        graph.validate()?;
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: if prefer_gpu {
                wgpu::PowerPreference::HighPerformance
            } else {
                wgpu::PowerPreference::LowPower
            },
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .map_err(|error| EngineError::BackendError(format!("no wgpu adapter: {error}")))?;

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("hood.wgpu"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::downlevel_defaults(),
            memory_hints: wgpu::MemoryHints::Performance,
            ..Default::default()
        }))
        .map_err(|error| EngineError::BackendError(format!("wgpu device: {error}")))?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("hood.matvec.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders.wgsl").into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hood.matvec"),
            entries: &[
                storage_entry(0, true),
                storage_entry(1, true),
                storage_entry(2, false),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("hood.matvec"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("hood.matvec"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let info = adapter.get_info();
        let mut profile = DeviceProfile::detect(true);
        profile.caps.kind = match info.device_type {
            wgpu::DeviceType::IntegratedGpu => DeviceKind::UnifiedGpu,
            wgpu::DeviceType::DiscreteGpu => DeviceKind::DiscreteGpu,
            _ => profile.caps.kind,
        };
        profile.caps.name = format!("{} · wgpu", info.name);
        profile.caps.gpu = true;
        profile.strategy = Strategy::GpuOffload;
        profile.layout = Layout::RowMajor;
        let plan = ExecutionPlan::lower(&profile, graph, true);

        Ok(GpuBackend {
            device,
            queue,
            pipeline,
            layout,
            profile,
            plan,
        })
    }

    pub fn caps(&self) -> &DeviceCaps {
        &self.profile.caps
    }
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

impl ComputeBackend for GpuBackend {
    fn name(&self) -> &str {
        "wgpu"
    }

    fn caps(&self) -> &DeviceCaps {
        &self.profile.caps
    }

    fn plan(&self) -> &ExecutionPlan {
        &self.plan
    }

    fn step(
        &self,
        request: StepRequest<'_>,
        on_step: &mut dyn FnMut(&TokenStep),
    ) -> Result<PromptRun, EngineError> {
        let kernels = GpuMatvec {
            device: &self.device,
            queue: &self.queue,
            pipeline: &self.pipeline,
            layout: &self.layout,
        };
        crate::exec::run_tokens(
            request.graph,
            request.weights,
            &kernels,
            request.session,
            request.tokens,
            on_step,
        )
    }
}
