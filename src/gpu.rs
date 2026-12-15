use std::{
    collections::VecDeque,
    sync::mpsc::{self, Receiver, Sender, TryRecvError},
    time::{Duration, Instant},
};

use anyhow::{Context, Result, ensure};
use pollster::block_on;
use wgpu::{BufferUsages as Usage, ErrorFilter};

use crate::task::{TaskError, TaskMetrics, TaskRequest, TaskResponse};

const CACHE_SIZE: usize = 32;

struct Compiled {
    source: String,
    entry: Option<String>,
    inputs: usize,
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
}

struct Active {
    index: wgpu::SubmissionIndex,
    staging: wgpu::Buffer,
    mapped: Receiver<Result<(), wgpu::BufferAsyncError>>,
    submitted: Instant,
    metrics: TaskMetrics,
    task_id: u64,
    reply: Sender<TaskResponse>,
}

pub struct GpuExecutorState {
    device: wgpu::Device,
    queue: wgpu::Queue,
    timestamp_period: Option<f32>,
    cache: VecDeque<Compiled>,
    active: VecDeque<Active>,
    pub adapter: String,
}

// Pop every nested scope, including on a failed compilation. Only validated objects
// can enter the cache, and a failed encoding never reaches Queue::submit.
fn checked<T>(device: &wgpu::Device, op: impl FnOnce() -> T) -> Result<T, TaskError> {
    let internal = device.push_error_scope(ErrorFilter::Internal);
    let oom = device.push_error_scope(ErrorFilter::OutOfMemory);
    let validation = device.push_error_scope(ErrorFilter::Validation);
    let value = op();
    let errors = [
        block_on(validation.pop()),
        block_on(oom.pop()),
        block_on(internal.pop()),
    ];
    if let Some(error) = errors.into_iter().flatten().next() {
        return Err(TaskError::Gpu(
            error.to_string().chars().take(4096).collect(),
        ));
    }
    Ok(value)
}

impl GpuExecutorState {
    pub fn new() -> Result<Self> {
        let instance = wgpu::Instance::default();
        let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .context("no compute adapter")?;
        let info = adapter.get_info();
        ensure!(
            info.device_type != wgpu::DeviceType::Cpu,
            "software adapter: {}",
            info.name
        );
        let timestamps = adapter.features() & wgpu::Features::TIMESTAMP_QUERY;
        let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: timestamps,
            ..Default::default()
        }))?;
        let timestamp_period = (!timestamps.is_empty()).then(|| queue.get_timestamp_period());
        Ok(Self {
            device,
            queue,
            timestamp_period,
            cache: VecDeque::new(),
            active: VecDeque::new(),
            adapter: format!(
                "{} ({:?}, {}, timestamps={})",
                info.name,
                info.backend,
                info.driver_info,
                timestamp_period.is_some()
            ),
        })
    }

    fn compile(&mut self, task: &TaskRequest) -> Result<usize, TaskError> {
        let inputs = task.input_buffers.len();
        if let Some(i) = self.cache.iter().position(|c| {
            c.inputs == inputs && c.source == task.wgsl_source && c.entry == task.entry_point
        }) {
            return Ok(i);
        }
        let d = &self.device;
        let (layout, pipeline) = checked(d, || {
            let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: None,
                source: wgpu::ShaderSource::Wgsl(task.wgsl_source.as_str().into()),
            });
            let bindings: Vec<_> = (0..=inputs)
                .map(|i| wgpu::BindGroupLayoutEntry {
                    binding: i as u32,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage {
                            read_only: i < inputs,
                        },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                })
                .collect();
            let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: None,
                entries: &bindings,
            });
            let pipeline_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                bind_group_layouts: &[Some(&layout)],
                ..Default::default()
            });
            let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: None,
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: task.entry_point.as_deref(),
                compilation_options: Default::default(),
                cache: None,
            });
            (layout, pipeline)
        })
        .map_err(|error| TaskError::ShaderCompilation(error.to_string()))?;

        if self.cache.len() == CACHE_SIZE {
            self.cache.pop_front();
        }
        self.cache.push_back(Compiled {
            source: task.wgsl_source.clone(),
            entry: task.entry_point.clone(),
            inputs,
            layout,
            pipeline,
        });
        Ok(self.cache.len() - 1)
    }

    fn encode(
        &self,
        task: &TaskRequest,
        compiled: &Compiled,
    ) -> Result<(wgpu::CommandBuffer, wgpu::Buffer), TaskError> {
        let d = &self.device;
        let buffer = |size, usage, mapped_at_creation| {
            d.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size,
                usage,
                mapped_at_creation,
            })
        };
        let mut inputs = Vec::new();
        for data in &task.input_buffers {
            let input = buffer(data.len() as u64, Usage::STORAGE, true);
            input
                .get_mapped_range_mut(..)
                .map_err(|e| TaskError::Gpu(e.to_string()))?
                .copy_from_slice(data);
            input.unmap();
            inputs.push(input);
        }
        let output = buffer(task.output_size, Usage::STORAGE | Usage::COPY_SRC, false);
        let bindings: Vec<_> = inputs
            .iter()
            .chain([&output])
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: b.as_entire_binding(),
            })
            .collect();
        let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &compiled.layout,
            entries: &bindings,
        });
        let queries = self.timestamp_period.map(|_| {
            d.create_query_set(&wgpu::QuerySetDescriptor {
                label: None,
                ty: wgpu::QueryType::Timestamp,
                count: 2,
            })
        });
        let mut encoder = d.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: None,
                timestamp_writes: queries.as_ref().map(|q| wgpu::ComputePassTimestampWrites {
                    query_set: q,
                    beginning_of_pass_write_index: Some(0),
                    end_of_pass_write_index: Some(1),
                }),
            });
            pass.set_pipeline(&compiled.pipeline);
            pass.set_bind_group(0, &group, &[]);
            let [x, y, z] = task.workgroups;
            pass.dispatch_workgroups(x, y, z);
        }
        // Copy the optional two timestamps after the payload, with one map for both.
        let size = task.output_size + if queries.is_some() { 16 } else { 0 };
        let staging = buffer(size, Usage::COPY_DST | Usage::MAP_READ, false);
        encoder.copy_buffer_to_buffer(&output, 0, &staging, 0, task.output_size);
        if let Some(q) = queries {
            let resolved = buffer(16, Usage::QUERY_RESOLVE | Usage::COPY_SRC, false);
            encoder.resolve_query_set(&q, 0..2, &resolved, 0);
            encoder.copy_buffer_to_buffer(&resolved, 0, &staging, task.output_size, 16);
        }
        Ok((encoder.finish(), staging))
    }

    pub(crate) fn submit(
        &mut self,
        task: &TaskRequest,
        reply: Sender<TaskResponse>,
        queue_wait_us: u64,
    ) -> Result<(), TaskError> {
        let start = Instant::now();
        let i = self.compile(task)?;
        let (commands, staging) = checked(&self.device, || self.encode(task, &self.cache[i]))??;
        let (tx, mapped) = mpsc::channel();
        commands.map_buffer_on_submit(&staging, wgpu::MapMode::Read, .., move |outcome| {
            let _ = tx.send(outcome);
        });
        let submitted = Instant::now();
        let index = checked(&self.device, || self.queue.submit([commands]))?;
        self.active.push_back(Active {
            index,
            staging,
            mapped,
            submitted,
            task_id: task.task_id,
            reply,
            metrics: TaskMetrics {
                queue_wait_us,
                prepare_us: (submitted - start).as_micros() as u64,
                ..Default::default()
            },
        });
        Ok(())
    }

    // Wait only for the oldest submission, never for the entire queue.
    pub(crate) fn poll(&mut self, wait: Option<Duration>) -> Result<usize> {
        let Some(oldest) = self.active.front() else {
            return Ok(0);
        };
        let mode = match wait {
            None => wgpu::PollType::Poll,
            Some(timeout) => wgpu::PollType::Wait {
                submission_index: Some(oldest.index.clone()),
                timeout: Some(timeout),
            },
        };
        match self.device.poll(mode) {
            Ok(_) | Err(wgpu::PollError::Timeout) => {}
            Err(e) => return Err(e.into()),
        }
        let before = self.active.len();
        self.active.retain_mut(|job| {
            let result = match job.mapped.try_recv() {
                Err(TryRecvError::Empty) => return true,
                Err(TryRecvError::Disconnected) => {
                    Err(TaskError::Readback("map callback lost".into()))
                }
                Ok(Err(e)) => Err(TaskError::Readback(e.to_string())),
                Ok(Ok(())) => job.read(self.timestamp_period),
            };
            let _ = job.reply.send(TaskResponse {
                task_id: job.task_id,
                result,
                metrics: std::mem::take(&mut job.metrics),
            });
            false
        });
        Ok(before - self.active.len())
    }

    pub fn execute(&mut self, task: &TaskRequest) -> Result<TaskResponse> {
        task.validate()?;
        ensure!(
            self.active.is_empty(),
            "synchronous execution requires an idle GPU"
        );
        let (tx, rx) = mpsc::channel();
        self.submit(task, tx, 0)?;
        while !self.active.is_empty() {
            self.poll(Some(Duration::from_secs(1)))?;
        }
        Ok(rx.recv()?)
    }
}

impl Active {
    fn read(&mut self, period: Option<f32>) -> Result<Vec<u8>, TaskError> {
        let start = Instant::now();
        self.metrics.submit_to_map_us = (start - self.submitted).as_micros() as u64;
        let mut output = self
            .staging
            .get_mapped_range(..)
            .map_err(|e| TaskError::Readback(e.to_string()))?
            .to_vec();
        self.staging.unmap();
        if let Some(period) = period {
            let n = output.len() - 16;
            let begin = u64::from_le_bytes(output[n..n + 8].try_into().unwrap());
            let end = u64::from_le_bytes(output[n + 8..].try_into().unwrap());
            self.metrics.compute_ns = end
                .checked_sub(begin)
                .map(|ticks| (ticks as f64 * period as f64).round() as u64);
            output.truncate(n);
        }
        self.metrics.readback_us = start.elapsed().as_micros() as u64;
        Ok(output)
    }
}
