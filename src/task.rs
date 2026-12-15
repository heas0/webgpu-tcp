use serde::{Deserialize, Serialize};

pub const MAX_BYTES: usize = 1024 * 1024;
pub const MAX_SHADER_BYTES: usize = 64 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Priority {
    High,
    Low,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TaskRequest {
    pub task_id: u64,
    pub priority: Priority,
    pub wgsl_source: String,
    pub entry_point: Option<String>,
    pub input_buffers: Vec<Vec<u8>>,
    pub output_size: u64,
    pub workgroups: [u32; 3],
}

#[derive(Debug, Serialize, Deserialize)]
pub struct TaskResponse {
    pub task_id: u64,
    pub result: Result<Vec<u8>, TaskError>,
    pub metrics: TaskMetrics,
}

#[derive(Debug, Default, Serialize, Deserialize)]
pub struct TaskMetrics {
    pub queue_wait_us: u64,
    pub prepare_us: u64,
    pub submit_to_map_us: u64,
    pub readback_us: u64,
    pub compute_ns: Option<u64>,
}

#[derive(Debug, Serialize, Deserialize, thiserror::Error)]
pub enum TaskError {
    #[error("invalid request: {0}")]
    Validation(String),
    #[error("shader or pipeline: {0}")]
    ShaderCompilation(String),
    #[error("GPU: {0}")]
    Gpu(String),
    #[error("readback: {0}")]
    Readback(String),
}

impl TaskResponse {
    pub fn error(task_id: u64, error: TaskError) -> Self {
        Self {
            task_id,
            result: Err(error),
            metrics: TaskMetrics::default(),
        }
    }
}

impl TaskRequest {
    pub fn validate(&self) -> Result<(), TaskError> {
        let invalid = |s: &str| Err(TaskError::Validation(s.to_owned()));
        if self.wgsl_source.len() > MAX_SHADER_BYTES || self.wgsl_source.trim().is_empty() {
            return invalid("expected non-empty WGSL up to 64 KiB");
        }
        if self
            .entry_point
            .as_ref()
            .is_some_and(|s| s.len() > 256 || s.trim().is_empty())
        {
            return invalid("invalid entry point");
        }
        if self.input_buffers.len() > 7 {
            return invalid("at most seven input buffers");
        }
        let mut total = 0;
        for bytes in &self.input_buffers {
            if bytes.is_empty() || !bytes.len().is_multiple_of(4) {
                return invalid("input sizes must be positive multiples of four");
            }
            total += bytes.len();
            if total > MAX_BYTES {
                return invalid("combined input exceeds 1 MiB");
            }
        }
        if self.output_size == 0
            || !self.output_size.is_multiple_of(4)
            || self.output_size > MAX_BYTES as u64
        {
            return invalid("output must be 4-byte aligned and in 4 B..=1 MiB");
        }
        if self.workgroups.iter().any(|n| !(1..=65535).contains(n)) {
            return invalid("each dispatch dimension must be in 1..=65535");
        }
        Ok(())
    }
}
