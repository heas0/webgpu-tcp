use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Serialize, Deserialize)]
pub struct Sample {
    pub task_id: u64,
    pub start_us: u64,
    pub latency_us: u64,
    pub queue_wait_us: u64,
    pub prepare_us: u64,
    pub submit_to_map_us: u64,
    pub readback_us: u64,
    pub compute_ns: Option<u64>,
}

#[derive(Debug, Serialize)]
pub struct Summary {
    pub policy: String,
    pub priority: String,
    pub peak_in_flight: usize,
    pub samples: usize,
    pub mean_us: f64,
    pub p50_us: u64,
    pub p95_us: u64,
    pub p99_us: u64,
    pub tasks_per_s: f64,
    pub mean_queue_us: f64,
    pub mean_compute_us: Option<f64>,
}

fn percentile(sorted: &[u64], p: usize) -> u64 {
    sorted[(sorted.len() * p).div_ceil(100) - 1]
}

impl Summary {
    pub fn from_file(
        file: &Path,
        policy: &str,
        priority: &str,
        peak: usize,
        seconds: u64,
    ) -> Result<Self> {
        let samples = csv::Reader::from_path(file)?
            .deserialize()
            .collect::<Result<Vec<Sample>, _>>()?;
        Self::new(&samples, policy, priority, peak, seconds)
    }

    pub fn new(
        data: &[Sample],
        policy: &str,
        priority: &str,
        peak: usize,
        seconds: u64,
    ) -> Result<Self> {
        ensure!(!data.is_empty(), "no samples");
        let n = data.len() as f64;
        let mut latency: Vec<_> = data.iter().map(|s| s.latency_us).collect();
        latency.sort_unstable();
        let completed = data
            .iter()
            .filter(|s| s.start_us + s.latency_us <= seconds * 1_000_000)
            .count();
        let compute: Option<u64> = data.iter().map(|s| s.compute_ns).sum();
        Ok(Self {
            policy: policy.to_owned(),
            priority: priority.to_owned(),
            peak_in_flight: peak,
            samples: data.len(),
            mean_us: latency.iter().sum::<u64>() as f64 / n,
            p50_us: percentile(&latency, 50),
            p95_us: percentile(&latency, 95),
            p99_us: percentile(&latency, 99),
            tasks_per_s: completed as f64 / seconds as f64,
            mean_queue_us: data.iter().map(|s| s.queue_wait_us).sum::<u64>() as f64 / n,
            mean_compute_us: compute.map(|ns| ns as f64 / (1_000.0 * n)),
        })
    }

    pub fn print(&self) {
        println!(
            "{:>10} {:>2}  {:>6}  {:>9.1}  {:>8}  {:>8}  {:>8}  {:>8.1}  {:>4}",
            self.policy,
            self.priority,
            self.samples,
            self.mean_us,
            self.p50_us,
            self.p95_us,
            self.p99_us,
            self.tasks_per_s,
            self.peak_in_flight
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn nearest_rank() {
        let sample: Vec<_> = (1..=101).collect();
        assert_eq!(percentile(&sample, 50), 51);
        assert_eq!(percentile(&sample, 95), 96);
        assert_eq!(percentile(&sample, 99), 100);
        assert_eq!(percentile(&[9], 99), 9);
    }
}
