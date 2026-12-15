//! Combine the two orders of the Gaussian experiment from the per-request logs.
//! Usage: cargo run --release --example gaussian_report -- results/gaussian-gtx1650
use anyhow::{Context, Result, ensure};
use gpu_scheduler::metrics::Sample;
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::{env, fs, path::Path};

#[derive(Deserialize)]
struct Image {
    image_id: usize,
    start_us: u64,
    latency_us: u64,
    tiles: usize,
}

#[derive(Deserialize)]
struct Mode {
    policy: String,
    priority: String,
    peak_in_flight: usize,
    samples: usize,
    completed: usize,
    p99_us: u64,
}

#[derive(Serialize)]
struct Row<'a> {
    lp_radius: u32,
    policy: &'a str,
    priority: &'a str,
    peak_in_flight: usize,
    images: usize,
    completed: usize,
    images_per_s: f64,
    mean_us: f64,
    p50_us: u64,
    p95_us: u64,
    p99_us: u64,
    forward_p99_us: u64,
    reverse_p99_us: u64,
    hp_over_50ms: Option<usize>,
    all_tasks: usize,
    tasks_in_window: usize,
    tasks_per_s: f64,
    task_p99_us: u64,
    mean_queue_us: f64,
    mean_gpu_us: Option<f64>,
}

fn read<T: DeserializeOwned>(path: &Path) -> Result<Vec<T>> {
    Ok(csv::Reader::from_path(path)?
        .deserialize()
        .collect::<Result<_, _>>()?)
}
fn percentile(times: &[u64], p: usize) -> u64 {
    times[(times.len() * p).div_ceil(100) - 1]
}

fn combine<'a>(
    root: &Path,
    radius: u32,
    policy: &'a str,
    class: &'a str,
    seconds: u64,
) -> Result<Row<'a>> {
    let mut image_times = Vec::new();
    let mut task_times = Vec::new();
    let mut peak = 0;
    let mut completed = 0;
    let mut total = 0;
    let mut done = 0;
    let mut wait = 0;
    let mut gpu = Some(0u64);
    let mut p99 = [0; 2];
    let tile_count = if class == "hp" { 4 } else { 100 };
    let deadline = seconds * 1_000_000;
    for (i, order) in ["a", "b"].iter().enumerate() {
        let dir = root.join(format!("r{radius}-{order}"));
        let mut frames: Vec<Image> = read(&dir.join(format!("{policy}-{class}-images.csv")))?;
        let mut requests: Vec<Sample> = read(&dir.join(format!("{policy}-{class}-tasks.csv")))?;
        let summary = read::<Mode>(&dir.join("images.csv"))?
            .into_iter()
            .find(|r| r.policy == policy && r.priority == class)
            .context("missing summary row")?;
        frames.sort_unstable_by_key(|f| f.image_id);
        requests.sort_unstable_by_key(|t| t.task_id);
        ensure!(
            !frames.is_empty()
                && frames.len() == summary.samples
                && requests.len() == frames.len() * tile_count,
            "incomplete log"
        );
        let mut times = Vec::new();
        let mut inside = 0;
        for (index, f) in frames.iter().enumerate() {
            ensure!(
                f.image_id == index + 1 && f.tiles == tile_count && f.start_us < deadline,
                "invalid frame"
            );
            let first = index * tile_count;
            ensure!(requests[first].start_us == f.start_us, "wrong first task");
            let end = f.start_us + f.latency_us;
            for (k, t) in requests[first..first + tile_count].iter().enumerate() {
                ensure!(
                    t.task_id == (first + k + 1) as u64 && t.start_us + t.latency_us <= end + 1,
                    "invalid tile log"
                );
            }
            times.push(f.latency_us);
            inside += usize::from(end <= deadline);
        }
        times.sort_unstable();
        p99[i] = percentile(&times, 99);
        ensure!(
            summary.completed == inside && p99[i] == summary.p99_us,
            "summary mismatch"
        );
        completed += inside;
        image_times.extend(times);
        peak = peak.max(summary.peak_in_flight);
        total += requests.len();
        for t in requests.iter().filter(|t| t.start_us < deadline) {
            task_times.push(t.latency_us);
            done += usize::from(t.start_us + t.latency_us <= deadline);
            wait += t.queue_wait_us;
            gpu = gpu.zip(t.compute_ns).map(|(sum, n)| sum + n);
        }
    }
    if let Some(k) = policy.strip_prefix('k') {
        ensure!(peak <= k.parse::<usize>()?, "K exceeded");
    }
    image_times.sort_unstable();
    task_times.sort_unstable();
    let n = task_times.len() as f64;
    let duration = 2.0 * seconds as f64;
    Ok(Row {
        lp_radius: radius,
        policy,
        priority: class,
        peak_in_flight: peak,
        images: image_times.len(),
        completed,
        images_per_s: completed as f64 / duration,
        mean_us: image_times.iter().sum::<u64>() as f64 / image_times.len() as f64,
        p50_us: percentile(&image_times, 50),
        p95_us: percentile(&image_times, 95),
        p99_us: percentile(&image_times, 99),
        forward_p99_us: p99[0],
        reverse_p99_us: p99[1],
        hp_over_50ms: (class == "hp").then(|| image_times.iter().filter(|&&t| t > 50_000).count()),
        all_tasks: total,
        tasks_in_window: task_times.len(),
        tasks_per_s: done as f64 / duration,
        task_p99_us: percentile(&task_times, 99),
        mean_queue_us: wait as f64 / n,
        mean_gpu_us: gpu.map(|ns| ns as f64 / n / 1000.0),
    })
}

fn main() -> Result<()> {
    let base = env::args_os()
        .nth(1)
        .context("expected experiment directory")?;
    let root = Path::new(&base);
    let config = fs::read_to_string(root.join("r2-a/config.txt"))?;
    let seconds: u64 = config
        .split_whitespace()
        .find_map(|s| s.strip_prefix("seconds="))
        .context("duration")?
        .parse()?;
    let mut rows = Vec::new();
    for radius in [2, 12, 22] {
        for (order, modes) in [("a", "fifo,unlimited,1,2,4"), ("b", "4,2,1,unlimited,fifo")] {
            let dir = root.join(format!("r{radius}-{order}"));
            let config = fs::read_to_string(dir.join("config.txt"))?;
            ensure!(
                config.contains(&format!("seconds={seconds} order={modes}"))
                    && config.contains(&format!("hp_radius=2 lp_radius={radius} ")),
                "configuration mismatch"
            );
            for file in ["hp.png", "lp.png", "hp-result.png", "lp-result.png"] {
                let baseline = if file == "lp-result.png" { radius } else { 2 };
                ensure!(
                    fs::read(dir.join(file))?
                        == fs::read(root.join(format!("r{baseline}-a")).join(file))?,
                    "pixel data changed for {file}"
                );
            }
        }
        for policy in ["fifo", "unlimited", "k1", "k2", "k4"] {
            for class in ["hp", "lp"] {
                rows.push(combine(root, radius, policy, class, seconds)?);
            }
        }
    }
    let mut out = csv::Writer::from_path(root.join("combined.csv"))?;
    for row in rows {
        out.serialize(row)?;
    }
    out.flush()?;
    Ok(())
}
