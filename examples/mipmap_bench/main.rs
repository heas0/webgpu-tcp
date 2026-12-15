//! Two independent clients running mipmaps or Gaussian blur on the same GPU.
mod client;
use anyhow::{Result, ensure};
use clap::Parser;
use gpu_scheduler::{
    gpu::GpuExecutorState,
    metrics::{Sample, Summary},
    mipmap::tiles,
    scheduler::Policy,
    server,
    task::Priority,
};
use image::imageops::FilterType;
use serde::Serialize;
use std::{
    env, fs,
    net::{Ipv4Addr, TcpListener},
    path::{Path, PathBuf},
    process::{Child, Command},
};

#[derive(Parser)]
struct Options {
    /// Source PNG or JPEG, used to prepare square inputs once.
    input: PathBuf,
    /// New results directory.
    out: PathBuf,
    #[arg(long, default_value_t=60,value_parser=clap::value_parser!(u64).range(1..=3600))]
    seconds: u64,
    #[arg(long)]
    reverse: bool,
    /// Run Gaussian blur with this LP radius. HP stays at radius 2.
    #[arg(long, value_parser=clap::value_parser!(u32).range(1..=32))]
    lp_radius: Option<u32>,
    #[arg(long, hide = true, num_args = 3)]
    worker: Vec<String>,
}

fn spawn(args: &Options, policy: &str, class: &str, port: u16) -> Result<Child> {
    let mut command = Command::new(env::current_exe()?);
    if let Some(radius) = args.lp_radius {
        command.arg("--lp-radius").arg(radius.to_string());
    }
    Ok(command
        .arg(&args.input)
        .arg(&args.out)
        .arg("--seconds")
        .arg(args.seconds.to_string())
        .args(["--worker", policy, class, &port.to_string()])
        .spawn()?)
}

#[derive(Serialize)]
struct ImageStats<'a> {
    policy: &'a str,
    priority: &'a str,
    peak_in_flight: usize,
    samples: usize,
    completed: usize,
    images_per_s: f64,
    mean_us: f64,
    p50_us: u64,
    p95_us: u64,
    p99_us: u64,
}

fn report(
    dir: &Path,
    label: &str,
    class: &str,
    seconds: u64,
    peak: usize,
    images: &mut csv::Writer<fs::File>,
    tasks: &mut csv::Writer<fs::File>,
) -> Result<()> {
    let prefix = format!("{label}-{class}");
    let window = seconds * 1_000_000;
    let frames = csv::Reader::from_path(dir.join(format!("{prefix}-images.csv")))?
        .deserialize()
        .collect::<Result<Vec<client::Frame>, _>>()?;
    let completed = frames
        .iter()
        .filter(|f| f.start_us + f.latency_us <= window)
        .count();
    let mut latency: Vec<_> = frames.iter().map(|f| f.latency_us).collect();
    latency.sort_unstable();
    let n = latency.len();
    ensure!(n > 0, "no frames received");
    let p = |q: usize| latency[(n * q).div_ceil(100) - 1];
    let stats = ImageStats {
        policy: label,
        priority: class,
        peak_in_flight: peak,
        samples: n,
        completed,
        images_per_s: completed as f64 / seconds as f64,
        mean_us: latency.iter().sum::<u64>() as f64 / n as f64,
        p50_us: p(50),
        p95_us: p(95),
        p99_us: p(99),
    };
    // Keep all raw observations. Exclude requests started during the final drain
    // from task statistics, but include the whole last image in image latency.
    let mut samples = csv::Reader::from_path(dir.join(format!("{prefix}-tasks.csv")))?
        .deserialize()
        .collect::<Result<Vec<Sample>, _>>()?;
    samples.retain(|s| s.start_us < window);
    let summary = Summary::new(&samples, label, class, peak, seconds)?;
    println!(
        "{label:>10} {class} n={n} p50={} p95={} p99={} us {:.2} images/s {:.1} tasks/s peak={peak}",
        p(50),
        p(95),
        p(99),
        stats.images_per_s,
        summary.tasks_per_s
    );
    images.serialize(stats)?;
    tasks.serialize(summary)?;
    images.flush()?;
    tasks.flush()?;
    Ok(())
}

fn main() -> Result<()> {
    let args = Options::parse();
    if let [label, class, port] = args.worker.as_slice() {
        let hp = class == "hp";
        return client::run(
            &args.out,
            label,
            hp,
            port.parse()?,
            args.seconds,
            args.lp_radius.map(|r| if hp { 2 } else { r }),
        );
    }
    let mut gpu = GpuExecutorState::new()?;
    let source = image::open(&args.input)?;
    let dir = &args.out;
    if let Some(parent) = dir.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::create_dir(dir)?;
    for (class, side) in [("hp", 512), ("lp", 4096)] {
        source
            .resize_to_fill(side, side, FilterType::Triangle)
            .into_rgba8()
            .save(dir.join(format!("{class}.png")))?;
    }
    let mut order = ["fifo", "unlimited", "1", "2", "4"];
    if args.reverse {
        order.reverse();
    }
    let filter = match args.lp_radius {
        Some(r) => format!("gaussian hp_radius=2 lp_radius={r} sigma=radius/3 halo=32 tile=416"),
        None => "mipmap levels=1".into(),
    };
    let config = format!(
        "{}\ninput={}\nseconds={} order={}\nhp=512x512 interval_ms=50 lp=4096x4096 window=16 warmup_tasks=12\nfilter={filter}\n",
        gpu.adapter,
        args.input.display(),
        args.seconds,
        order.join(",")
    );
    println!("{config}");
    fs::write(dir.join("config.txt"), config)?;
    let mut images = csv::Writer::from_path(dir.join("images.csv"))?;
    let mut tasks = csv::Writer::from_path(dir.join("tasks.csv"))?;
    let input = image::open(dir.join("hp.png"))?.into_rgba8();
    let warmup = if let Some(r) = args.lp_radius {
        gpu_scheduler::gaussian::tiles(&input, Priority::Low, r, 1)?
            .next()
            .unwrap()
            .task
    } else {
        tiles(&input, Priority::High, 1).next().unwrap().task
    };
    for mode in order {
        let policy = mode.parse::<Policy>().unwrap();
        let label = policy.to_string();
        for _ in 0..12 {
            gpu.execute(&warmup)?.result?;
        }
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))?;
        let port = listener.local_addr()?.port();
        let mut hp = spawn(&args, &label, "hp", port)?;
        let mut lp = match spawn(&args, &label, "lp", port) {
            Ok(child) => child,
            Err(e) => {
                drop(listener);
                let _ = hp.wait();
                return Err(e);
            }
        };
        let result = server::serve_pair(&mut gpu, policy, listener);
        let a = hp.wait()?;
        let b = lp.wait()?;
        let peak = result?;
        ensure!(a.success() && b.success(), "clients failed HP={a} LP={b}");
        for class in ["hp", "lp"] {
            report(
                dir,
                &label,
                class,
                args.seconds,
                peak,
                &mut images,
                &mut tasks,
            )?;
        }
    }
    Ok(())
}
