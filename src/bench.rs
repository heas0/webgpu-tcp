use std::{
    env, fs,
    net::{Ipv4Addr, TcpListener},
    path::{Path, PathBuf},
    process::{Child, Command},
    time::{SystemTime, UNIX_EPOCH},
};

use anyhow::{Context, Result, ensure};
use clap::Args;

use gpu_scheduler::{
    gpu::GpuExecutorState,
    metrics::Summary,
    server,
    workloads::{addition, background, verify},
};

#[derive(Args)]
pub struct Options {
    /// Duration per policy, excluding warm-up and drain.
    #[arg(long, default_value_t = 10, value_parser = clap::value_parser!(u64).range(1..=3600))]
    seconds: u64,
    /// HP request period.
    #[arg(long, default_value_t = 5, value_parser = clap::value_parser!(u64).range(1..=10000))]
    interval_ms: u64,
    /// Mixing rounds per invocation in the LP shader.
    #[arg(long, default_value_t = 8192, value_parser = clap::value_parser!(u32).range(1..=65536))]
    iterations: u32,
    /// Number of outstanding LP jobs.
    #[arg(long, default_value_t = 16, value_parser = clap::value_parser!(u32).range(1..=32))]
    window: u32,
    /// Run the five policies in reverse order to check for order effects.
    #[arg(long)]
    reverse: bool,
    /// New directory for metadata, summary and per-request CSVs.
    #[arg(long)]
    out: Option<PathBuf>,
}

const WARMUP: u64 = 12;

fn client(name: &str, port: u16, options: &Options, output: &Path) -> Result<Child> {
    let exe = env::current_exe()?.with_file_name(format!("{name}{}", env::consts::EXE_SUFFIX));
    let mut cmd = Command::new(exe);
    cmd.arg("--port")
        .arg(port.to_string())
        .arg("--seconds")
        .arg(options.seconds.to_string())
        .arg("--sync-start")
        .arg("--output")
        .arg(output);
    if name == "client-a" {
        cmd.arg("--interval-ms")
            .arg(options.interval_ms.to_string());
    } else {
        cmd.arg("--iterations")
            .arg(options.iterations.to_string())
            .arg("--window")
            .arg(options.window.to_string());
    }
    cmd.spawn()
        .with_context(|| format!("build {name} first with cargo build --release --bins"))
}

pub fn run(options: Options) -> Result<()> {
    let mut gpu = GpuExecutorState::new()?;
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis();
    let dir = options
        .out
        .clone()
        .unwrap_or_else(|| PathBuf::from(format!("runs/{stamp}")));
    if let Some(parent) = dir.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::create_dir(&dir).with_context(|| format!("expected a new directory: {}", dir.display()))?;
    let mut modes = ["fifo", "unlimited", "1", "2", "4"];
    if options.reverse {
        modes.reverse();
    }
    let config = format!(
        "{}\nseconds={} interval_ms={} iterations={} window={} warmup_per_shader={WARMUP}\norder={}\n",
        gpu.adapter,
        options.seconds,
        options.interval_ms,
        options.iterations,
        options.window,
        modes.join(",")
    );
    fs::write(dir.join("config.txt"), &config)?;
    println!("{config}output: {}", dir.display());
    let mut output = csv::Writer::from_path(dir.join("summary.csv"))?;
    println!("    policy pr       n    mean_us    p50_us    p95_us    p99_us    jobs/s  peak");
    for name in modes {
        let policy = name.parse::<gpu_scheduler::scheduler::Policy>().unwrap();
        let label = policy.to_string();
        for id in 1..=WARMUP {
            for task in [addition(id), background(id, options.iterations)] {
                let response = gpu.execute(&task)?;
                verify(task.priority, id, options.iterations, &response.result?)?;
            }
        }

        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))?;
        let port = listener.local_addr()?.port();
        let hp = dir.join(format!("{label}-hp.csv"));
        let lp = dir.join(format!("{label}-lp.csv"));
        let mut a = client("client-a", port, &options, &hp)?;
        let mut b = match client("client-b", port, &options, &lp) {
            Ok(child) => child,
            Err(e) => {
                drop(listener);
                let _ = a.wait();
                return Err(e);
            }
        };
        let result = server::serve_pair(&mut gpu, policy, listener);
        let status_a = a.wait()?;
        let status_b = b.wait()?;
        let peak = result?;
        ensure!(
            status_a.success() && status_b.success(),
            "client failed: A={status_a}, B={status_b}"
        );
        for (file, priority) in [(&hp, "HP"), (&lp, "LP")] {
            let summary = Summary::from_file(file, &label, priority, peak, options.seconds)?;
            summary.print();
            output.serialize(&summary)?;
        }
        output.flush()?;
    }
    Ok(())
}
