use anyhow::{Context, Result, ensure};
use clap::{Parser, ValueEnum};
use gpu_scheduler::{
    gaussian,
    mipmap::next_level,
    protocol::{DEFAULT_PORT, read_frame, write_frame},
    task::{Priority, TaskResponse},
};
use std::{
    fs::File,
    net::{Ipv4Addr, TcpStream},
    path::PathBuf,
    time::{Duration, Instant},
};

#[derive(Clone, Copy, ValueEnum)]
enum Class {
    Hp,
    Lp,
}

/// Downsample a PNG or JPEG, or blur it at the original resolution.
#[derive(Parser)]
struct Args {
    input: PathBuf,
    /// New PNG file. Existing files are never overwritten.
    output: PathBuf,
    #[arg(long, default_value_t = 1, value_parser=clap::value_parser!(u32).range(1..=31))]
    levels: u32,
    /// Gaussian radius in pixels. Replaces mipmap generation.
    #[arg(long, conflicts_with="levels", value_parser=clap::value_parser!(u32).range(1..=32))]
    radius: Option<u32>,
    #[arg(long, value_enum, default_value = "lp")]
    priority: Class,
    #[arg(long, default_value_t = DEFAULT_PORT)]
    port: u16,
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(
        args.output
            .extension()
            .is_some_and(|s| s.eq_ignore_ascii_case("png")),
        "output must be a PNG"
    );
    ensure!(!args.output.try_exists()?, "output already exists");
    let mut pixels = image::open(&args.input)?.into_rgba8();
    let (w, h) = pixels.dimensions();
    ensure!(
        args.radius.is_some() || args.levels <= w.max(h).ilog2(),
        "too many levels for {w}x{h}"
    );
    let priority = match args.priority {
        Class::Hp => Priority::High,
        Class::Lp => Priority::Low,
    };
    let mut stream = TcpStream::connect((Ipv4Addr::LOCALHOST, args.port))
        .context("start gpu-scheduler serve first")?;
    stream.set_nodelay(true)?;
    stream.set_read_timeout(Some(Duration::from_secs(60)))?;
    stream.set_write_timeout(Some(Duration::from_secs(60)))?;
    let mut id = 1;
    let mut compute_ns = Some(0u64);
    let start = Instant::now();
    let mut dispatch = |task| -> Result<TaskResponse> {
        write_frame(&mut stream, &task)?;
        let response: TaskResponse =
            read_frame(&mut stream)?.context("scheduler closed connection")?;
        compute_ns = compute_ns
            .zip(response.metrics.compute_ns)
            .map(|(a, b)| a + b);
        Ok(response)
    };
    if let Some(radius) = args.radius {
        pixels = gaussian::blur(&pixels, priority, radius, &mut id, dispatch)?;
    } else {
        for _ in 0..args.levels {
            pixels = next_level(&pixels, priority, &mut id, &mut dispatch)?;
        }
    }
    let elapsed = start.elapsed();
    pixels.write_to(
        &mut File::create_new(&args.output)?,
        image::ImageFormat::Png,
    )?;
    println!(
        "{w}x{h} -> {}x{} | {:?} | {} tasks | elapsed {elapsed:?} | GPU {} | {}",
        pixels.width(),
        pixels.height(),
        priority,
        id - 1,
        compute_ns.map_or_else(|| "n/a".into(), |ns| format!("{:.3} ms", ns as f64 / 1e6)),
        args.output.display()
    );
    Ok(())
}
