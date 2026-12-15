use std::{
    collections::HashMap,
    io::Read,
    net::{Ipv4Addr, Shutdown, TcpStream},
    path::PathBuf,
    sync::mpsc::{self, TryRecvError},
    thread,
    time::{Duration, Instant},
};

use anyhow::{Context, Result, ensure};
use clap::Args;

use crate::{
    metrics::{Sample, Summary},
    protocol::{DEFAULT_PORT, MAX_PENDING, read_frame, write_frame},
    task::{Priority, TaskResponse},
    workloads::{addition, background, verify},
};

#[derive(Args)]
pub struct ClientOptions {
    #[arg(long, default_value_t = DEFAULT_PORT)]
    pub port: u16,
    /// Duration of the request stream, excluding final drain.
    #[arg(long, default_value_t = 10, value_parser = clap::value_parser!(u64).range(1..=3600))]
    pub seconds: u64,
    /// Save one CSV row per response.
    #[arg(long)]
    pub output: Option<PathBuf>,
    #[arg(long, hide = true)]
    pub sync_start: bool,
}

pub enum Load {
    Interactive { interval_ms: u64 },
    Background { iterations: u32, window: usize },
}

pub fn run(options: ClientOptions, load: Load) -> Result<()> {
    let mut stream = TcpStream::connect((Ipv4Addr::LOCALHOST, options.port))?;
    stream.set_nodelay(true)?;
    stream.set_read_timeout(Some(Duration::from_secs(30)))?;
    stream.set_write_timeout(Some(Duration::from_secs(30)))?;
    if options.sync_start {
        let mut signal = [0];
        stream.read_exact(&mut signal)?;
        ensure!(signal == [1], "invalid start signal");
    }
    let mut reader = stream.try_clone()?;
    let data = thread::scope(|scope| {
        let (tx, rx) = mpsc::channel();
        scope.spawn(move || {
            loop {
                // Record completion at decode time, independent of CPU verification.
                let response = read_frame::<_, TaskResponse>(&mut reader);
                let received = Instant::now();
                let done = !matches!(response, Ok(Some(_)));
                if tx.send((response, received)).is_err() || done {
                    break;
                }
            }
        });
        let result = measure(&mut stream, rx, &load, options.seconds);
        let _ = stream.shutdown(Shutdown::Both);
        result
    })?;
    if let Some(path) = options.output {
        let mut writer = csv::Writer::from_path(path)?;
        for row in &data {
            writer.serialize(row)?;
        }
        writer.flush()?;
    }
    if !options.sync_start {
        let label = match load {
            Load::Interactive { .. } => "HP",
            Load::Background { .. } => "LP",
        };
        let s = Summary::new(&data, "server", label, 0, options.seconds)?;
        println!(
            "{label} n={} mean={:.1} us p50={} us p95={} us p99={} us throughput={:.1}/s",
            s.samples, s.mean_us, s.p50_us, s.p95_us, s.p99_us, s.tasks_per_s
        );
    }
    Ok(())
}

type Received = (std::io::Result<Option<TaskResponse>>, Instant);

fn measure(
    stream: &mut TcpStream,
    rx: mpsc::Receiver<Received>,
    load: &Load,
    seconds: u64,
) -> Result<Vec<Sample>> {
    let (priority, interval, iterations, window) = match *load {
        Load::Interactive { interval_ms } => (
            Priority::High,
            Duration::from_millis(interval_ms),
            0,
            MAX_PENDING,
        ),
        Load::Background { iterations, window } => {
            (Priority::Low, Duration::ZERO, iterations, window)
        }
    };
    ensure!(
        (1..=MAX_PENDING).contains(&window),
        "window must be 1..={MAX_PENDING}"
    );
    let mut pending = HashMap::new();
    let mut data = Vec::new();
    let mut next_id = 1;
    let start = Instant::now();
    let deadline = start + Duration::from_secs(seconds);
    let mut next_send = start;
    loop {
        let now = Instant::now();
        let can_send = now < deadline && pending.len() < window;
        if can_send && now >= next_send {
            let task = match priority {
                Priority::High => addition(next_id),
                Priority::Low => background(next_id, iterations),
            };
            pending.insert(next_id, Instant::now());
            write_frame(&mut *stream, &task)?;
            next_id += 1;
            next_send += interval;
            continue;
        }
        if pending.is_empty() && now >= deadline {
            break;
        }
        let (response, received) = if can_send {
            // The reader timestamps each response independently. Use the sleep
            // timer for pacing: a channel timeout can round up to a Windows tick.
            match rx.try_recv() {
                Err(TryRecvError::Empty) => {
                    thread::sleep(
                        next_send
                            .min(deadline)
                            .saturating_duration_since(Instant::now()),
                    );
                    continue;
                }
                value => value?,
            }
        } else {
            rx.recv()?
        };
        let response = response?.context("server closed before answering")?;
        let id = response.task_id;
        let sent = pending
            .remove(&id)
            .context("unexpected or duplicate task_id")?;
        verify(priority, id, iterations, &response.result?)?;
        let m = response.metrics;
        data.push(Sample {
            task_id: id,
            start_us: (sent - start).as_micros() as u64,
            latency_us: (received - sent).as_micros() as u64,
            queue_wait_us: m.queue_wait_us,
            prepare_us: m.prepare_us,
            submit_to_map_us: m.submit_to_map_us,
            readback_us: m.readback_us,
            compute_ns: m.compute_ns,
        });
    }
    Ok(data)
}
