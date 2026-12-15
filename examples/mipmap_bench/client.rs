use std::{
    collections::{HashMap, HashSet},
    io::Read,
    net::{Ipv4Addr, Shutdown, TcpStream},
    path::Path,
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};

use anyhow::{Result, ensure};
use gpu_scheduler::{
    metrics::Sample,
    mipmap::{Tile, tiles},
    protocol::{read_frame, write_frame},
    task::{Priority, TaskRequest, TaskResponse},
};
use image::{GenericImage, RgbaImage};
use serde::{Deserialize, Serialize};

const WINDOW: usize = 16;
const PERIOD: Duration = Duration::from_millis(50);

#[derive(Serialize, Deserialize)]
pub struct Frame {
    pub image_id: usize,
    pub start_us: u64,
    pub latency_us: u64,
    pub tiles: usize,
}

struct Received {
    times: Vec<(usize, Instant, gpu_scheduler::task::TaskMetrics)>,
    frames: Vec<(usize, Instant)>,
    first: RgbaImage,
}

fn receive(
    mut stream: TcpStream,
    layout: &[Tile],
    side: u32,
    credit: mpsc::Sender<()>,
) -> Result<Received> {
    let mut times = Vec::new();
    let mut frames = Vec::new();
    let mut seen = HashSet::new();
    let mut partial = HashMap::new();
    let mut first = None;
    while let Some(reply) = read_frame::<_, TaskResponse>(&mut stream)? {
        let received = Instant::now();
        let id = usize::try_from(reply.task_id)?;
        ensure!(id > 0 && seen.insert(id), "unexpected response ID {id}");
        let index = id - 1;
        let frame = index / layout.len();
        let tile = &layout[index % layout.len()];
        let bytes = reply.result?;
        ensure!(
            bytes.len() == tile.task.output_size as usize,
            "wrong output size"
        );
        times.push((index, received, reply.metrics));
        let _ = credit.send(());
        let (output, count) = partial
            .entry(frame)
            .or_insert_with(|| (RgbaImage::new(side, side), 0));
        let part = RgbaImage::from_raw(tile.width, tile.height, bytes).unwrap();
        output.copy_from(&part, tile.x, tile.y)?;
        *count += 1;
        if *count == layout.len() {
            frames.push((frame, Instant::now()));
            let (image, _) = partial.remove(&frame).unwrap();
            if let Some(reference) = &first {
                ensure!(
                    &image == reference,
                    "image {} differs from first result",
                    frame + 1
                );
            } else {
                first = Some(image);
            }
        }
    }
    ensure!(partial.is_empty() && first.is_some(), "missing frame data");
    Ok(Received {
        times,
        frames,
        first: first.unwrap(),
    })
}

fn send(
    mut stream: &TcpStream,
    requests: &mut [TaskRequest],
    hp: bool,
    start: Instant,
    seconds: u64,
    credit: mpsc::Receiver<()>,
) -> Result<Vec<Instant>> {
    let mut sent = Vec::new();
    let deadline = start + Duration::from_secs(seconds);
    let mut due = start;
    loop {
        if hp && due >= deadline {
            break;
        }
        if hp && due > Instant::now() {
            thread::sleep(due.saturating_duration_since(Instant::now()));
        }
        for (i, req) in requests.iter_mut().enumerate() {
            if sent.len() >= WINDOW {
                credit.recv()?;
            }
            // Stop admitting new images at the deadline. Drain the last image intact.
            if i == 0 && Instant::now() >= deadline {
                return Ok(sent);
            }
            req.task_id = sent.len() as u64 + 1;
            sent.push(Instant::now());
            write_frame(&mut stream, req)?;
        }
        due += PERIOD;
    }
    Ok(sent)
}

pub fn run(
    dir: &Path,
    label: &str,
    hp: bool,
    port: u16,
    seconds: u64,
    radius: Option<u32>,
) -> Result<()> {
    let (class, priority) = if hp {
        ("hp", Priority::High)
    } else {
        ("lp", Priority::Low)
    };
    let input = image::open(dir.join(format!("{class}.png")))?.into_rgba8();
    let (side, layout): (_, Vec<_>) = match radius {
        Some(r) => (
            input.width(),
            gpu_scheduler::gaussian::tiles(&input, priority, r, 1)?.collect(),
        ),
        None => (input.width() / 2, tiles(&input, priority, 1).collect()),
    };
    drop(input);
    for tile in &layout {
        tile.task.validate()?;
    }
    let mut requests: Vec<_> = layout.iter().map(|t| t.task.clone()).collect();
    let mut stream = TcpStream::connect((Ipv4Addr::LOCALHOST, port))?;
    stream.set_nodelay(true)?;
    stream.set_read_timeout(Some(Duration::from_secs(30)))?;
    stream.set_write_timeout(Some(Duration::from_secs(30)))?;
    let reader = stream.try_clone()?;
    let (tx, rx) = mpsc::channel();
    let (start, sent, received) = thread::scope(|scope| -> Result<_> {
        let handle = scope.spawn(|| receive(reader, &layout, side, tx));
        let mut signal = [0];
        stream.read_exact(&mut signal)?;
        ensure!(signal == [1], "invalid start signal");
        let start = Instant::now();
        let sent = send(&stream, &mut requests, hp, start, seconds, rx);
        stream.shutdown(Shutdown::Write)?;
        let received = handle.join().unwrap()?;
        Ok((start, sent?, received))
    })?;
    ensure!(
        received.times.len() == sent.len() && received.frames.len() * layout.len() == sent.len(),
        "not all tasks were completed"
    );
    let prefix = format!("{label}-{class}");
    let mut tasks = csv::Writer::from_path(dir.join(format!("{prefix}-tasks.csv")))?;
    for (index, done, m) in received.times {
        ensure!(index < sent.len(), "unknown ID");
        tasks.serialize(Sample {
            task_id: index as u64 + 1,
            start_us: (sent[index] - start).as_micros() as u64,
            latency_us: (done - sent[index]).as_micros() as u64,
            queue_wait_us: m.queue_wait_us,
            prepare_us: m.prepare_us,
            submit_to_map_us: m.submit_to_map_us,
            readback_us: m.readback_us,
            compute_ns: m.compute_ns,
        })?;
    }
    tasks.flush()?;
    let mut frames = csv::Writer::from_path(dir.join(format!("{prefix}-images.csv")))?;
    for (index, done) in received.frames {
        let begin = sent[index * layout.len()];
        frames.serialize(Frame {
            image_id: index + 1,
            start_us: (begin - start).as_micros() as u64,
            latency_us: (done - begin).as_micros() as u64,
            tiles: layout.len(),
        })?;
    }
    frames.flush()?;
    let path = dir.join(format!("{class}-result.png"));
    if path.exists() {
        ensure!(
            image::open(path)?.into_rgba8() == received.first,
            "different output across policies"
        );
    } else {
        received.first.save(path)?;
    }
    Ok(())
}
