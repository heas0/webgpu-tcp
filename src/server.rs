use std::{
    collections::HashSet,
    io::Write,
    net::{Ipv4Addr, Shutdown, TcpListener, TcpStream},
    sync::{
        Arc,
        mpsc::{self, SyncSender},
    },
    thread,
    time::{Duration, Instant},
};

use crate::{
    gpu::GpuExecutorState,
    protocol::{MAX_PENDING, read_frame, write_frame},
    scheduler::{self, Job, Policy},
    task::{TaskRequest, TaskResponse},
};
use anyhow::{Result, bail, ensure};

const MAX_CLIENTS: usize = 4;

fn session(mut stream: TcpStream, jobs: SyncSender<Job>) -> Result<()> {
    stream.set_nodelay(true)?;
    stream.set_write_timeout(Some(Duration::from_secs(30)))?;
    let mut writer = stream.try_clone()?;
    let (reply, replies) = mpsc::channel::<TaskResponse>();
    let (ack, written) = mpsc::channel();
    thread::scope(|scope| {
        scope.spawn(move || {
            for response in replies {
                if write_frame(&mut writer, &response).is_err() {
                    let _ = writer.shutdown(Shutdown::Both);
                    break;
                }
                let _ = ack.send(response.task_id);
            }
        });
        // Release credit only after writing the entire response. This also
        // bounds queued replies if a client stops reading.
        let mut pending = HashSet::new();
        let mut read_requests = move || -> Result<()> {
            loop {
                if pending.len() == MAX_PENDING {
                    pending.remove(&written.recv()?);
                }
                let Some(task): Option<TaskRequest> = read_frame(&mut stream)? else {
                    break;
                };
                for id in written.try_iter() {
                    pending.remove(&id);
                }
                ensure!(
                    pending.insert(task.task_id),
                    "duplicate outstanding task_id"
                );
                if let Err(e) = task.validate() {
                    reply.send(TaskResponse::error(task.task_id, e))?;
                    continue;
                }
                jobs.send(Job {
                    task,
                    enqueued: Instant::now(),
                    reply: reply.clone(),
                })
                .map_err(|_| anyhow::anyhow!("scheduler stopped"))?;
            }
            Ok(())
        };
        read_requests()
    })
}

pub fn serve(port: u16, policy: Policy) -> Result<()> {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, port))?;
    let mut gpu = GpuExecutorState::new()?;
    eprintln!("{} | {} | {policy}", gpu.adapter, listener.local_addr()?);
    let (tx, rx) = mpsc::sync_channel(MAX_PENDING);
    thread::spawn(move || {
        let sessions = Arc::new(());
        for stream in listener.incoming() {
            let stream = match stream {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("accept: {e}");
                    continue;
                }
            };
            if Arc::strong_count(&sessions) > MAX_CLIENTS {
                continue;
            }
            let lease = sessions.clone();
            let jobs = tx.clone();
            thread::spawn(move || {
                if let Err(e) = session(stream, jobs) {
                    eprintln!("client disconnected: {e}");
                }
                drop(lease);
            });
        }
    });
    scheduler::run(&mut gpu, policy, rx)?;
    Ok(())
}

// A private benchmark listener accepts exactly two clients. The one-byte
// barrier is outside the normal framed protocol, before either clock starts.
pub fn serve_pair(
    gpu: &mut GpuExecutorState,
    policy: Policy,
    listener: TcpListener,
) -> Result<usize> {
    listener.set_nonblocking(true)?;
    let mut clients = Vec::new();
    let start = Instant::now();
    while clients.len() < 2 {
        match listener.accept() {
            Ok((s, _)) => {
                s.set_nonblocking(false)?;
                s.set_read_timeout(Some(Duration::from_secs(30)))?;
                clients.push(s);
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                if start.elapsed() > Duration::from_secs(10) {
                    bail!("client start timeout");
                }
                thread::sleep(Duration::from_millis(2));
            }
            Err(e) => return Err(e.into()),
        }
    }
    drop(listener);
    let (tx, rx) = mpsc::sync_channel(MAX_PENDING);
    thread::scope(|scope| {
        let mut handles = Vec::new();
        for mut stream in clients {
            stream.write_all(&[1])?;
            let jobs = tx.clone();
            handles.push(scope.spawn(move || session(stream, jobs)));
        }
        drop(tx);
        let peak = scheduler::run(gpu, policy, rx)?;
        for h in handles {
            h.join().expect("client handler panicked")?;
        }
        Ok(peak)
    })
}
