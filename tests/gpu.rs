use anyhow::{Context, Result, ensure};
use gpu_scheduler::{
    gpu::GpuExecutorState,
    protocol::{read_frame, write_frame},
    server,
    task::{Priority, TaskError, TaskResponse},
    workloads::{addition, background, verify},
};
use std::{
    io::Read,
    net::{Ipv4Addr, TcpListener, TcpStream},
    thread,
    time::Duration,
};

#[test]
#[ignore = "requires a physical GPU"]
fn two_clients_isolate_bad_requests_and_reuse_ids() -> Result<()> {
    let mut gpu = GpuExecutorState::new()?;
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))?;
    let address = listener.local_addr()?;
    let client = |high: bool| -> Result<()> {
        let mut stream = TcpStream::connect(address)?;
        stream.set_read_timeout(Some(Duration::from_secs(10)))?;
        stream.read_exact(&mut [0])?;
        let mut bad = addition(0);
        if high {
            bad.wgsl_source = "this is not a shader".into();
        } else {
            bad.output_size = 3;
        }
        write_frame(&mut stream, &bad)?;
        for id in 1..=4 {
            let task = if high {
                addition(id)
            } else {
                background(id, 256)
            };
            write_frame(&mut stream, &task)?;
        }
        let mut seen = [false; 5];
        for _ in 0..5 {
            let r: TaskResponse = read_frame(&mut stream)?.context("unexpected EOF")?;
            let id = r.task_id as usize;
            ensure!(id < 5 && !seen[id], "unknown or duplicate ID");
            seen[id] = true;
            match (id, high) {
                (0, true) => assert!(matches!(r.result, Err(TaskError::ShaderCompilation(_)))),
                (0, false) => assert!(matches!(r.result, Err(TaskError::Validation(_)))),
                _ => verify(
                    if high { Priority::High } else { Priority::Low },
                    r.task_id,
                    256,
                    &r.result?,
                )?,
            }
        }
        Ok(())
    };
    thread::scope(|scope| -> Result<()> {
        let a = scope.spawn(|| client(true));
        let b = scope.spawn(|| client(false));
        let peak = server::serve_pair(&mut gpu, "1".parse().unwrap(), listener)?;
        a.join().unwrap()?;
        b.join().unwrap()?;
        assert_eq!(peak, 1);
        Ok(())
    })
}

#[test]
#[ignore = "requires a physical GPU"]
fn explicit_layout_and_cache_include_entry_point() -> Result<()> {
    let mut gpu = GpuExecutorState::new()?;
    let mut task = addition(42);
    task.output_size = 4;
    task.workgroups = [1, 1, 1];
    task.wgsl_source = "
        @group(0) @binding(2) var<storage, read_write> output: u32;
        @compute @workgroup_size(1) fn one() { output = 1u; }
        @compute @workgroup_size(1) fn two() { output = 2u; }
    "
    .into();
    task.entry_point = None;
    assert!(gpu.execute(&task).is_err());
    for (name, expected) in [("one", 1u32), ("two", 2), ("one", 1)] {
        task.entry_point = Some(name.into());
        let r = gpu.execute(&task)?;
        assert_eq!(r.result?, expected.to_le_bytes());
    }
    task.input_buffers.clear();
    assert!(gpu.execute(&task).is_err());
    let task = addition(100);
    verify(task.priority, task.task_id, 0, &gpu.execute(&task)?.result?)?;
    Ok(())
}
