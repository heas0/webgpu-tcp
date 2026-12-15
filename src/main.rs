mod bench;

use anyhow::Result;
use clap::{Parser, Subcommand};
use gpu_scheduler::{
    gpu::GpuExecutorState,
    protocol::DEFAULT_PORT,
    scheduler::Policy,
    server,
    workloads::{addition, background, verify},
};

#[derive(Parser)]
#[command(about = "Local WGSL task scheduler with in-flight throttling")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Run two different kernels locally and check their outputs on the CPU.
    Check,
    /// Listen for postcard requests on 127.0.0.1.
    Serve {
        /// fifo, unlimited (priority without K), or a positive K.
        #[arg(long, default_value = "2")]
        policy: Policy,
        #[arg(long, default_value_t = DEFAULT_PORT)]
        port: u16,
    },
    /// Warm up and compare five policies with two independent clients.
    Bench(bench::Options),
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Serve { policy, port } => server::serve(port, policy),
        Command::Bench(options) => bench::run(options),
        Command::Check => {
            let mut gpu = GpuExecutorState::new()?;
            println!("{}", gpu.adapter);
            for task in [addition(1), background(2, 8192)] {
                let response = gpu.execute(&task)?;
                verify(task.priority, task.task_id, 8192, &response.result?)?;
                println!("{:?} CPU check OK, {:?}", task.priority, response.metrics);
            }
            Ok(())
        }
    }
}
