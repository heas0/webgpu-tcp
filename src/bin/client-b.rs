use clap::Parser;
use gpu_scheduler::client::{self, ClientOptions, Load};

/// Client B: keep a window of low-priority compute jobs outstanding.
#[derive(Parser)]
struct Args {
    #[command(flatten)]
    options: ClientOptions,
    #[arg(long, default_value_t = 8192, value_parser = clap::value_parser!(u32).range(1..=65536))]
    iterations: u32,
    #[arg(long, default_value_t = 16)]
    window: usize,
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    client::run(
        args.options,
        Load::Background {
            iterations: args.iterations,
            window: args.window,
        },
    )
}
