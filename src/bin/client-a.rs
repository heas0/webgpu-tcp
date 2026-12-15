use clap::Parser;
use gpu_scheduler::client::{self, ClientOptions, Load};

/// Client A: periodic high-priority vector additions.
#[derive(Parser)]
struct Args {
    #[command(flatten)]
    options: ClientOptions,
    #[arg(long, default_value_t = 5, value_parser = clap::value_parser!(u64).range(1..=10000))]
    interval_ms: u64,
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    client::run(
        args.options,
        Load::Interactive {
            interval_ms: args.interval_ms,
        },
    )
}
