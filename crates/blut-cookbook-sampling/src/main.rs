//! blut-sampling binary — registers the sampling cookbook and hands off to
//! the BLUT CLI.

/// Stack for the thread that drives the CLI, as in `blut-core`: a debug build
/// overflows Windows' 1 MiB main thread before any stage starts.
const CLI_STACK_BYTES: usize = 8 * 1024 * 1024;

fn main() -> anyhow::Result<()> {
    let cli = std::thread::Builder::new()
        .name("blut-cli".into())
        .stack_size(CLI_STACK_BYTES)
        .spawn(|| -> anyhow::Result<()> {
            let runtime = tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()?;
            runtime.block_on(blut::cli::run(blut_cookbook_sampling::registry()))
        })?;
    cli.join()
        .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
}
