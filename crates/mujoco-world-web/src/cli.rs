use crate::{export, server};
use clap::{Parser, Subcommand, ValueEnum};
use std::{net::IpAddr, path::PathBuf};

#[derive(Parser)]
#[command(about = "Run the WebGPU viewer or export a standalone site")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Clone, Copy, ValueEnum)]
pub enum Format {
    Mjb,
    Mjz,
}

#[derive(Subcommand)]
enum Command {
    /// Compile local sources and serve the viewer
    Serve {
        #[arg(long, default_value = ".")]
        root: PathBuf,
        #[arg(long, default_value = "127.0.0.1")]
        ip: IpAddr,
        #[arg(long, default_value_t = 8000)]
        port: u16,
        /// Additional hostname allowed to access the server (repeatable)
        #[arg(long)]
        host: Vec<String>,
        #[arg(long, default_value_t = 0)]
        task_seed: u64,
    },
    /// Write a self-contained static site
    Export {
        world_dir: PathBuf,
        output_dir: PathBuf,
        #[arg(long, value_enum, default_value = "mjb")]
        format: Format,
        #[arg(long, default_value_t = 0)]
        task_seed: u64,
    },
}

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

pub fn run() -> Result<()> {
    if std::env::args_os().len() == 1 && std::env::var_os("DIOXUS_DEVSERVER_PORT").is_some() {
        let ip = std::env::var("IP")?.parse()?;
        let port = std::env::var("PORT")?.parse()?;
        return tokio::runtime::Runtime::new()?.block_on(server::serve(
            std::env::current_dir()?,
            ip,
            port,
            vec![],
            0,
        ));
    }
    match Cli::parse().command {
        Command::Serve {
            root,
            ip,
            port,
            host,
            task_seed,
        } => {
            tokio::runtime::Runtime::new()?.block_on(server::serve(root, ip, port, host, task_seed))
        }
        Command::Export {
            world_dir,
            output_dir,
            format,
            task_seed,
        } => {
            export::write(&world_dir, &output_dir, format, task_seed)?;
            println!("{}", output_dir.join("index.html").display());
            Ok(())
        }
    }
}
