mod args;
mod device;
#[cfg(feature = "gpu")]
mod gpus;
mod inspect;
#[cfg(feature = "gpu")]
mod run;
#[cfg(feature = "gpu")]
mod serve;

use std::{error, fmt};

#[cfg(feature = "gpu")]
use zengpu::hal::GpuError;
#[cfg(feature = "gpu")]
use zetna::chat::ChatError;
use zetna::gguf::GgufError;
#[cfg(feature = "gpu")]
use zetna::gpu::GpuModelError;
#[cfg(feature = "gpu")]
use zetna::server::ServerError;
#[cfg(feature = "gpu")]
use zetna::tokenizer::TokenizerError;

const USAGE: &str = "usage: zetna <command> [flags]";

/// Name, one-line description and entry point of each command.
type Command = (
    &'static str,
    &'static str,
    fn(&[String]) -> Result<(), CliError>,
);

const COMMANDS: &[Command] = &[
    ("device", device::ABOUT, device::main),
    ("inspect", inspect::ABOUT, inspect::main),
    #[cfg(feature = "gpu")]
    ("run", run::ABOUT, run::main),
    #[cfg(feature = "gpu")]
    ("serve", serve::ABOUT, serve::main),
];

#[derive(Debug)]
pub enum CliError {
    UnknownCommand(String),
    UnknownFlag(&'static str, String),
    Missing(&'static str, &'static str),
    #[cfg(feature = "gpu")]
    MissingValue(&'static str, &'static str),
    #[cfg(feature = "gpu")]
    BadNumber(&'static str, &'static str, String),
    Gguf(GgufError),
    #[cfg(feature = "gpu")]
    Tokenizer(TokenizerError),
    #[cfg(feature = "gpu")]
    Gpu(GpuError),
    #[cfg(feature = "gpu")]
    NoDevice,
    #[cfg(feature = "gpu")]
    Device(String),
    #[cfg(feature = "gpu")]
    Backend(String),
    #[cfg(feature = "gpu")]
    BadBackend(String),
    #[cfg(feature = "gpu")]
    BadHeadGpu(String),
    #[cfg(feature = "gpu")]
    BadKvFormat(String),
    #[cfg(feature = "gpu")]
    Model(GpuModelError),
    #[cfg(feature = "gpu")]
    Chat(ChatError),
    #[cfg(feature = "gpu")]
    Server(ServerError),
}

impl fmt::Display for CliError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CliError::UnknownCommand(c) => {
                write!(f, "unknown command {c:?}, see `zetna help`")
            }
            CliError::UnknownFlag(cmd, flag) => {
                write!(f, "{cmd}: unknown flag {flag:?}, see `zetna {cmd} --help`")
            }
            CliError::Missing(cmd, what) => {
                write!(f, "{cmd}: missing {what}, see `zetna {cmd} --help`")
            }
            #[cfg(feature = "gpu")]
            CliError::MissingValue(cmd, flag) => {
                write!(f, "{cmd}: {flag} needs a value, see `zetna {cmd} --help`")
            }
            #[cfg(feature = "gpu")]
            CliError::BadNumber(cmd, flag, v) => write!(f, "{cmd}: {flag} {v:?} is not a number"),
            CliError::Gguf(e) => write!(f, "{e}"),
            #[cfg(feature = "gpu")]
            CliError::Tokenizer(e) => write!(f, "{e}"),
            #[cfg(feature = "gpu")]
            CliError::Gpu(e) => write!(f, "gpu: {e}"),
            #[cfg(feature = "gpu")]
            CliError::NoDevice => write!(f, "no gpu found"),
            #[cfg(feature = "gpu")]
            CliError::Device(e) => write!(f, "--device: {e}"),
            #[cfg(feature = "gpu")]
            CliError::Backend(e) => write!(f, "--backend: {e}"),
            #[cfg(feature = "gpu")]
            CliError::BadBackend(b) => {
                write!(f, "{b:?} is not a backend (auto, hip, cuda, vulkan)")
            }
            #[cfg(feature = "gpu")]
            CliError::BadHeadGpu(s) => write!(f, "{s:?} is not 0, 1, split or auto"),
            #[cfg(feature = "gpu")]
            CliError::BadKvFormat(v) => write!(f, "{v:?} is not a kv format (f16, k8v8, k8v4)"),
            #[cfg(feature = "gpu")]
            CliError::Model(e) => write!(f, "{e}"),
            #[cfg(feature = "gpu")]
            CliError::Chat(e) => write!(f, "{e}"),
            #[cfg(feature = "gpu")]
            CliError::Server(e) => write!(f, "{e}"),
        }
    }
}

impl error::Error for CliError {
    fn source(&self) -> Option<&(dyn error::Error + 'static)> {
        match self {
            CliError::Gguf(e) => Some(e),
            _ => None,
        }
    }
}

impl From<GgufError> for CliError {
    fn from(e: GgufError) -> Self {
        CliError::Gguf(e)
    }
}

pub fn run(args: &[String]) -> Result<(), CliError> {
    let Some((name, rest)) = args.split_first() else {
        return help(USAGE, None);
    };
    match name.as_str() {
        "help" | "--help" | "-h" => help(USAGE, None),
        "--version" | "-V" => {
            println!("zetna {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        name => match COMMANDS.iter().find(|c| c.0 == name) {
            Some((_, _, main)) => main(rest),
            None => Err(CliError::UnknownCommand(name.to_string())),
        },
    }
}

/// Prints `usage`, then the `extra` flag group, or the command list for the
/// top-level usage.
fn help(usage: &str, extra: Option<&str>) -> Result<(), CliError> {
    println!("{usage}");
    match extra {
        Some(extra) => println!("\n{extra}"),
        None if usage == USAGE => {
            println!("\ncommands:");
            for (name, about, _) in COMMANDS {
                println!("  {name:<10} {about}");
            }
            println!("\nrun `zetna <command> --help` for its flags");
        }
        None => {}
    }
    Ok(())
}

fn human(bytes: u64) -> String {
    const UNITS: [(&str, u64); 3] = [("GiB", 1 << 30), ("MiB", 1 << 20), ("KiB", 1 << 10)];
    for (unit, size) in UNITS {
        if bytes >= size {
            return format!("{:.1} {unit}", bytes as f64 / size as f64);
        }
    }
    format!("{bytes} B")
}
