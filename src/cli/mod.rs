mod device;
#[cfg(feature = "gpu")]
mod gpus;
mod inspect;
#[cfg(feature = "gpu")]
mod run;
#[cfg(feature = "gpu")]
mod serve;

#[cfg(feature = "gpu")]
use std::path::Path;
use std::{error, fmt};

#[cfg(feature = "gpu")]
use zengpu::hal::GpuError;
#[cfg(feature = "gpu")]
use zetna::chat::ChatError;
#[cfg(feature = "gpu")]
use zetna::generate::DRAFT_DEPTH;
use zetna::gguf::GgufError;
#[cfg(feature = "gpu")]
use zetna::gpu::{GpuModelError, HeadGpu, KvFormat};
#[cfg(feature = "gpu")]
use zetna::server::ServerError;
#[cfg(feature = "gpu")]
use zetna::tokenizer::TokenizerError;

const USAGE: &str = "usage:
  zetna device                  list GPUs, their backends and memory
          [--json]              same facts as json
  zetna inspect <file.gguf>     show model metadata and tensor sizes
          [--tensors]           also list every tensor
  zetna run <file.gguf> <prompt> greedy generate on gpu
          [--tokens N]          tokens to generate (default 128)
          [--head-gpu 0|1|split|auto]   output head on the first or last gpu, or split, default auto
          [--kv-format F]       kv cache format: f16 (default), k8v8, k8v4
          [--backend B]         auto (default, first ready on the picked gpus), hip, cuda, vulkan
          [--device N[,M...]]   gpus by zetna device index, in stage order, default all of the backend
  zetna serve <file.gguf>       OpenAI-compatible server
          [--host H] [--port P]         default 127.0.0.1, 1235
          [--ctx N] [--parallel N]      tokens per sequence and sequences, default 32768, 4
          [--kv N]                      kv cache tokens shared by all sequences, default all free vram
          [--kv-format F]               kv cache format: f16 (default); k8v8 is int8 keys and values with f16 scales per 32, about 1.9x tokens; k8v4 is int8 keys and int4 values, about 2.5x tokens
          [--draft N]                   tokens the mtp head drafts per pass for one or two
                                        replies, 0 to 3, default 3
          [--no-draft]                  same as --draft 0
          [--head-gpu 0|1|split|auto]   output head on the first or last gpu, or its
                                        vocabulary split across both, default auto (1)
          [--backend B]                 auto (default, first ready on the picked gpus), hip,
                                        cuda, vulkan (zetna kernels not ported yet)
          [--device N[,M...]]           gpus by zetna device index, in stage order, e.g. 1
                                        or 0,1, default all of the backend
          [--stats-log PATH]            append one json line per finished request: token
                                        counts, cached prefix, drafts, prefill and decode ms,
                                        generated token ids; never prompt or reply text";

#[derive(Debug)]
pub enum CliError {
    UnknownCommand(String),
    UnknownFlag(String),
    MissingArgument(&'static str),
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
    BadNumber(String),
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
            CliError::UnknownCommand(c) => write!(f, "unknown command {c:?}\n{USAGE}"),
            CliError::UnknownFlag(c) => write!(f, "unknown flag {c:?}\n{USAGE}"),
            CliError::MissingArgument(a) => write!(f, "missing {a}\n{USAGE}"),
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
            CliError::BadNumber(n) => write!(f, "{n:?} is not a number"),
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

#[cfg(feature = "gpu")]
fn parse_head_gpu(v: &str) -> Result<HeadGpu, CliError> {
    match v {
        "auto" => Ok(HeadGpu::Auto),
        "0" => Ok(HeadGpu::First),
        "1" => Ok(HeadGpu::Last),
        "split" => Ok(HeadGpu::Split),
        other => Err(CliError::BadHeadGpu(other.to_string())),
    }
}

pub fn run(args: &[String]) -> Result<(), CliError> {
    let Some((command, rest)) = args.split_first() else {
        println!("{USAGE}");
        return Ok(());
    };
    match command.as_str() {
        "device" => {
            let mut json = false;
            for arg in rest {
                match arg.as_str() {
                    "--json" => json = true,
                    other => return Err(CliError::UnknownFlag(other.to_string())),
                }
            }
            device::run(json);
            Ok(())
        }
        "inspect" => {
            let mut path = None;
            let mut tensors = false;
            for arg in rest {
                match arg.as_str() {
                    "--tensors" => tensors = true,
                    flag if flag.starts_with("--") => {
                        return Err(CliError::UnknownFlag(flag.to_string()));
                    }
                    file => path = Some(file),
                }
            }
            let path = path.ok_or(CliError::MissingArgument("GGUF file path"))?;
            inspect::run(path, tensors)
        }
        #[cfg(feature = "gpu")]
        "run" => {
            let mut positional = Vec::new();
            let mut tokens = 128;
            let mut head = HeadGpu::Auto;
            let mut format = KvFormat::F16;
            let mut pick = None;
            let mut backend = None;
            let mut it = rest.iter();
            while let Some(arg) = it.next() {
                match arg.as_str() {
                    "--backend" => {
                        let v = it
                            .next()
                            .ok_or(CliError::MissingArgument("--backend value"))?;
                        backend = gpus::parse_backend(v)?;
                    }
                    "--device" => {
                        let v = it
                            .next()
                            .ok_or(CliError::MissingArgument("--device value"))?;
                        pick = Some(gpus::parse(v)?);
                    }
                    "--tokens" => {
                        let n = it
                            .next()
                            .ok_or(CliError::MissingArgument("--tokens value"))?;
                        tokens = n.parse().map_err(|_| CliError::BadNumber(n.clone()))?;
                    }
                    "--head-gpu" => {
                        let v = it
                            .next()
                            .ok_or(CliError::MissingArgument("--head-gpu value"))?;
                        head = parse_head_gpu(v)?;
                    }
                    "--kv-format" => {
                        let v = it
                            .next()
                            .ok_or(CliError::MissingArgument("--kv-format value"))?;
                        format = kv_format(v)?;
                    }
                    flag if flag.starts_with("--") => {
                        return Err(CliError::UnknownFlag(flag.to_string()));
                    }
                    other => positional.push(other),
                }
            }
            let [path, prompt] = positional[..] else {
                return Err(CliError::MissingArgument("GGUF file path and prompt"));
            };
            run::run(path, prompt, tokens, head, format, backend, pick.as_deref())
        }
        #[cfg(feature = "gpu")]
        "serve" => {
            let (mut host, mut port, mut ctx) = ("127.0.0.1".to_string(), 1235u16, 32768usize);
            let mut parallel = 4usize;
            let mut kv = None;
            let mut format = KvFormat::F16;
            let mut draft = DRAFT_DEPTH;
            let mut head = HeadGpu::Auto;
            let mut path = None;
            let mut pick = None;
            let mut backend = None;
            let mut stats_log = None;
            let mut it = rest.iter();
            while let Some(arg) = it.next() {
                let mut value =
                    |name: &'static str| it.next().cloned().ok_or(CliError::MissingArgument(name));
                match arg.as_str() {
                    "--host" => host = value("--host value")?,
                    "--port" => {
                        let v = value("--port value")?;
                        port = v.parse().map_err(|_| CliError::BadNumber(v))?;
                    }
                    "--ctx" => {
                        let v = value("--ctx value")?;
                        ctx = v.parse().map_err(|_| CliError::BadNumber(v))?;
                    }
                    "--no-draft" => draft = 0,
                    "--draft" => {
                        let v = value("--draft value")?;
                        draft = v.parse().map_err(|_| CliError::BadNumber(v))?;
                        draft = draft.min(DRAFT_DEPTH);
                    }
                    "--kv" => {
                        let v = value("--kv value")?;
                        kv = Some(v.parse().map_err(|_| CliError::BadNumber(v))?);
                    }
                    "--head-gpu" => {
                        let v = value("--head-gpu value")?;
                        head = parse_head_gpu(&v)?;
                    }
                    "--parallel" => {
                        let v = value("--parallel value")?;
                        parallel = v.parse().map_err(|_| CliError::BadNumber(v))?;
                    }
                    "--kv-format" => format = kv_format(&value("--kv-format value")?)?,
                    "--device" => pick = Some(gpus::parse(&value("--device value")?)?),
                    "--backend" => backend = gpus::parse_backend(&value("--backend value")?)?,
                    "--stats-log" => stats_log = Some(value("--stats-log path")?),
                    flag if flag.starts_with("--") => {
                        return Err(CliError::UnknownFlag(flag.to_string()));
                    }
                    file => path = Some(file.to_string()),
                }
            }
            let path = path.ok_or(CliError::MissingArgument("GGUF file path"))?;
            serve::run(
                &path,
                &format!("{host}:{port}"),
                ctx,
                parallel,
                kv,
                draft,
                head,
                format,
                backend,
                pick.as_deref(),
                stats_log.as_deref().map(Path::new),
            )
        }
        "help" | "--help" | "-h" => {
            println!("{USAGE}");
            Ok(())
        }
        other => Err(CliError::UnknownCommand(other.to_string())),
    }
}

#[cfg(feature = "gpu")]
fn kv_format(v: &str) -> Result<KvFormat, CliError> {
    v.parse().map_err(CliError::BadKvFormat)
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
