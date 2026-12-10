# zetna

LLM inference engine in Rust. Runs on [ZenGPU](https://github.com/SkuldNorniern/ZenGPU).
zetna owns the model side: batching, kv cache layout, memory placement, sampling and the server.
ZenGPU owns devices, buffers, kernel loading and dispatch.

Currently tested on AMD RDNA4 with ROCm. CUDA backend is there but not tested on real cards yet.

## Models

GGUF files. Architectures: `qwen3`, `qwen3moe`, `qwen35`, `qwen4exp`, `gemma4`.

Qwen4 runs with everything it has: hyper-connections, gated delta-net layers, gated attention,
QSA sparse attention, 256 expert MoE, the n-gram embedding table (kept in host memory) and the MTP draft head.

## Install

Needs Rust 1.88 or newer and a GPU runtime:

- AMD: ROCm with `hipcc`, found from `ROCM_PATH` or `/opt/rocm`. Tested on ROCm 7.2.4.
- NVIDIA: CUDA toolkit with nvrtc, found from `CUDA_PATH`. Build with `--no-default-features --features cuda`.
- Vulkan loader for the `vulkan` backend, on by default.

```
cargo install --git https://github.com/SkuldNorniern/zetna
```

or from a checkout:

```
git clone https://github.com/SkuldNorniern/zetna
cd zetna
cargo build --release
```

Binary ends up in `target/release/zetna`. `zetna device` should list the GPUs before running anything.

## Use

```
zetna device
zetna run model.gguf "hello" --tokens 64
zetna serve model.gguf --port 1235
```

`serve` is OpenAI compatible. Drafts come from the MTP head and from prompt lookup, `--draft 0` turns them off.
`--kv-format k8v4` fits about 2.5x more tokens in the kv cache.

Splits the model over all GPUs it needs, sized by free memory on each card.

## Perf

Qwen4-35B-A3B on 2x RX 9060 XT (16 GB, gfx1200), ROCm 7.2.4, one stream, greedy, tok/s.

| | zetna | llama.cpp | vLLM |
|---|---:|---:|---:|
| decode | 62.1 | 37.1 | 10.5 |
| decode with drafts | 63.1 | - | 21.5 |
| prefill 512 | 2558 | 1592 | 2761 |
| prefill 3000 | 3662 | 2427 | 3113 |
| decode, 8 streams | 234 | - | 170 |

- zetna and llama.cpp use the same Q4_K_M file. vLLM can not load it (no `qwen4exp` gguf support) so it runs a W4A16 checkpoint with tensor parallel 2.
- drafts: zetna is MTP plus prompt lookup, vLLM best was ngram (MTP gave 12.0).
- llama.cpp is `llama-bench -fa 1`, tg128 and pp512 / pp3000.

prefill 512 still behind vLLM. working on it.

## License

Apache-2.0
