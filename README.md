# zetna

LLM inference engine in Rust, on top of [ZenGPU](https://github.com/SkuldNorniern/ZenGPU).
zetna owns the model side: batching, kv cache layout, memory placement, sampling and the server.
ZenGPU owns devices, buffers, kernel loading and dispatch.

Tested on AMD RDNA4 with ROCm. CUDA backend builds but is not tested on real cards yet.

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

`zetna device` should list the GPUs before running anything.

## Use

```
zetna device                              gpus, backends and free memory
zetna inspect model.gguf                  metadata and tensor sizes
zetna run model.gguf "hello" --tokens 64  greedy generate
zetna serve model.gguf --port 1235        OpenAI-compatible server
```

`zetna <command> --help` lists the flags.

`serve` has `/v1/chat/completions`, `/v1/responses`, `/v1/models` and `/health`, with streaming,
tool calls and json schema output. Drafts come from the MTP head and from prompt lookup, `--draft 0` turns them off.

The model is split over all GPUs it needs, sized by free memory on each card. `--device 0,1` picks them
and their order. `--kv-format k8v4` fits about 2.5x more tokens in the kv cache.

## Models

GGUF files. Architectures: `qwen3`, `qwen3moe`, `qwen35`, `qwen4exp`, `gemma4`.

Qwen4 runs with everything it has: hyper-connections, gated delta-net layers, gated attention,
QSA sparse attention, 256 expert MoE, the n-gram embedding table (kept in host memory) and the MTP draft head.

## Perf

Qwen4-35B-A3B, 2x RX 9060 XT (16 GB, gfx1200), Ryzen 7 5800X, ROCm 7.2.4. Greedy, tok/s, higher is better.

| | zetna | llama.cpp | vLLM | Strata |
|---|---:|---:|---:|---:|
| decode, 1 stream | 63.7 | 37.1 | 10.5 | 57.4 |
| decode with drafts | 63.3 | - | 21.5 | 70.3 |
| decode, 8 streams | 317 | - | 170 | 129.5 |
| prefill 512 | 2682 | 1592 | 2761 | 1030 |
| prefill 3000 | 3651 | 2427 | 3113 | 2437 |

zetna latency: 15.7 ms per decoded token, 191 ms to read a 512 token prompt, 822 ms for 3000.

How it was run:

- zetna and llama.cpp use the same Q4_K_M file. vLLM can not load it (no `qwen4exp` gguf support), so it runs a W4A16 checkpoint with tensor parallel 2.
- zetna splits layers over the two cards (pipeline, two chunks in flight on prefill). The cards have no peer to peer, hand off goes through host memory at about 6.5 GB/s.
- drafts: zetna is MTP plus prompt lookup, vLLM best was ngram (MTP gave 12.0). Draft gain depends on the prompt; the number here is a plain long story prompt.
- 8 streams is 8 chat requests of 256 tokens sent at once, second round of two.
- llama.cpp is `llama-bench -fa 1`, tg128 and pp512 / pp3000.
- Strata is commit 7db5058, HIP build for gfx1200, layers 0-19 on one card and 20-39 on the other, all experts in VRAM, int8 KV. It reads the same Q4_K_M file but its packer rounds 304 small tensors (hyper connection, ssm alpha/beta, ple key/value) to BF16 and then Q8_0 at load, so weights are not exactly the same.
- Strata drafts are MTP from the file's own blk.40, and need `--pipeline-windows 0`; the gfx12 default gives 43.8. Its prefill is from engine timings on filler-word prompts, and 512 has about 0.5 s fixed cost in it. Runs hit by amdgpu memory stalls (Strata keeps an 18 GiB pinned expert arena in host RAM) are left out.

prefill 512 is still behind vLLM. working on it.

## Tuning

- `ZENGPU_HIP_SYNC=spin|yield|block` picks how the host waits on the GPU. zetna asks for `yield`, which keeps a core busy while waiting; `block` saves the core and costs about 4% on prefill.

## License

Apache-2.0
