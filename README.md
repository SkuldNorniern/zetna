# zetna

LLM inference engine in Rust, on top of [ZenGPU](https://github.com/SkuldNorniern/ZenGPU).
zetna does the model side: batching, kv cache layout, memory placement, sampling and the server.
ZenGPU does devices, buffers, kernel loading and dispatch.

Runs on HIP (ROCm), CUDA and Vulkan. Most testing is on AMD RDNA4 with ROCm.
CUDA was run on an RTX 4080 SUPER. Vulkan was run on RADV.

## Install

Needs Rust 1.88 or newer and a GPU runtime:

- AMD: ROCm with `hipcc`, found from `ROCM_PATH` or `/opt/rocm`. Tested on ROCm 7.2.4.
- NVIDIA: CUDA toolkit with nvrtc, found from `CUDA_PATH`. nvrtc reads the CUDA headers from `CUDA_PATH/include`. Build with `--no-default-features --features cuda`.
- Vulkan: the Vulkan loader. On by default.

```
cargo install --git https://github.com/SkuldNorniern/zetna
```

or from a checkout:

```
git clone https://github.com/SkuldNorniern/zetna
cd zetna
cargo build --release
```

Run `zetna device` first, it should list the GPUs.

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

The model is split over all the GPUs it needs, by free memory on each card. `--device 0,1` picks the cards
and their order, `--backend vulkan` picks the backend. `--kv-format k8v4` fits about 2.5x more tokens in the kv cache.

## Models

GGUF files, one file or split ones (give the `-00001-of-0000N` part). Architectures: `qwen3`, `qwen3moe`, `qwen35`, `qwen4exp`, `gemma4`.

Qwen4 runs with all of it: hyper-connections, gated delta-net layers, gated attention,
QSA sparse attention, 256 expert MoE, the n-gram embedding table (kept in host memory) and the MTP draft head.

MoE experts load as Q8_0, Q5_0, Q4_K, Q6_K, IQ3_XXS, IQ3_S or IQ4_XS, so the Unsloth dynamic quants down to UD-IQ3_XXS run.
IQ3 and IQ4_XS experts need HIP or CUDA for now.

## Model bigger than the cards

When the cards are too small for the weights, each expert sits either on a card or in host memory, and the card reads host experts in place.
Every card takes as many experts as its free memory holds, the rest go to host memory, so host memory needs the experts that do not fit plus 8 GB spare.
`serve` moves the experts the router picks most onto the cards when no request runs, so the first request is slow and it gets faster after.
Speed depends on how many experts fit on the cards, so a smaller `--ctx` or `--kv` gives them more room.
Works on HIP, CUDA and Vulkan, on one card or more.

Qwen4-35B-A3B Q4_K_M (20 GB) on one RX 9060 XT (16 GB), copies of 6437 of the 10496 experts on the card. Greedy, tok/s.

| | HIP | Vulkan |
|---|---:|---:|
| decode | 19.6 | 19.1 |

Qwen3.8-Flash-Next Q4_K_M (112 GB, 75 GB of it experts) on 2x RX 9060 XT, HIP. 6446 of the 24576 experts on the cards, the rest in host memory.
`serve` with `--ctx 8192`, 4 chat requests of 128 tokens one after another, greedy, tok/s.

| | first round | second round |
|---|---:|---:|
| decode | 3.6 to 12.3 | 11.7 to 14.8 |

loading takes about 7 minutes, most of it reading the experts from a SATA SSD.

Qwen4-35B-A3B UD-IQ3_XXS (16.4 GB) on one RTX 4080 SUPER (16 GB, about 14 GB free under a desktop session), driver 620.85, one stream, greedy, tok/s.

| | zetna | Strata |
|---|---:|---:|
| decode, 52 token prompt | 83.2 | 203.5 |
| decode, 3.7k token prompt | 70.3 | 215.4 |
| decode, 14.6k token prompt | 50.0 | 206.3 |
| prefill 3.7k | 860 | 4728 |
| prefill 14.6k | 851 | 5580 |

- measured at the client over the OpenAI API, median of 4 runs with a different prompt each. prefill is prompt tokens over time to first token.
- both run the same file with a 131072 token context, int8 kv cache (`--kv-format k8v8`) and MTP drafts. Strata is 0.2.29.
- zetna holds copies of 5002 of the 10496 experts and reads the rest from host memory over PCIe. that read is the limit for decode and prefill here.
- the first request after load decodes at 30, before the copies follow the router.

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

- zetna, llama.cpp and Strata read the same Q4_K_M file. vLLM can not load it (no `qwen4exp` gguf support), so it runs a W4A16 checkpoint with tensor parallel 2.
- zetna and Strata split layers over the two cards. The cards have no peer to peer, hand off goes through host memory at about 6.5 GB/s.
- 8 streams is 8 chat requests of 256 tokens sent at once, second round of two.
- drafts depend on the prompt, here a plain long story. zetna is MTP plus prompt lookup and gains nothing on it yet. vLLM best was ngram (MTP gave 12.0). Strata is MTP and needs `--pipeline-windows 0`, its gfx12 default gives 43.8.
- llama.cpp is `llama-bench -fa 1`, tg128 and pp512 / pp3000.
- Strata is commit 7db5058, HIP build, int8 kv. It rounds 304 small tensors to BF16 and then Q8_0 at load, so weights are not exactly the same. Prefill is its own timing on filler-word prompts, with about 0.5 s fixed cost at 512. Runs hit by amdgpu memory stalls are left out.

prefill 512 is still behind vLLM and drafts behind Strata. working on both.

## Tuning

`ZENGPU_HIP_SYNC=spin|yield|block` picks how the host waits on the GPU. zetna asks for `yield`, which keeps a core busy while waiting. `block` saves the core and costs about 4% on prefill.

## License

Apache-2.0
