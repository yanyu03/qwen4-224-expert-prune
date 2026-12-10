---
library_name: llama.cpp
license: apache-2.0
language:
  - en
  - zh
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: quantized
pipeline_tag: text-generation
tags:
  - qwen4
  - moe
  - mixture-of-experts
  - expert-pruning
  - gguf
  - llama.cpp
  - local-inference
  - 8gb-vram
---

# Qwen4-35B-A3B-224E

> [!Note]
> An **expert-pruned derivative** of [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B): the MoE expert count is reduced from 256 to **224**. Nothing else in the architecture changes.
>
> One goal only — make the 35B Q4 weights fit into **8 GB of VRAM** and reach roughly **100 tok/s** decode on a single GPU.
>
> Weights are GGUF, for llama.cpp-family runtimes. Pruning scripts, inference gateway, benchmarks and tuning notes are open too: <https://github.com/yanyu03/qwen4-224-expert-prune>

> [!Tip]
> If you just want Qwen4-35B-A3B running, use the official release or Unsloth's full quant — it is less work.
>
> This variant targets a specific situation: VRAM is too small, part of the weights must live in system RAM, and you want to lose as little capability as possible while doing it.

*[中文版 README](README.md)*

## Why prune at all

The Q4 quantized weights of Qwen4-35B-A3B are about 30 GB, which does not fit in 8 GB of VRAM. Runtimes like llama.cpp keep some experts in system RAM and pull them across PCIe on demand during decode. That makes decode speed a direct function of PCIe bandwidth:

```
experts crossing PCIe per token  ÷  PCIe bandwidth  =  decode ceiling
13.3 GB/s measured  ≈  effective bandwidth of PCIe 4.0 x8 (15.75 GB/s theoretical unidirectional)
```

Fewer experts means fewer expert bytes crossing PCIe per token, and a higher expert-cache hit rate (measured 87–93% during decode). Decode gets faster.

This is not lossless. The cost is documented under "Known limitations".

## What the pruning does

| Item | Upstream Qwen4-35B-A3B | This repo (224E) |
|---|---|---|
| MoE experts per layer | 256 | **224** |
| Layers | 40 | 40 (unchanged) |
| Activated experts | 8 routed + 1 shared | 8 routed + 1 shared (structure unchanged) |
| Hidden dimension | 2048 | 2048 (unchanged) |
| Attention / tokenizer / n-gram embedding | — | untouched |
| Context length | 1,048,576 | 1,048,576 (unchanged) |
| GGUF size (UD-IQ4_XS) | 29.84 GB (2 shards) | **16.51 GB** (single file) |

Selection is driven by **imatrix importance scores**: every expert is scored per layer, the top 224 are kept, and the rest are removed as whole columns together with their router rows and associated tensors. The GGUF `n_expert` metadata is rewritten to match.

The vision encoder, MTP head and tokenizer are left as-is, so **multimodal input should still work in principle** — but this repository has only been validated on the text path (see "Known limitations").

> [!Important]
> The runtime setting **TopK = 6** (engine build `strata-q4-e224-k6`) is an acceleration choice independent of the weight pruning. It activates 6 routed + 1 shared instead of 8 + 1. Faster, and less capable. Set TopK back to 8 if you want to stay closer to the upstream model.

## Measurements

Same machine, same engine, same sampling parameters — only the expert count differs:

| Metric | 256E (upstream) | 224E (this repo) | Change |
|---|---|---|---|
| Weight size | 29.84 GB | 16.51 GB | −44.6% |
| Peak VRAM | exceeds 8 GB, needs swap-out | ~7.4 GB | fits |
| Decode (TopK 6) | — | ~100 tok/s | — |
| Decode (TopK 8) | ~60 tok/s | — | reference |
| Expert cache hit | — | 87–93% | — |
| KV streaming, VRAM hit | — | 98.6–98.7% | — |

> These numbers come from a single-machine run (RTX 4060 Laptop 8 GB, PCIe 4.0 x8, Strata 0.1.75.2). They are not a cross-hardware claim. Re-measure on a different GPU or engine version.

### Standard benchmarks (5 suites, measured)

| Benchmark | What it tests | Sample | Score |
|---|---|---|---|
| HumanEval | Python function-level coding | 164 (full) | **86.59%** |
| MBPP | Python function-level coding | 150 / 500 | **66.67%** |
| GSM8K | Grade-school math word problems | 150 / 1319 | **86.67%** |
| MMLU | 57-subject knowledge (EN) | 400 / 14042 | **72.25%** |
| C-Eval (law) | Chinese legal knowledge | 221 (full) | **73.76%** |

All with thinking disabled and `temperature=0`, same machine and engine. HumanEval also has a 256E comparison: 224E 86.59% vs 256E 85.98% — one task apart (0.61 pp), 0.23x the standard error (2.66 pp), **statistically indistinguishable**.

Metric caveat: MMLU here is generate-and-parse, not the official logprob scoring; HumanEval is a single greedy sample, not multi-sample pass@1. **Not directly comparable to leaderboard numbers.** Method, scoring pitfalls and six limitations: **[docs/BENCHMARK.md](docs/BENCHMARK.md)**.

## Quickstart

### Option 1 — download the weights

```bash
# about 16.5 GB
hf download jianghu03/qwen4-35b-a3b-224e qwen4-35b-a3b-224e-UD-IQ4_XS.gguf \
  --local-dir ./qwen4-224e
```

### Option 2 — prune from upstream yourself (auditable)

```powershell
# 1. pull upstream shards, about 30 GB
.\scripts\pull-qwen4.ps1 -Quant UD-IQ4_XS -Source modelscope

# 2. derive expert importance from imatrix
python .\scripts\analyze_imatrix.py --input imatrix.dat --out experts.json

# 3. prune to 224 experts
python .\scripts\prune_gguf.py `
    --src .\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf `
    --src2 .\Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf `
    --dst .\trunk40-224e.gguf --keep-experts 224 --scores experts.json

# 4. evaluate
python .\scripts\eval_pruned.py --model .\trunk40-224e.gguf
```

### Serve it

```bash
llama-server -m ./trunk40-224e.gguf \
  --n-expert 224 --top-k 6 \
  -c 131072 -ngl 99 \
  --host 127.0.0.1 --port 8099
```

> `--n-expert` must match the pruned expert count. A mismatch changes tensor shapes and loading fails.

### Optional gateway

`gateway/dsh-gateway.py` sits between the client and llama-server and does four things: rule injection, forward context relief, prefix-cache normalization, and tool-output truncation. Measured prefix cache hit rate 97.7% (99.1–99.8% steady state in long real sessions), about 88% cheaper than no caching. See `gateway/` and `bench/`.

## Sampling parameters

Upstream recommendations, verified usable here:

- Thinking mode: `temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `presence_penalty=0.0`
- Non-thinking mode: `temperature=0.7`, `top_p=0.80`, `top_k=20`, `min_p=0.0`, `presence_penalty=1.5`

## Known limitations

Stated plainly, to prevent misuse:

1. **Pruning keeps experts by importance, not by function.** The 32 removed experts were not individually attributed, so no claim is made that any specific capability is unaffected.
2. **No multimodal regression test.** The vision encoder is untouched, but image/video output quality was not validated here.
3. **No benchmark scores.** Do not present this variant as matching upstream leaderboard results.
4. **Speed figures are hardware-bound.** 100 tok/s was measured on an RTX 4060 Laptop 8 GB with PCIe 4.0 x8; other hardware requires re-measurement.
5. **TopK 6 costs additional capability.** Use TopK 8 when quality matters.

Longer discussion of trade-offs, baseline configuration and scope: **[FAQ.md](FAQ.md)**.

## License and attribution

The upstream model [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) and the GGUF shards from [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) are both released under **Apache 2.0**. This repository is a derivative work and ships the license text, marks the modification (experts 256 → 224) and retains upstream attribution, per that license. See `NOTICE` and `docs/UPSTREAM.md`.

This project is not affiliated with, endorsed by, or sponsored by Alibaba Group, the Qwen Team, or Unsloth AI. Names are used solely to identify the origin of the derived work.

## Citation

```bibtex
@misc{qwen4-35ba3b,
    title  = {{Qwen4-35B-A3B}},
    author = {{Qwen Team}},
    month  = {December},
    year   = {2026},
    url    = {https://huggingface.co/Qwen/Qwen4-35B-A3B}
}

@misc{qwen4-224e,
    title  = {{Qwen4-35B-A3B-224E: Expert-Pruned Variant for 8GB VRAM}},
    author = {yanyu03},
    month  = {December},
    year   = {2026},
    note   = {Derived from Qwen4-35B-A3B (Apache-2.0)},
    url    = {https://github.com/yanyu03/qwen4-224-expert-prune}
}
```


