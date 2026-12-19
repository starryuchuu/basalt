# Ternary-Bonsai-2.5-27B (`PTQ1_0`) on Basalt — Dev & Optimization Guide

This guide documents the `PTQ1_0` ternary quantization backend, Blackwell (`sm_120`) kernel architecture, 128K/256K NVFP4 KV-streaming + MTP design, Windows build workflow, and verified performance baselines on **RTX 5060 Laptop GPU (8 GB VRAM, 26 SMs, 384 GB/s GDDR7) + 16 GB RAM**.

---

## 1. Quick Commands

Run from the repository root (`basalt/`):

| Task | Command |
| :--- | :--- |
| **First-Time CMake Configure (Windows Ninja)** | `cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=qwen35` |
| **Incremental Build** (named targets only) | `.\scripts\bonsai\build.cmd` |
| **Rebuild after editing `.hpp`/`.cuh`** | `.\scripts\bonsai\build.cmd clean-hdr` |
| **Convert GGUF → `.basalt` v2** | `python tools\convert\bonsai_gguf.py <in.gguf> -o models\Ternary-Bonsai-2.5-27B-PTQ1_0.basalt [--mmproj <mmproj.gguf>]` |
| **Start 128K Agent Server** (recommended) | `.\scripts\bonsai\serve_128k.cmd` |
| **Start 256K Agent Server** | `.\scripts\bonsai\serve_256k.cmd` |
| **Quick Regression + Parity Bench (~40s)** | `python scripts\bonsai\bench.py` |
| **Full Long-Context Bench (16.5K/35K/65K)** | `python scripts\bonsai\bench.py --long` |

> **Linux build**: `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=qwen35 && cmake --build build --target ptq1_0_parity basalt -j`
> **Python server prerequisites** (`basalt serve`): `pip install -r requirements.txt` (or `pip install jinja2 regex psutil`)
> **Recommended sampling parameters** (from PrismML Bonsai 2.5 card): Thinking (`xhigh`, default) uses `temperature=1.0, top_p=0.95, top_k=20, min_p=0.0`; non-thinking/instruct uses `temperature=0.7, top_p=0.80, top_k=20, min_p=0.0, presence_penalty=1.5`.

---

## 2. Config Presets (`configs/bonsai/`)

All presets use `fit-max-tokens: true` (required for Agent harnesses such as DeepSeek Harness that send `max_tokens: 128000` by default).

| Preset | Max Context | KV Mode | VRAM Resident KV | Pinned RAM (`far_kv`) | MTP Spec | Use Case |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `configs/bonsai/32k_vram.json` | 32K | `nvfp4` | 32K (all in VRAM) | 0 | 4 | Short/medium pure-VRAM max speed |
| `configs/bonsai/64k_stream.json` | 64K | `nvfp4` | 32K | ~0.56 GiB | 5 | Light-RAM 64K streaming |
| `configs/bonsai/128k_agent.json` | **128K** | `nvfp4` | 32K | **1.69 GiB** | **5** | **Default local Agent (8 GB VRAM / 16 GB RAM)** |
| `configs/bonsai/256k_agent.json` | **256K** | `nvfp4` | 32K | **3.94 GiB** | **5** | Ultra-long context local Agent |

---

## 3. Codebase Map

| File | Responsibility |
| :--- | :--- |
| `tools/convert/bonsai_gguf.py` | Packs GGUF `PTQ1_0` (1.75 bpw g128) weights + Hadamard sign tables + trailing NextN MTP (`NVFP4_PLANES`, dynamic `blk.<n_layers>.*`) + optional `--mmproj` vision tower + tokenizer into self-contained v2 `.basalt` (`5.77 GiB`). |
| `include/basalt/kernels/ptq1_0.hpp` | Public interface for `PTQ1_0` decode/prefill GEMM, fused FWHT/RMSNorm/AttnGate (`head_dim` parameterized)/SwiGLU quantizers, inverse-FWHT embedding lookup, and `finalize_mtp_logprobs`. |
| `src/kernels/cuda/ptq1_0.cu` | All `PTQ1_0` CUDA kernels: 2-barrier register-first `fwht_1024_reg`, `__ldcs` 2-row coalesced `dp4a` decode (`T=1`-only PDL with tail `pdl_launch_dependents()` and odd-row multi-matrix alignment), double-buffered Ping-Pong INT8 Tensor Core prefill (`0x4B400000` magic bias, per-device SM/SMEM caches), fused `AddBf16`/`SwiGLU`/`AttnGate`, coalesced `embed_rows`, and zero-DMA `finalize_mtp_logprobs`. |
| `src/kernels/cuda/gqa_attn.cu` | (1) `HD=256, NTL=2` XOR-swizzled dynamic SMEM (`DecodeDynSmem`, `49,664 B` dyn + `0 B` static, **2 CTAs/SM** on `sm_120`, direct `DecodeStaticSmem` references on `NTL=1`, upstreamed in `jesdga95/basalt#1814` & `#1886`); (2) double-buffered `fetch_f4`/`commit_f4` native NVFP4 `prompt_i8_kernel` eliminating `m->kv8`/`m->stage` (~1 GiB VRAM saved); (3) `far_kv` `W=8` plan fix for short Agent tool calls; (4) 16K ring-buffer MTP KV with 16-cell wraparound guard (`r.window = ring_cap - 16`). |
| `src/dense/forward.cpp` | Integrates `PTQ1_0` multi-matrix fusion (`q+k+v`, `qkv+z`, `gate+up`), fused `attn_gate_fwht_*`, two-matrix MTP head (`[0..base_nv)` + `[n_vocab-512..n_vocab)` tail special/control/tool tokens), NVFP4 `far_kv` streaming, 16K ring-buffer `ring_cap` propagation, and `MTP_PREFILL_LEAN` skipping of overwritten 16K ring prefix chunks. |
| `src/dense/model.cpp` & `session.cpp` | Runtime `batch_cap` (`16` on single-session / `<=12 GiB` GPUs, `128` for multi-session batching), adaptive per-session MTP vocab (`65,536` English/code → `155,648` CJK → `n_vocab` multilingual + trailing 512 special tokens), zero-DMA mapped host MTP logprobs (`mtp_host_lp`), NVFP4 MTP KV + 16K ring cap (18 MiB VRAM), and 16K MTP ring checkpointing. |
| `src/models/qwen35/adapter.cpp` | Per-device multi-GPU `prism.hadamard.signs.*` upload (including split & prompt-stage cards), `prism.hadamard.block_size` & missing-sign validation, `--kv nvfp4 --kv-resident` support, and `PTQ1_0` embedding-in-RAM loading. |
| `src/program/generate/adapter.cpp` & `src/program/serve/session_engine.cpp` | Adaptive N-gram skip-MTP (`>=12-gram` exact match reuses existing `T=cap` graph) and tightened hybrid suffix continuation (`joint >= 0.75 && tail_match >= 10`). |
| `tests/kernels/ptq1_0_parity.cpp` | Unit test & microbenchmark (`ptq1_0_parity.exe`) verifying exact packer parity, decode/prefill cosine similarity (`>0.99997`), `T=1 == T=4 == T=13` bitwise invariance, multi-matrix odd-row alignment, all fused quantizers (`RMSNorm`/`SwiGLU`/`AttnGate` across `head_dim=256/128/64`), `embed_rows` F32+BF16, and `finalize_mtp_logprobs`. |

---

## 4. Key Architectural Decisions & Lessons Learned

1. **Why `dp4a` beats `small_t` MMA for decode (`T=1..12`) on 26 SMs**:
   - 2-row coalesced `__ldcs` `dp4a` runs at `0.062 ms` (`T=1`, 316.9 GB/s) and `0.072 ms` (`T=4`), beating all tested `small_t` MMA variants (`0.14–0.28 ms`) while guaranteeing `0.00e+00` bitwise invariance across `T`.
2. **Why Blackwell PDL (`griddepcontrol`) is enabled ONLY for `T=1` in `ptq1_0.cu`**:
   - At `T=1`, preceding FWHT kernels use only 5/26 SMs; placing `pdl_wait()` at quantizer entry and `pdl_launch_dependents()` right after `fwht_1024_reg` (before the final store) overlaps `dp4a<1>` startup without starving FWHT (`53.4 → 54.5 tok/s`).
   - At `T>=2` (`spec=4/5`), FWHT uses 20–68 CTAs across 26 SMs; enabling PDL on `dp4a<4>` causes heavy SM contention (+11% verify regression). Plain `<<<>>>` launch for `T>=2` reclaims the full ~11%.
3. **Why XOR-swizzled `HD=256, NTL=2` (2 CTAs/SM) + `"spec": 5` is the sweet spot for `far_kv` Agent runs**:
   - Bonsai-27B has `head_dim = 256` and GQA ratio `G = 24 / 4 = 6`.
   - With `NTL=1` (`R=16`), `T=3..5` (`M=18..30 > 16`) split into 2 tiles and read `far_kv` **twice over PCIe**, causing `DraftPolicy` to cap 115K runs at `T=2` (~19 tok/s).
   - With `NTL=2` (`R=32`), replacing `+8` row padding (`LD=264`, `50,688 B` + static SMEM, 1 CTA/SM) with bank-conflict-free XOR swizzle (`LD=256`, `49,664 B` dynamic + `0 B` static SMEM) fits **2 CTAs/SM** (`2 * (49,664 + 1,024) = 101,376 B <= 102,400 B`) on `sm_120`, doubling warp occupancy to hide GDDR7 and PCIe latency (`16.5K`: `87.7 → 109.6 tok/s`, `35K`: `92.3 → 98.7 tok/s`, `65K`: `61.8 → 64.7 tok/s`). `T=6` (`36 > 32`) would spill into a second tile, so `spec=5` remains the physical sweet spot.
4. **Adaptive Multilingual MTP Head + Zero-DMA Mapped Readout**:
   - Scoring only the first `65,536` vocab rows misses both trailing special/control tokens (`<|im_end|>`, `</think>`, `<tool_call>` at `248,044..248,074`) and Chinese/CJK tokens (`98,304..151,642`).
   - A single 2-matrix `ptq1_0::decode_gemm` scores `[0..base_nv)` plus `[n_vocab-512..n_vocab)`, with `base_nv` starting at `65,536` (zero English/code overhead) and dynamically expanding to `155,648` (CJK) or `n_vocab` (wider multilingual) on demand. `finalize_mtp_logprobs` remaps tail IDs in place and mirrors `(id, logp)` directly into mapped host memory (`mtp_host_lp`), eliminating WDDM D2H Copy-Engine DMA bubbles (`zh spec=4`: `66.9 → 91.4 tok/s`, `+36.6%`).
5. **Why `prompt_i8_kernel<F4>` uses `fetch_f4` / `commit_f4` + `has_far` `W=8`**:
   - Decoupling burst-issued `fetch_f4(kb+1)` (before MMA) from `commit_f4(kb+1)` (after MMA) overlaps PCIe/GDDR7 reads with INT8 Tensor Core MMA with zero extra barriers, and hoisting `1.0f / sc` eliminates 32 slow FP32 divisions per tile (`65K` prefill `+47.8%`, `16.5K` `+27.0%`, `pp2048` `+4.3%`).
   - Forcing `W=8` (256 threads/CTA) when `has_far` is true eliminates the `T<=64` (`W=4`) TTFT inversion on short Agent tool-call increments.

---

## 5. Windows Build Gotchas

1. **Localized (Chinese) MSVC + Ninja stale header tracking**:
   - Chinese MSVC emits `注意: 包含文件:` instead of `Note: including file:`, so Ninja may not detect edits to `.hpp`/`.cuh` files. Always run `.\scripts\bonsai\build.cmd clean-hdr` after editing headers.
2. **Named targets only**:
   - Always build specific targets (`ptq1_0_parity basalt`) via `build.cmd`; building the default `all` target builds 140+ unrelated test `.exe` binaries (~1.5 GiB) and can trigger false-positive AV quarantines.
3. **VRAM budget on 8 GB dGPU**:
   - With iGPU driving display, weights (`5.49 GiB`) + 32K NVFP4 resident KV (`576 MiB`) + 16K MTP ring (`18 MiB`) + runtime/graphs (`batch_cap = 16` on `<=12 GiB` GPUs) leave `~380 MiB` free at idle (~`147 MiB` during 512-tok prefill chunks). Keep `kv-resident <= 36864` (`32768` recommended).

---

## 6. Verified AC-Power Performance Baselines (RTX 5060 Laptop 8 GB, 95W)

| Benchmark | Result | Notes |
| :--- | :---: | :--- |
| `tg128 spec=0` (4K VRAM) | **54.7 tok/s** (2339 ms) | ~94% of 384 GB/s GDDR7 physical ceiling |
| `tg128 spec=4 adapt` (code, 4K VRAM) | **135.2 tok/s** (947 ms) | `verify 22.57 ms`, 100% BITWISE MATCH |
| `tg128 spec=4 adapt` (prose, 4K VRAM) | **86.4 tok/s** (1481 ms) | `verify 21.11 ms`, 100% BITWISE MATCH |
| `tg128 spec=4 adapt` (zh / 中文, 4K VRAM) | **92.3 tok/s** (1387 ms) | `verify 21.84 ms`, adaptive 156K CJK+special MTP, 100% BITWISE MATCH |
| `pp512` (NVFP4 native) | **1,331 tok/s** (384 ms) | Zero-scratch fused INT8 MMA + native NVFP4 attention |
| `pp2048` (NVFP4 native) | **1,285 tok/s** (1593 ms) | Zero-scratch fused INT8 MMA + native NVFP4 attention |
| `16.5K` Agent (VRAM + 16K MTP ring, `spec=4`) | **pp 1,122 tok/s** (14.7s) / **tg 110.2 tok/s** (1161 ms) | `verify 27.22 ms`, 2-CTA/SM swizzled `NTL=2` GQA |
| `35K` Agent (`far_kv` boundary, `spec=4`) | **pp 974 tok/s** (36.0s) / **tg 99.5 tok/s** (1286 ms) | `verify 30.91 ms`, `MTP_PREFILL_LEAN`, 100% BITWISE MATCH vs `spec=0` |
| `65K` Agent (33K in `far_kv`, `spec=5`) | **pp 588 tok/s** (111.5s) / **tg 64.4 tok/s** (1989 ms) | `verify 58.50 ms`, 2-CTA/SM swizzled `NTL=2` GQA |
