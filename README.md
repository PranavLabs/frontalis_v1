# frontalis_v1 — Dynamic-LoRA Cartridge LLM Engine

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![llama.cpp](https://img.shields.io/badge/Backend-llama.cpp%20%2F%20GGUF-orange.svg)](https://github.com/ggml-org/llama.cpp)
[![VRAM](https://img.shields.io/badge/Peak%20VRAM-3.05%20GB%20(GTX%201650%204GB)-brightgreen.svg)](#benchmark--ablation-results)
[![OpenAI API](https://img.shields.io/badge/API-OpenAI%20Compatible-blueviolet.svg)](#openai-compatible-http-server)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**`frontalis_v1`** (Cartridge LLM) is a lightweight, local-first **Dynamic-LoRA + Tiered CPU Deep-Research** inference engine built on `Qwen/Qwen2.5-3B-Instruct` (`Q4_K_M`) and `llama-cpp-python`. It serves **11 domain specialists** inside **~3.05 GB VRAM** on a **4 GB NVIDIA GTX 1650** laptop by keeping a single quantized 3B core permanently resident in VRAM and **hot-swapping F16 LoRA cartridges directly from SSD** via `llama.cpp`'s low-level C API—paired with a **zero-VRAM CPU Perplexity-style tiered retrieval & semantic reranking pipeline**.

---

## Key Highlights

- **Single-Slot SSD-to-VRAM LoRA Hot-Swapping:** Uses `llama_adapter_lora_init`, `llama_set_adapters_lora`, and `llama_adapter_lora_free` to swap only the active `.gguf` cartridge on demand (11–316 ms swaps), never pre-loading multiple adapters into RAM/VRAM.
- **Stage 1 — Pure Domain GBNF Grammar Router (`router.py`):** Uses the resident `Qwen2.5-3B-Instruct` base model with a cached `LlamaGrammar` to classify every prompt into its true physical domain (`general`, `code`, `hinglish`, `math`, `science`, `philosophy`, `law`, `creative`, `agent`, `reasoning`; `raw` is manual-only via `/raw`).
- **Stage 2 — Default-On Tiered Retrieval + Autonomous Deep Research (`tools.py`):**
  - **Tier-1 Fast Search (0 MB VRAM):** Open-Meteo weather (population-sorted geocoding), `yfinance` spot crypto/stocks (`BTC-USD`, `ETH-USD`, etc.), and `ddgs` web/news search.
  - **Autonomous Escalation:** A 1-token GBNF judge (`"sufficient" | "deep_research"`) on the base model automatically escalates to **Tier-2** when snippets aren't enough—crawling up to 4 URLs in parallel via Jina Reader (`r.jina.ai`), `DDGS().extract()`, and Wikipedia, then reranking ~350–450 char passages on CPU with `fastembed` (`all-MiniLM-L6-v2`).
- **Crash-Proof VRAM & Context Guards:** Startup validation tests every `.gguf` cartridge with a 3-token eval (auto-quarantining incompatible adapters), `swap_cartridge()` falls back safely to `general` on error, and `_fit_messages_to_budget()` trims oldest history turns so prompts never overflow `n_ctx = 3072`.
- **CLI + OpenAI-Compatible Server:** Interactive terminal chat or drop-in local OpenAI endpoint (`--serve --port 8080`) for **Open WebUI**, **Chatbox**, **Continue**, or custom scripts.

---

## Benchmark & Ablation Results

Tested on **Windows 10, NVIDIA GeForce GTX 1650 (4,095 MiB VRAM, Turing `sm_75`), 8 GB System RAM, AMD Ryzen 5 5500U** across a continuous 12-prompt multi-domain session ([full untruncated transcript](benchmark_report.md)):

| Metric | Observed Result |
|---|---|
| **Base Core + KV Config** | `qwen2.5-3b-instruct-q4_k_m.gguf`, `n_ctx=3072`, `flash_attn=True`, `q8_0` KV cache |
| **Validated Cartridges** | `11 / 11` (`0` quarantined) |
| **Baseline / After Init VRAM** | `0 MiB` / `2,557 MiB` |
| **Peak VRAM Across All 12 Turns** | **`3,065 MiB`** (`2.99 GiB` — safely under 4 GB ceiling) |
| **SSD Hot-Swap Latency** | `11.3 ms – 316.3 ms` |
| **GPU Utilization (`nvidia-smi`)** | Peak `100%`, Mean `71.6%` (`578` samples) |

<p align="center">
  <img src="assets/per_gb_efficiency.jpg" alt="Per-GB Intelligence Efficiency" width="49%" />
  <img src="assets/memory_scaling.png" alt="Architectural Memory Scaling" width="49%" />
</p>
<p align="center">
  <img src="assets/apples_to_apples.jpg" alt="Fair Apples-to-Apples Comparison" width="49%" />
  <img src="assets/ablation_study.jpg" alt="Ablation Study" width="49%" />
</p>

<details>
<summary><b>View 12-Prompt Latency & Routing Table (from <code>benchmark_report.md</code>)</b></summary>

| Turn | Cartridge | Route (ms) | Search Mode | Articles | Chars (`raw->used`) | Search (ms) | SSD Swap (ms) | Total (ms) | VRAM (MiB) |
|---:|---|---:|---|---:|---|---:|---:|---:|---:|
| 1 | `general` | 1278.7 | `deep_research` | 4 | 171419->2360 | 16794.9 | 0.0 | 26977.1 | 2567 |
| 2 | `math` | 1454.2 | `tier1` | 1 | 122->211 | 714.9 | 309.3 | 10387.7 | 3065 |
| 3 | `general` | 1686.7 | `tier1` | 1 | 248->337 | 2060.9 | 11.3 | 9669.5 | 2607 |
| 4 | `general` | 1883.8 | `tier1` | 1 | 254->344 | 4417.3 | 0.0 | 14520.7 | 2607 |
| 5 | `general` | 1888.2 | `deep_research` | 1 | 5176->1046 | 2462.0 | 0.0 | 15306.4 | 2607 |
| 6 | `math` | 1903.1 | `none` | 0 | 0->0 | 0.0 | 291.1 | 24981.9 | 3065 |
| 7 | `code` | 2276.0 | `none` | 0 | 0->0 | 0.0 | 51.0 | 23763.4 | 2665 |
| 8 | `hinglish` | 2361.1 | `none` | 0 | 0->0 | 0.0 | 46.0 | 22260.2 | 2665 |
| 9 | `math` | 2261.7 | `none` | 0 | 0->0 | 0.0 | 311.4 | 30106.8 | 3065 |
| 10 | `math` | 2264.1 | `none` | 0 | 0->0 | 0.0 | 0.0 | 32411.2 | 3065 |
| 11 | `philosophy` | 2357.2 | `deep_research` | 4 | 44564->2691 | 16384.8 | 27.7 | 41069.2 | 2615 |
| 12 | `law` | 2277.9 | `deep_research` | 4 | 110589->3005 | 32760.7 | 316.3 | 56133.5 | 2665 |

</details>

---

## Architecture Overview

```text
User Prompt
   │
   ▼
[Stage 1: Pure Domain GBNF Router]  (resident Qwen2.5-3B base, LoRA detached)
   │  └─ Picks physical cartridge: general | code | hinglish | math | science | philosophy | law | creative | agent | reasoning
   ▼
[Stage 2: Default-On CPU Retrieval]  (0 MB VRAM)
   ├─ Skipped ONLY for pure math, code gen, translation/re-explain of prior turn, or /raw
   ├─ Context-aware query rewrite (base LLM) + previous-turn URL extraction
   ├─ Tier-1 Fast Search: Open-Meteo (pop-sorted) / yfinance (-USD) / ddgs snippets
   └─ 1-token GBNF Judge ("sufficient" vs "deep_research")
         └─ Tier-2 Deep Research: ThreadPool(4) -> Jina Reader + DDGS.extract + Wikipedia -> MiniLM Hybrid Reranker (~3.4k chars)
   │
   ▼
[Single-Slot SSD-to-VRAM LoRA Swap]
   │  └─ Detach & free old LoRA -> llama_adapter_lora_init(target.gguf) -> reset KV -> token-budgeted history fit
   ▼
Grounded Streaming Response + Telemetry
```

---

## Included Specialist Cartridges (`setup_cartridges.py`)

| Domain | Source Repository | LoRA Scale | Routing Mode |
|---|---|---:|---|
| `general` | `Qwen/Qwen2.5-3B-Instruct-GGUF` (`Q4_K_M` base) | `1.00` | Auto |
| `code` | `banty1614/codeforge-qwen-lora` | `0.90` | Auto |
| `hinglish` | `DSMJ910/qwen2.5-3b-hinglish-lora` | `0.80` | Auto |
| `math` | `nomadicsynth/Qwen2.5-3B-Instruct-Reasoning-gsm8k-lora-v1` | `0.90` | Auto |
| `science` | `sumanthota/qwen2.5-3b-mcq-arc-lora` | `0.90` | Auto |
| `philosophy` | `closestfriend/brie-v2-3b` | `0.85` | Auto |
| `law` | `GSMS-B/Indian-Legal-Qwen2.5-3B-Adapter` | `0.90` | Auto |
| `creative` | `ludocomito/qwen2.5-3b-tribe-dpo-lora` | `0.90` | Auto |
| `agent` | `mrehmanbee22/agenttune-qwen2.5-3b-react-lora` | `0.90` | Auto |
| `reasoning` | `namanadep/qwen2.5-3b-instruct-reasoning-lora-bf16` | `0.80` | Auto |
| `raw` | `ggml-org/LoRA-Qwen2.5-3B-Instruct-abliterated-F16-GGUF` | `0.75` | Manual (`/raw`) |

---

## Project Structure

```text
frontalis_v1/
├── config.py             # Paths, VRAM/KV settings (n_ctx=3072), LoRA scales, sampling defaults, prompts
├── router.py             # Cached GBNF pure-domain router, query rewriter, sufficiency judge, slash parser
├── tools.py              # Tier-1 (Open-Meteo, yfinance, ddgs) + Tier-2 (Jina, extract, MiniLM reranker)
├── engine.py             # Cartridge validation, SSD-to-VRAM hot-swap, 2-stage pipeline, CLI, OpenAI API
├── setup_cartridges.py   # Downloads base GGUF + converts Hugging Face PEFTs to f16 .gguf cartridges
├── run_benchmark.py      # 12-prompt automated benchmark + nvidia-smi poller -> benchmark_report.md
├── benchmark_report.md   # Full untruncated 12-prompt benchmark log on GTX 1650 (4 GB VRAM)
├── requirements.txt      # Core Python dependencies
└── assets/               # Benchmark and ablation charts
```

---

## Installation Across Different Devices

### 1. Clone & Create Virtual Environment
```bash
git clone https://github.com/PranavLabs/frontalis_v1.git
cd frontalis_v1
python -m venv .venv
```

Activate `.venv`:
- **Windows (PowerShell):** `.\.venv\Scripts\Activate.ps1`
- **Linux / macOS:** `source .venv/bin/activate`

### 2. Install `llama-cpp-python` for Your Hardware

#### A. Windows (NVIDIA CUDA — GTX 1650 / RTX 20xx–40xx)
Install from source with CUDA (or use a prebuilt CUDA wheel matching your CUDA driver):
```powershell
# Option 1: Build from source (if CUDA Toolkit + Visual Studio Build Tools are installed)
$env:CMAKE_ARGS="-DGGML_CUDA=on -DCMAKE_CUDA_ARCHITECTURES=75 -DGGML_AVX512=off"
pip install llama-cpp-python --no-cache-dir

# Option 2: Prebuilt CUDA wheel (example for CUDA 12.4)
pip install llama-cpp-python --only-binary=llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124
```
> **Note for AMD Ryzen 5000U / non-AVX-512 CPUs on Windows:** If a prebuilt wheel raises `OSError: [WinError -1073741795] (0xc000001d)`, download the official `ggml-org/llama.cpp` Windows CUDA release (`llama-*-bin-win-cuda-*-x64.zip` + `cudart-llama-bin-win-cuda-*-x64.zip`) and place the `.dll` files into `llama_bin/`—`config.py` automatically loads `llama_bin/` via `LLAMA_CPP_LIB_PATH`.

#### B. Linux (NVIDIA CUDA)
```bash
CMAKE_ARGS="-DGGML_CUDA=on" pip install llama-cpp-python --no-cache-dir
```

#### C. macOS (Apple Silicon M1 / M2 / M3 / M4 — Metal GPU)
```bash
CMAKE_ARGS="-DGGML_METAL=on" pip install llama-cpp-python --no-cache-dir
```
Apple Silicon's unified memory handles all 11 cartridges easily. On 8 GB MacBooks, keep `N_CTX = 3072` in `config.py`; on 16 GB+ Macs, you can raise `N_CTX = 8192`.

#### D. CPU-Only Laptops / Integrated Graphics (No dGPU)
```bash
pip install llama-cpp-python
```
Set `N_GPU_LAYERS = 0` in `config.py` (and optionally `FLASH_ATTN = False`). The CPU frontal retrieval & MiniLM reranker still run identically.

### 3. Install Remaining Dependencies & Build Cartridges
```bash
pip install -r requirements.txt
git clone --depth 1 https://github.com/ggml-org/llama.cpp
pip install -r llama.cpp/requirements/requirements-convert_lora_to_gguf.txt

# Download base model + convert all 11 cartridges to f16 GGUF (~3-4 GB total disk)
python setup_cartridges.py
# Or starter subset only (raw, hinglish, code, reasoning, math):
python setup_cartridges.py --starter
```

---

## Usage

### Interactive CLI
```bash
python engine.py
```
Available slash commands inside the CLI:
- `/<domain>` (e.g. `/math`, `/code`, `/hinglish`, `/law`, `/raw`) — Force a cartridge standalone, at the start, middle, or end of a prompt (e.g. `what is life /philosophy`).
- `/auto` — Re-enable automatic Stage-1 GBNF routing.
- `/list` — Show all validated cartridges, scales, and descriptions.
- `/clear` — Clear conversation history and reset the KV cache.
- `/help` / `/exit`

### OpenAI-Compatible HTTP Server
Connect **Open WebUI**, **Chatbox**, **Continue**, or any OpenAI SDK client:
```bash
python engine.py --serve --host 127.0.0.1 --port 8080
```
- `GET http://127.0.0.1:8080/v1/models` — Lists `cartridge-llm` (auto-routed) and `cartridge-<domain>` (pinned).
- `POST http://127.0.0.1:8080/v1/chat/completions` — Supports both `stream: true` (SSE) and `stream: false`.

### Run the 12-Prompt Benchmark
```bash
python run_benchmark.py
```
Outputs live per-turn telemetry and incrementally saves the full report to `benchmark_report.md`.

---

## Keywords & Topics
`dynamic-lora` · `gguf` · `llama-cpp` · `llama-cpp-python` · `qwen2-5` · `low-vram` · `gtx-1650` · `local-llm` · `edge-ai` · `gbnf` · `rag` · `deep-research` · `fastembed` · `duckduckgo-search` · `openai-compatible` · `lora-hot-swap`

## License
Released under the [MIT License](LICENSE).
