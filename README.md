## llamacpp-rerankers

Minimal bash toolkit to run and benchmark local reranker GGUF models via llama.cpp's `/v1/rerank` API.

### Features
- Unified CLI (`main.sh`) for 14 reranker models
- One-liners per model in `scripts/`
- Robust server start/health checks, auto free-port selection
- Safe retry on model-loading/503, JSON request/response helpers
- Benchmark mode across all supported models

### Requirements
- macOS with Homebrew
- llama.cpp v6100+ (`llama-server`, `llama-cli`)
- `jq`, `bc`, `curl`
- Reranker models (GGUF) in `/Users/khs/Downloads/rerankers` by default

Install/check dependencies:

```bash
./install.sh
```

### Model files
Place GGUF files in `MODELS_PATH` (default: `/Users/khs/Downloads/rerankers`). Example filenames used by the scripts:
- BGE: `bge-reranker-v2-m3-Q4_K_M.gguf`, `bge-reranker-base-q4_k_m.gguf`, `bge-reranker-large-q4_k_m.gguf`, `bge-reranker-v2-gemma.Q4_K_M.gguf`
- Jina: `jina-reranker-v1-tiny-en-Q4_K_M.gguf`, `jina-reranker-v2-base-multilingual-Q4_K_M.gguf`, `jina-reranker-m0-Q4_K_M.gguf`
- MS MARCO: `ms-marco-MiniLM-L4-v2.Q4_K_M.gguf`, `ms-marco-MiniLM-L12-v2.Q4_K_M.gguf`
- Qwen: `Qwen3-Reranker-0.6B.Q4_K_M.gguf`, `Qwen3-Reranker-4B.Q4_K_M.gguf`, `Qwen3-Reranker-8B.Q4_K_M.gguf`
- MixedBread AI: `mxbai-rerank-large-v2-Q4_K_M.gguf`
- ColBERT: `colbertv2.0.Q4_K_M.gguf`

Override model directory with `--models-path` or `MODELS_PATH` env.

### Pooling behavior (important)
- Default pooling is `rank` (env `LLAMA_POOLING=rank`).
- Disable pooling (set `LLAMA_POOLING=""`) for: Qwen, MXBAI, ColBERT.
- BGE, Jina, MS MARCO work with `rank` pooling.

### Quick start
Test data lives in `test_data/`.

Run a specific model via the unified CLI:

```bash
./main.sh --reranker bge-v2-m3 --test-file test_data/test_simple.json
```

Benchmark all supported models:

```bash
./main.sh --reranker all --benchmark --test-file test_data/test_simple.json
```

Run a model-specific script:

```bash
./scripts/jina_reranker.sh --test-file test_data/test_simple.json --model jina-v2
./scripts/msmarco_reranker.sh --test-file test_data/test_simple.json --model msmarco-l12
```

### Supported rerankers
- Working: `bge-base`, `bge-large`, `bge-v2-m3`, `bge-v2-gemma`, `jina-tiny`, `jina-v2`, `jina-m0`, `msmarco-l4`, `msmarco-l12`
- Pooling-incompatible (set `LLAMA_POOLING=""`): `qwen-0.6b`, `qwen-4b`, `qwen-8b`, `mxbai`, `colbert`

### Server details
The toolkit starts `llama-server` with safe defaults:
- Flags: `--reranking --embedding --ctx-size 512 --batch-size 32 --threads 4 --verbose`
- Port: auto-selected free port (unless you pass `--server --port` in `main.sh`)
- Endpoint: `http://localhost:<port>/v1/rerank`

### Troubleshooting
- Model file not found: ensure GGUF files exist under `MODELS_PATH`.
- Pooling error like "RANK pooling requires ...": set `LLAMA_POOLING=""` (Qwen/MXBAI/ColBERT).
- Port already in use: the scripts auto-pick a free port; avoid exporting a fixed `PORT` unless using server mode.
- Missing dependencies: re-run `./install.sh`.

### Project layout
- `main.sh` – unified CLI
- `scripts/` – per-model runners
- `utils/` – logging, server, JSON helpers
- `test_data/` – example JSON queries and documents

### License
MIT (add your preferred license if different).


