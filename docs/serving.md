# Serving the models

SkinnyRAG uses an embedder and a decision model for retrieval. You can use hosted APIs or run both servers locally.

## Choose a setup

| Hardware | Setup | What to expect |
|---|---|---|
| No GPU | [Hosted routes](#without-a-gpu-hosted-routes) | Network latency and provider rate limits |
| 16 GB Blackwell | [NVFP4 with reduced memory settings](#nvfp4-memory-settings) | Tested with memory caps on a 32 GB card |
| 24 GB, live search | [FP8 embedder and Decider](#fp8-for-live-search) | Some rankings change |
| 24 GB, question file | [BF16 in two phases](#memory-on-one-card) | Run one server at a time |
| 32 GB Blackwell | [NVFP4](#the-nvfp4-setup-blackwell-gpus) | Requires a pinned vLLM nightly build |
| 32 GB, other recent CUDA GPUs | [BF16](#memory-on-one-card) | Reduce batch sizes and leave the display off the card |
| 48 GB | [BF16](#memory-on-one-card) | Both servers fit with room to spare |

For smaller models that can run on a CPU or small GPU, see [Other embedding models](#other-embedding-models).

## Without a GPU: hosted routes

Both models are also reachable through hosted APIs, so SkinnyRAG runs without a GPU.

- **Embedder:** three hosted routes serve Nemotron-3.5-Embed-8B: NVIDIA NIM, DeepInfra and OpenRouter (`embedder="openrouter"` in Python). On DeepInfra, SkinnyRAG calls the older version, Nemotron-3-Embed-8B, as in the benchmark runs. The 3.5 model keeps that text model unchanged, so the text vectors are the same.
- **Decider:** `decider="openrouter"` uses the free Perplexity Decider Flash v1.3 on OpenRouter. OpenRouter serves a dated snapshot of the model, not the pinned checkpoint of `serve-decider`. Its scores are lower (about three quarters of the local ones), and two passages with close scores can swap places. If you use `min_score`, choose it on the route you use. The two kinds of scores are cached apart.
- **Keys:** the OpenRouter routes read the key from `OPENROUTER_API_KEY`. [`.env.example`](../.env.example) lists every variable.
- **Rate limits:** free tiers limit the requests per minute. Set `requests_per_minute` in `EmbedderSettings` or `DeciderSettings` (or `--decider-requests-per-minute` on the command line) to space the requests. This avoids the HTTP 429 answers of the per-minute limit; daily limits still apply.
- **Latency:** each call leaves the machine. Expect close to one second per call to the hosted embedding API, where a local server takes a few tens of milliseconds.

- **The NIM API** also serves Nemotron 3.5 Decision. Use `--decider https://integrate.api.nvidia.com/v1`, `--decider-model` with the model name on NIM, and the key in `NVIDIA_NIM_API_KEY`. The model on NIM isn't the NVFP4 checkpoint, so its scores aren't those of the NVFP4 setup.

## Before you start

For local serving, install the tools for your setup. The commands below pin the tested package versions.

- **Both setups** need the Hugging Face CLI. Install it with `pip install -U huggingface_hub` or `uv tool install "huggingface_hub[cli]"`.
- **NVFP4** uses uv. Install it with `curl -LsSf https://astral.sh/uv/install.sh | sh`.
- **BF16** needs Python 3.12 or newer for the Decider SDK. SkinnyRAG itself also runs on 3.11. Install the CUDA toolkit (`nvcc`) to compile `causal-conv1d`.
- **On Ubuntu or Debian**, install `python3.12-venv` for `python -m venv` and `python3.12-dev` for the Python headers vLLM needs at startup. Match the package versions to your Python version.

If vLLM reports `Python.h: No such file or directory`, check the headers. With uv, you can also run `uv python install 3.12` and add `--managed-python` to each `uv venv` command.

## The NVFP4 setup (Blackwell GPUs)

On Blackwell GPUs (RTX 50 series), both Nemotron models run on vLLM. This setup was faster and more accurate on MuSiQue and PopQA than the BF16 setup. Follow [Before you start](#before-you-start) first.

### NVFP4 memory settings

The commands below use the 32 GB settings. For a smaller budget, change the memory share on each server and the context length on the decision server.

| Setting | GPU memory | Notes |
| --- | --- | --- |
| Embedder 0.30, decision server 0.35 | about 17 GB after start, 26 GB after 5,000 searches, 30 GB after indexing | the setup of the benchmark results; use a 32 GB card |
| Embedder 0.19, decision server 0.26, `--max-model-len 8192` | just under 16 GB at the peak | for a 16 GB budget; same top 5 in my test, run with memory caps on a 32 GB card |

Both servers keep the memory they reach, so the use grows during the first requests. The numbers of the first row are for the whole card. To get memory back after indexing, restart the embedder.

With the 16 GB budget, keep `--max-model-len 8192`: 15 passages of the benchmarks fit in it. Raise it for corpora with long passages. On a real 16 GB card, the margin is about 0.3 GB, so a card that also drives a display may not have enough memory.

**A large corpus.** Index it with the embedder alone on the card and a larger share (for example `--gpu-memory-utilization 0.85`), then restart the embedder at 0.30 next to the decision server.

### 1. Start the embedder

Run this in the first terminal. Wait for the embedder to start before launching the decision server so each gets its share of GPU memory.

```bash
# Embedder: vLLM 0.34.0 (vLLM 0.35.0 failed to start on a driver for CUDA 13.0)
uv venv --python 3.12 embed-env && uv pip install --python embed-env "vllm==0.34.0"
hf download nvidia/Nemotron-3.5-Embed-8B-NVFP4 --revision 4b87b4556ec5320fe8fec698c2f56c8dbd3c2040 \
  --local-dir nemotron-embed-nvfp4
embed-env/bin/vllm serve nemotron-embed-nvfp4 --served-model-name nvidia/Nemotron-3.5-Embed-8B-NVFP4 \
  --runner pooling --dtype bfloat16 --max-model-len 1024 --gpu-memory-utilization 0.30 \
  --pooler-config '{"seq_pooling_type":"MEAN","use_activation":true}' --chat-template-content-format openai \
  --max-num-seqs 1024 --max-num-batched-tokens 32768 --host 127.0.0.1 --port 8001
```

### 2. Start the decision server

Leave the embedder running. In a second terminal, install the pinned nightly build and start the decision server.

```bash
uv venv --python 3.12 decision-env && uv pip install --python decision-env --pre vllm \
  --extra-index-url https://wheels.vllm.ai/b66b8efad5f0020a9df0249ab1fff420c6dfc2a9 --index-strategy unsafe-best-match
hf download nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4 --revision ef1a265d1bb1cf78685ef48cf249a9e3e0b28535 \
  --local-dir nemotron-decision-nvfp4
VLLM_BATCH_INVARIANT=1 decision-env/bin/vllm serve nemotron-decision-nvfp4 \
  --served-model-name nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4 \
  --max-model-len 16384 --max-num-batched-tokens 16384 --gpu-memory-utilization 0.35 \
  --hf-overrides.decision_attention_layout state_sees_no_questions --host 127.0.0.1 --port 8300
```

### 3. Build the index and search

In a third terminal, build a fresh index with the NVFP4 embedder. Its vectors differ from BF16 vectors, so don't reuse a BF16 index.

```bash
skinnyrag index docs/ --out my_index --embedder http://127.0.0.1:8001/v1
skinnyrag search my_index "Who directed the sequel?" \
  --embedder http://127.0.0.1:8001/v1 --decider http://127.0.0.1:8300/v1
```

### URLs, caching and scoring

- **How SkinnyRAG reads the URLs.** For an embedder URL with no `--embedder-model`, SkinnyRAG asks the server which model it serves (`GET /v1/models`) and uses that name. A Decider URL that ends with `/v1` is a Nemotron 3.5 Decision server; any other URL is a `skinnyrag serve-decider` server. With `--cache-only`, no request is sent, so give `--embedder-model nvidia/Nemotron-3.5-Embed-8B-NVFP4` to read the NVFP4 vectors from the cache.
- **The decision call** goes to `POST /v1/systemone`. The client sends the same numbered context as the Decider server, asks for the fast attention layout (`state_sees_no_questions`), and turns each "yes" probability into a score with `log(p / (1 - p))`. Before its first call, the client checks that `GET /v1/models` lists the model. Its scores are cached apart from the Decider scores.
- **The attention layout.** The default layout of the model also lets each passage see its own question. In my test on dev questions, it was about 9 times slower and not measurably more accurate, so SkinnyRAG always asks for the fast layout.

## The BF16 setup

This setup pairs the Nemotron BF16 embedder on vLLM with Perplexity Decider Flash v1.3. Check the [local requirements](#before-you-start) and choose your memory settings before starting either server.

### Memory on one card

| Server | GPU memory | Notes |
| --- | --- | --- |
| vLLM embedder, BF16 | about 17 GB | with the command below, on a 24 GB card |
| vLLM embedder, FP8 | about 10 GB | `--quantization fp8_per_tensor --gpu-memory-utilization 0.40` (see below) |
| Decider, fast path | about 10 GB after the warmup | the reference path (`--no-fast`) kept up to 20 GB |
| Decider, fast path with `--fp8` | about 7 GB | slower, and changes a few rankings (see the options below) |

**24 GB (RTX 4090)**

For a question file, run the servers in two phases to keep BF16 rankings.

1. Start the [embedder](#embedding-server-vllm) alone. Add `--embed-ahead --embedding-cache vectors.sqlite3` to your `skinnyrag run` command.
2. Stop vLLM and start the [Decider](#decider-server-skinnyrag-serve-decider). Replace `--embed-ahead` with `--cache-only`, keep the same embedding cache and set `--decider http://127.0.0.1:8200`.

For live search, use the [FP8 embedder](#fp8-for-live-search). Both servers fit, but some rankings change.

**32 GB (RTX 5090)**

Start vLLM first. Replace the corresponding flags in the embedder command with these values before starting the Decider.

```bash
--max-model-len 1024 --max-num-seqs 256 --max-num-batched-tokens 8192 --gpu-memory-utilization 0.55
```

- Peak memory reached 31.7 GB while indexing 12,000 passages and answering 500 questions. Use a card that doesn't drive a display.
- Four concurrent clients worked. Eight caused the Decider to run out of memory.
- Keep both batch limits. With 1024 sequences and 32768 tokens, the embedder ran out of memory during indexing.
- For a large corpus, index with the embedder alone before starting the Decider.

**48 GB**

Both servers fit. Set `--gpu-memory-utilization 0.55` on the embedder.

### Embedding server (vLLM)

Use a separate virtual environment. vLLM 0.35.0 pins torch 2.14.0 and transformers below 5.26, which conflict with the SkinnyRAG `[server]` extra.

The command below gives vLLM the card to itself. For a shared card, apply the [memory settings](#memory-on-one-card) above.

```bash
python -m venv vllm-env && vllm-env/bin/pip install "vllm==0.35.0"
vllm-env/bin/vllm serve nvidia/Nemotron-3.5-Embed-8B-BF16 \
  --served-model-name nvidia/Nemotron-3.5-Embed-8B-BF16 \
  --dtype bfloat16 --max-model-len 8192 \
  --max-num-seqs 1024 --max-num-batched-tokens 32768 \
  --gpu-memory-utilization 0.95 --api-server-count 2 \
  --chat-template-content-format openai \
  --host 127.0.0.1 --port 8000
```

Then give the URL to SkinnyRAG: `--embedder http://127.0.0.1:8000/v1`.

- `--served-model-name` must stay `nvidia/Nemotron-3.5-Embed-8B-BF16`: the client sends this name.
- `--chat-template-content-format openai` lets vLLM read the content parts that the client sends to `/v2/embed`.
- `--max-num-seqs` and `--max-num-batched-tokens` let vLLM put many texts of an indexing run in one batch. The client sends 64 texts per request and keeps 4 requests in flight.
- `--api-server-count 2` runs two HTTP front ends, so reading JSON doesn't slow the GPU work.
- `--gpu-memory-utilization 0.95` is for a card used by vLLM alone. Lower it to share the card (see above).

#### FP8 for live search

On a 24 GB card, start vLLM first. Use these flags in place of the model name and memory settings above.

```bash
--served-model-name nvidia/Nemotron-3.5-Embed-8B-FP8 \
  --quantization fp8_per_tensor --gpu-memory-utilization 0.40
```

Use the BF16 checkpoint as before. At 0.45, vLLM took about 13.5 GB and the Decider ran out of memory on long questions.

Serve FP8 under its own model name (`--served-model-name nvidia/Nemotron-3.5-Embed-8B-FP8`, and the same `--embedder-model` in SkinnyRAG): the model name is part of the cache key, so FP8 vectors never mix with BF16 ones in a cache.

vLLM can load the embedder in FP8 (`--quantization fp8_per_tensor`), which halves its memory, so it fits next to the Decider on a 24 GB card. Questions and requery texts are then embedded in FP8 and searched in an index built in BF16. The recall stays close to BF16: in an early test, four of the five benchmarks moved by 0.2 point of R@5 at most, and PopQA lost a little less than 1 point. Use BF16 when you have the memory.

### Decider server (`skinnyrag serve-decider`)

This server runs Perplexity Decider Flash v1.3, the decision model of the BF16 setup, for GPUs older than Blackwell.

In a second terminal, use the SkinnyRAG environment. The checkpoint includes the Decider SDK (`pplx_decider`) in its `source` folder. The server loads it directly. Don't install the SDK separately because its dependencies conflict with `[server]`.

```bash
pip install "skinnyrag[server]"            # torch, torchvision, transformers, flash-linear-attention, Pillow
pip install "causal-conv1d==1.7.0"         # compiled on install: needs the CUDA toolkit (nvcc)
hf download perplexity-ai/pplx-decider-flash-v1.3 \
  --revision 3df8d577c17facbdc995536bfb65785f1582a1e6 --local-dir pplx-decider-flash-v1.3
skinnyrag serve-decider --checkpoint-path pplx-decider-flash-v1.3
```

### Build the index and search with BF16

With both BF16 servers running, use a third terminal.

```bash
skinnyrag index docs/ --out my_index --embedder http://127.0.0.1:8000/v1
skinnyrag search my_index "Who directed the sequel?" \
  --embedder http://127.0.0.1:8000/v1 --decider http://127.0.0.1:8200
```

### Decider performance

- **The fast path** (on by default) packs the 15 passages and their questions into one GPU call. On an RTX 4090, it's about 6 times faster than the reference path (`--no-fast`), with almost always the same ranking.
- **The two GPU kernels**, flash-linear-attention and causal-conv1d. Without causal-conv1d, transformers falls back to a much slower PyTorch loop. The server logs a warning at startup when one of them is missing.
- **A warmup at startup** on a full 15-passage question, so the first real question pays no compilation. `/health` answers 503 until the warmup is done; the client waits for it.
- **One GPU call at a time.** Several runs can share the server; `elapsed_ms` in the answer counts only the model call, not the wait for the GPU.
- **No Nagle delay.** The server sends each reply at once instead of waiting about 40 ms for the client's acknowledgement.

### Decider options and remote access

- `--fp8` turns on FP8 matrix products in the fast path. It needs an RTX 40 series card (Ada) or newer. It saves about 3 GB, but on an RTX 4090 each call takes about 1.4 times longer, and a few rankings change. Use it only when memory is short. `/health` reports `fp8`, and the client logs a warning when it's on.
- The server listens on 127.0.0.1:8200. From another machine, reach it through an SSH tunnel: `ssh -N -L 8200:127.0.0.1:8200 <gpu-host>`, then `--decider http://127.0.0.1:8200`.
- **A key for a shared server.** Set `SKINNYRAG_DECIDER_API_KEY` before you start `serve-decider`: the server then answers only requests that carry this key as a bearer token (HTTP 401 for the others). Set the same variable on each client machine; SkinnyRAG sends it when it's set. Behind HTTPS (for example a reverse proxy), the server can then be shared by a team. The server logs a warning when it listens on another address than 127.0.0.1 with no key.

If memory is tight next to another server, starting the Decider with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` may let PyTorch keep less unused memory. It doesn't change the scores.

## Other embedding models

The chain also works with other embedding models. Two routes send their requests:

- `opencode_go`: Qwen3-Embedding-8B on OpenCode Go. It reads the key from `OPENCODE_GO_API_KEY`.
- `openai_compatible`: any server with an OpenAI-style `POST /embeddings` API. That can be a hosted API, such as DeepInfra, or a server on your own machine. Give its URL (`--embedder-url`) and its model name (`--embedder-model`). It sends no key, unless `--embedder-key-env` names the variable that holds one.

These models aren't part of the benchmark setups. Ten of them are scored in [Other embedders](benchmarks.md#other-embedders), from 8B down to 22M parameters. With Nemotron-3.5-Embed-1B, the chain is within 3 points of the main setup, and with Harrier-OSS-v1-0.6B, within 4. Nemotron-3.5-Embed-1B doesn't need these two routes: it uses the same vLLM route as the main setup ([command](#nemotron-1b-on-vllm)).

### Model instructions

Many models expect an instruction in front of each question. Give it with `--embedder-query-instruction` (`query_instruction` in `EmbedderSettings`). The chain puts it in front of each question and each requery text. A few models also expect one in front of each passage: give it to `skinnyrag index` with `--embedder-passage-instruction` (`passage_instruction`). Copy the exact text from the model card: one space can matter. In bash, `$'...'` writes the line break:

| Model | Vectors | Query instruction (model card) | Passage instruction |
|---|---|---|---|
| Qwen3-Embedding-8B | 4096 | `$'Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:'` | none |
| Qwen3-Embedding-0.6B | 1024 | the same text | none |
| Harrier-OSS-v1-0.6B | 1024 | the same text, with a space after `Query:` | none |
| EmbeddingGemma 2 | 768 | `'task: search result \| query: '` | `'title: none \| text: '` |

Give `--embedder-dimension` when the model doesn't make 4096-d vectors. Index and search with the same model, dimension and route. SkinnyRAG scales every vector of these two routes to length 1, so the inner product of the index is the cosine.

### Nemotron 1B on vLLM

[Nemotron-3.5-Embed-1B-NVFP4](https://huggingface.co/nvidia/Nemotron-3.5-Embed-1B-NVFP4) is the small sibling of the main embedder: 1.55B parameters and 2048-d vectors, so an index takes half the memory. Its weights take 1.25 GiB on the GPU. Like the 8B, it needs a Blackwell GPU. vLLM 0.32.0 is the version NVIDIA tested for it, and the one I used:

```bash
uv venv --python 3.12 embed-1b-env && uv pip install --python embed-1b-env "vllm==0.32.0" "transformers==5.19.0"
hf download nvidia/Nemotron-3.5-Embed-1B-NVFP4 --revision 568022c49584f4b9b596f43070ec9b1f5e7480e5 \
  --local-dir nemotron-embed-1b-nvfp4
embed-1b-env/bin/vllm serve nemotron-embed-1b-nvfp4 --served-model-name nvidia/Nemotron-3.5-Embed-1B-NVFP4 \
  --runner pooling --dtype bfloat16 --max-model-len 2048 --gpu-memory-utilization 0.25 \
  --pooler-config '{"seq_pooling_type":"MEAN","use_activation":true}' --chat-template-content-format openai \
  --max-num-seqs 1024 --max-num-batched-tokens 32768 --host 127.0.0.1 --port 8001
```

Give the vector length when you index and when you search. The model needs no instruction: vLLM adds its prefixes.

```bash
skinnyrag index docs/ --out index-nemotron1b --embedder http://127.0.0.1:8001/v1 --embedder-dimension 2048
skinnyrag search index-nemotron1b "Who directed the film?" --embedder http://127.0.0.1:8001/v1 \
  --embedder-dimension 2048 --decider http://127.0.0.1:8300/v1
```

### Hosted examples

Qwen3-Embedding-8B on OpenCode Go:

```bash
skinnyrag index docs/ --out index-qwen8b --embedder opencode_go --cache qwen8b.sqlite3
skinnyrag search index-qwen8b "Who directed the film?" --embedder opencode_go \
  --embedder-query-instruction $'Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:' \
  --decider openrouter
```

Qwen3-Embedding-0.6B on DeepInfra:

```bash
skinnyrag index docs/ --out index-qwen06b --embedder openai_compatible \
  --embedder-url https://api.deepinfra.com/v1/openai --embedder-model Qwen/Qwen3-Embedding-0.6B \
  --embedder-dimension 1024 --embedder-key-env DEEPINFRA_API_KEY
```

### Local CPU or small GPU

A 0.6B model can run locally with an OpenAI-style `/embeddings` server such as llama.cpp's `llama-server` or Text Embeddings Inference. The Decider still needs a server or hosted route.

For `llama-server`, use these settings.

- Match the model card's pooling method. Use `--pooling last` for Qwen3-Embedding and Harrier or `--pooling mean` for EmbeddingGemma 2.
- Set `--parallel 4` or higher. SkinnyRAG sends four requests at once.
- Disable the prompt cache with `--cache-ram 0 --no-cache-prompt`. Otherwise the server copies its state to RAM after every text. On a GTX 1080 that took about 0.5 seconds per passage and requests exceeded the 30-second timeout.

Point SkinnyRAG at the server with `--embedder-url http://127.0.0.1:8080/v1`.
