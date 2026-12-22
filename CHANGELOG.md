# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and versions follow
[Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-22

Initial release of SkinnyRAG, a Python library and command-line tool for graph-free multi-hop retrieval,
with optional answer generation.

### Added

**Indexing and retrieval**

- Index Markdown, plain text and JSONL documents in Milvus Lite, with exact source spans stored in SQLite.
  Indexing uses passage embeddings and a pinned tokenizer, with no LLM or graph construction.
- Retrieve passages with dense search, one MDR requery and one non-generative decision model call per
  question. The Decider scores the first 15 passages of a pool of 50 candidates.
- Python API and CLI for building indexes, searching individual questions and running question files.
  Batch runs save the full ranked pool with source spans for later evaluation or answer generation.

**Models and serving**

- Two benchmark setups. The NVFP4 setup pairs Nemotron-3.5-Embed-8B and Nemotron-3.5-Decision-8B on Blackwell
  GPUs. The BF16 setup pairs Nemotron-3.5-Embed-8B and Perplexity Decider Flash v1.3 on recent CUDA GPUs.
- Local embedding through vLLM and hosted embedding through NVIDIA NIM, DeepInfra and OpenRouter. Support
  for other embedding models through OpenCode Go and OpenAI-compatible servers, with configurable
  dimensions and query and passage instructions.
- Hosted decision calls through OpenRouter and NVIDIA NIM, and a local Perplexity Decider server through
  `skinnyrag serve-decider`. The local server supports fast scoring, optional FP8 and bearer-token authentication.
- CPU-based indexing and retrieval with hosted model APIs. A two-phase batch workflow also lets the embedder
  and Decider run on the same GPU in turn.

**Answer generation**

- `SkinnyRAG.answer`, `skinnyrag ask` and `skinnyrag run --generate` for answering questions from retrieved
  passages through OpenRouter, OpenCode Go, OpenAI-compatible chat APIs or a custom Python generator.
- Four versioned prompts for cited answers, short answers and comparison with HippoRAG 2 and HyperAddress.
  Support for citation checking, abstention, context previews and generation from saved rankings.
- Configurable reader context size, reasoning effort and OpenRouter provider selection, with provider-reported
  cost and model information in batch runs.

**Benchmarks and evaluation**

- Reproducible preparation of MuSiQue, 2Wiki, HotpotQA, NQ and PopQA from the HippoRAG 2 release, with pinned
  benchmark files and separate dev, select and test sets for the three multi-hop benchmarks.
- `skinnyrag eval` and `skinnyrag compare` for retrieval and answer metrics, including recall, All@k, nDCG,
  MRR, exact match, token F1 and paired bootstrap intervals.
- Published benchmark results, latency, throughput, indexing cost, energy use and comparisons with other
  embedding and decision models, including Nemotron-3.5-Embed-1B-NVFP4. See [Benchmarks](docs/benchmarks.md).

**Operational features and documentation**

- SQLite caches for embeddings, decision scores and generated answers, with separate keys for different
  models and routes. Embedding caches can be reused when rebuilding an index.
- Batched requests, connection reuse, retries, configurable rate limits and parallel requests. API keys
  come from environment variables and are masked in errors.
- Python 3.11+ package with optional GPU server dependencies and development tools. CLI help, a quickstart,
  [serving instructions](docs/serving.md), an [answer generation guide](docs/generation.md) and
  [architecture documentation](docs/architecture.md).

### Security

- Exclude `pymilvus` 3.0.6 from the supported dependencies. This version held malicious code that stole credentials on
  import ([MAL-2026-22228](https://osv.dev/vulnerability/MAL-2026-22228),
  [GHSA-3qrm-jmpj-x547](https://github.com/advisories/GHSA-3qrm-jmpj-x547)). PyPI has removed it.
