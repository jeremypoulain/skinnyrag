"""Every parameter of SkinnyRAG, in one place. Prompts are in ``skinnyrag/prompts/``.

Two kinds of values live here:
- **benchmark constants** (sections 1 to 4, with 3b and 4b): changing one is a benchmark-level change; it needs a
  check against the frozen benchmark runs and a CHANGELOG entry;
- **operational defaults** (sections 5 to 9): speed, retries and endpoints; they never change a ranking.

Other modules import these names and define no default value of their own.
Source of the benchmark values: the frozen configuration of the benchmark runs.
"""

from typing import Final

# 1. Retrieval chain (benchmark).
DENSE_TOP_K: Final = 50  # benchmark chain: dense search returns 50 passages
MDR_SEED_COUNT: Final = 3  # benchmark chain: the 3 best dense passages seed the requery
MDR_TOP_K_PER_SEED: Final = 50  # benchmark chain: each seed search returns 50 passages
POOL_SIZE: Final = 50  # benchmark chain: the merged pool keeps 50 passages
DECIDER_INPUTS: Final = 15  # benchmark chain: the Decider scores the first 15 passages of the pool
DEFAULT_TOP_K: Final = 5  # evaluation cutoff of the benchmark runs (R@5, All@5)
READER_PASSAGES: Final = 10  # benchmark reader check: top 10 passages given to the reader

# 2. Embedding model and index (benchmark).
EMBEDDING_MODEL_ID: Final = "nvidia/nemotron-3.5-embed-8b"  # benchmark embedding model
EMBEDDING_DIMENSION: Final = 4096  # full vector length of the benchmark model
EMBEDDING_MAX_TOKENS: Final = 32768  # context length of the model; longer inputs are refused
EMBEDDING_NORM_TOLERANCE: Final = 0.001  # returned vectors must have unit norm within this tolerance
INDEX_METRIC: Final = "COSINE"  # benchmark index: FLAT, cosine; ties broken by (-similarity, passage_id)
# Indexes built by SkinnyRAG store unit vectors, so inner product equals cosine; Milvus Lite searches it 2-2.5 times
# faster. INDEX_METRIC stays in the embedding cache key.
BUILD_INDEX_METRIC: Final = "IP"

# 3. Chunking (benchmark).
CHUNK_MAX_TOKENS: Final = 384  # benchmark chunking, counted with the tokenizer of the embedding model
CHUNK_OVERLAP_TOKENS: Final = 64  # benchmark chunking: overlap between two passages
# The next values enter every passage_id of the benchmark indexes: changing one changes all ids.
CHUNK_TOKENIZER_NAME: Final = "nemotron-3.5-embed"  # tokenizer name in the chunk profile
CHUNK_TOKENIZER_REPO: Final = "nvidia/Nemotron-3.5-Embed-8B-NVFP4"  # the BF16 repository has the same tokenizer.json
CHUNK_TOKENIZER_REVISION: Final = "4b87b4556ec5320fe8fec698c2f56c8dbd3c2040"  # pinned tokenizer revision
CHUNK_TOKENIZER_SHA256: Final = (  # SHA-256 of tokenizer.json at this revision
    "b78fc125e4896d169ab6683914ba1e9515eed36a65faffa2421d4cdb3061de02"
)
CHUNK_PARSER_VERSION: Final = "md-atx-v1"  # parser version in the chunk profile
CHUNK_SPLITTER_VERSION: Final = "section-token-v1"  # splitter version in the chunk profile
TOKENIZER_PATH_VARIABLE: Final = "SKINNYRAG_TOKENIZER_PATH"  # optional path to tokenizer.json

# 3b. Question sets (benchmark).
QUESTION_SET_SIZE: Final = 1000  # dev and select sets: 1,000 questions each, the size of the HippoRAG 2 test set
QUESTION_SET_SEED: Final = 0  # seed of the draw of the dev and select sets

# 3c. Evaluation (benchmark).
EVAL_CUTOFFS: Final = (2, 5, 10, 15, 50)  # benchmark tables k=2, 5, 10; 15 = Decider inputs; 50 = the pool
EVAL_RANK_CUTOFF: Final = 10  # nDCG@10 and MRR@10, as in the benchmark evaluation code
COMPARE_CUTOFF: Final = 5  # paired comparisons use R@5 (benchmark Panel A)
BOOTSTRAP_SAMPLES: Final = 10_000  # benchmark Panel A: 10 000 resamples
BOOTSTRAP_SEED: Final = 20261212  # benchmark Panel A: pre-registered seed

# 4. Decider (benchmark).
DECIDER_MODEL_ID: Final = "perplexity-ai/pplx-decider-flash-v1.3"  # benchmark decision model
DECIDER_REVISION: Final = "3df8d577c17facbdc995536bfb65785f1582a1e6"  # pinned model revision of the benchmark runs
DECIDER_MODE: Final = "isolated"  # cache metadata of the benchmark runs; scoring itself is "context"
DECIDER_FAST: Final = True  # fast path of the benchmark runs

# 4b. NVFP4 setup: the Nemotron decision model (runs on one RTX 5090, 2026-12; see docs/serving.md for the servers).
NEMOTRON_DECISION_MODEL: Final = "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4"  # decision model of the NVFP4 setup
NEMOTRON_DECISION_LAYOUT: Final = "state_sees_no_questions"  # 9x faster than the default layout, no less accurate (dev)

# 5. Embedding routes: endpoints, models and cache namespaces (values of the benchmark runs; the namespaces keep the
#    frozen caches readable, so they are as fixed as the benchmark constants).
OPENROUTER_BASE_URL: Final = "https://openrouter.ai/api/v1"  # every cache namespace is hashed with this URL
NIM_BASE_URL: Final = "https://integrate.api.nvidia.com/v1"  # NVIDIA NIM API
DEEPINFRA_BASE_URL: Final = "https://api.deepinfra.com/v1/openai"  # DeepInfra OpenAI-compatible API
NIM_KEY_VARIABLE: Final = "NVIDIA_NIM_API_KEY"  # key for the NIM route
DEEPINFRA_KEY_VARIABLE: Final = "DEEPINFRA_API_KEY"  # key for the DeepInfra route
OPENROUTER_KEY_VARIABLE: Final = "OPENROUTER_API_KEY"  # key for the OpenRouter route and generation
VLLM_SERVED_MODEL: Final = "nvidia/Nemotron-3.5-Embed-8B-BF16"  # model name served by vLLM in the benchmark runs
NIM_SERVED_MODEL: Final = "nvidia/nemotron-3.5-embed-8b"  # model name on NIM
DEEPINFRA_SERVED_MODEL: Final = "nvidia/Nemotron-3-Embed-8B"  # same 4096-d space; embedded the benchmark requery texts
OPENROUTER_SERVED_MODEL: Final = "nvidia/nemotron-3.5-embed-8b:free"  # model name on OpenRouter
VLLM_NAMESPACE_TAG: Final = b"vllm-bf16-v1\0"  # cache namespace tag of the vLLM route
NIM_NAMESPACE_TAG: Final = b"direct-nim-v1\0"  # cache namespace tag of the NIM route
DEEPINFRA_NAMESPACE_TAG: Final = b"deepinfra-nemotron3-v1\0"  # cache namespace tag of the DeepInfra route
# Two routes for other embedding models; they never serve the benchmark model, so they change no benchmark result.
OPENCODE_GO_EMBEDDING_MODEL: Final = "qwen3-embedding-8b"  # OpenCode Go docs: the Qwen3 Embedding 8B model id
OPENCODE_GO_NAMESPACE_TAG: Final = b"opencode-go-v1\0"  # cache namespace tag of the opencode_go route
OPENAI_COMPATIBLE_NAMESPACE_TAG: Final = b"openai-compatible-v1\0"  # cache namespace tag of openai_compatible

# 6. Embedding clients (operational).
EMBEDDING_BATCH_SIZE: Final = 64  # texts per request, all routes (benchmark runs)
EMBEDDING_MAX_REQUEST_BYTES: Final = 1_048_576  # cap on text bytes per request, so long passages stay small
EMBEDDING_TIMEOUT_SEC: Final = 30.0  # one embedding request (benchmark runs)
VLLM_PARALLEL_REQUESTS: Final = 4  # local server, no rate limit
NIM_PARALLEL_REQUESTS: Final = 2  # not measured yet; to measure before release
DEEPINFRA_PARALLEL_REQUESTS: Final = 4  # DeepInfra rate limits allow 4 (benchmark runs)
OPENROUTER_PARALLEL_REQUESTS: Final = 1  # free model capped at 1 000 calls a day per key
OPENCODE_GO_EMBEDDING_PARALLEL_REQUESTS: Final = 2  # shared plan with a usage limit; not measured
OPENAI_COMPATIBLE_PARALLEL_REQUESTS: Final = 4  # same as vLLM and DeepInfra

# 7. HTTP and retries (operational).
RETRY_MAX_ATTEMPTS: Final = 6  # attempts per request, first try included (benchmark runs)
RETRY_BASE_DELAY_SEC: Final = 2.0  # first retry delay, doubled each time (benchmark runs)
RETRY_MAX_DELAY_SEC: Final = 60.0  # longest retry delay (benchmark runs)
RETRY_STATUSES: Final = frozenset({408, 429, 500, 502, 503, 504})  # HTTP statuses retried (benchmark runs)
DECIDER_TIMEOUT_SEC: Final = 120.0  # one Decider call of 15 passages (benchmark runs)
DECIDER_RETRY_MAX_ATTEMPTS: Final = 5  # attempts per Decider call (benchmark runs)
DECIDER_RETRY_BASE_DELAY_SEC: Final = 5.0  # first Decider retry delay (benchmark runs)
DECIDER_RETRY_STATUSES: Final = frozenset({503})  # the Decider server answers 503 while it loads
DECIDER_KEY_VARIABLE: Final = "SKINNYRAG_DECIDER_API_KEY"  # hosted Decider endpoints only
DECIDER_OPENROUTER_MODEL: Final = "perplexity/pplx-decider-flash-v1.3:free"  # same model on OpenRouter, free
SQLITE_MAX_KEYS_PER_QUERY: Final = 900  # below SQLite's 999 bound parameters on old builds

# 8. Bulk runs (operational).
BULK_CHUNK_SIZE: Final = 256  # questions per stage-wise chunk in bulk runs (benchmark runs)
DECIDER_PARALLEL_REQUESTS: Final = 1  # one GPU behind a self-hosted server; raise for a hosted endpoint
DECIDER_SERVER_HOST: Final = "127.0.0.1"  # serve-decider binds locally only; reach it through an SSH tunnel
DECIDER_SERVER_PORT: Final = 8200  # serve-decider port of the benchmark runs
DECIDER_SERVER_MAX_BODY_BYTES: Final = 32 * 1024 * 1024  # largest /score request body accepted (benchmark server)
INDEX_BATCH_PASSAGES: Final = 1024  # passages per embed-then-insert step at indexing; memory vs fewer inserts
DOWNLOAD_TIMEOUT_SEC: Final = 300.0  # one benchmark file download (the largest is about 100 MB)

# 9. Generation (not a benchmark result; the benchmark reader check used these values).
OPENCODE_GO_BASE_URL: Final = "https://opencode.ai/inference/go/openai/v1"  # OpenCode Go OpenAI-compatible endpoint
OPENCODE_GO_KEY_VARIABLE: Final = "OPENCODE_GO_API_KEY"  # key for the opencode_go provider
OPENCODE_GO_SESSION_HEADER: Final = "x-opencode-session"  # OpenCode Go docs: chat requests need a session id
GENERATION_MAX_TOKENS: Final = 8192  # benchmark reader check: room for reasoning models
GENERATION_TEMPERATURE: Final = 0.0  # benchmark reader check: greedy decoding
GENERATION_TIMEOUT_SEC: Final = 120.0  # long answers from reasoning models
READER_PROMPT_VERSION: Final = "reader_v1"  # skinnyrag/prompts/reader_v1.txt
RAG_PROMPT_VERSION: Final = "rag_v1"  # skinnyrag/prompts/rag_v1.txt: cited answers, the default for users
HIPPORAG_PROMPT_VERSION: Final = "hipporag_qa_v1"  # HippoRAG 2 rag_qa_musique.py at commit d5c8329, its QA for all sets
HYPERADDRESS_PROMPT_VERSION: Final = "hyperaddress_qa_v1"  # HyperAddress-dev analysis/answer.py at 92912c9 (EM/F1)
ABSTENTION_TEXT: Final = "Insufficient evidence."  # the exact abstention reply of rag_v1
