# Architecture

SkinnyRAG has two paths. Indexing runs once per corpus. Search runs once per question.

Some terms used in this file:

- A **passage** is one chunk of text from a document. It keeps its exact place in the source document.
- A **seed passage** is one of the 3 best passages from the dense search.
- The **requery** embeds the question together with each seed passage. The index is then searched again.
- The **pool** is the candidate list that the dense search and the requery searches build together. It keeps 50 passages.
- A **Decider call** is one non-generative LLM call at query time to the decision model. It scores the first 15 passages of the pool and writes no text. "Decider" names this role. Two models can fill it: Nemotron-3.5-Decision-8B (NVFP4 setup) or Perplexity Decider Flash v1.3 (BF16 setup).
- A **setup** is one pair of models that runs the chain: the NVFP4 setup (main setup, Blackwell GPUs) or the BF16 setup (any CUDA GPU). [serving.md](serving.md) gives the commands for both.
- An **embedding route** is one way to reach an embedding model. Four routes serve the benchmark model: a local vLLM server, NVIDIA NIM, DeepInfra and OpenRouter. Two serve other models: OpenCode Go (Qwen3-Embedding-8B) and `openai_compatible`, any server with an OpenAI-style `/embeddings` API.

The benchmark constants in `skinnyrag/defaults.py` are frozen: the code doesn't change them.

The chart below is the reference. The README shows the same chain as a figure ([`assets/how_it_works.webp`](../assets/how_it_works.webp)); when the chain changes, update both.

```mermaid
flowchart TD
    subgraph indexing["Indexing (once per corpus, no LLM)"]
        docs[Documents] --> chunk["Chunking<br/>384 tokens, overlap 64, exact source spans"]
        chunk --> pemb["Passage embeddings<br/>Nemotron-3.5-Embed-8B (NVFP4 or BF16), 4096-d"]
        pemb --> idx[("Milvus Lite index (FLAT, inner product on unit vectors)<br/>+ passages.sqlite + manifest.json")]
    end

    subgraph search["Search (per question)"]
        q[Question] --> qemb[Query embedding]
        qemb --> dense["Dense search, top 50"]
        dense --> seeds["3 best passages = seeds"]
        seeds --> mdremb["Embed 'question\nseed' × 3"]
        mdremb --> mdrsearch["3 searches, top 50 each"]
        mdrsearch --> rr["Round-robin merge of the 3 lists"]
        dense --> inter["Interleave with the dense list, keep 50 (pool)"]
        rr --> inter
        inter --> decider["Decider: first 15, in pool order<br/>one call, no text generated<br/>Nemotron 3.5 Decision or Perplexity Decider Flash v1.3"]
        decider --> rerank["15 sorted by score + rest of the pool in order"]
        rerank --> out["Top 5 (evaluation) / top 10 (reader)"]
    end

    subgraph generation["Generation (optional, full RAG)"]
        gen["Chat completion on the top 10<br/>OpenRouter, OpenCode Go, any OpenAI-compatible server,<br/>or a generator of your own"] --> ans[Answer]
    end

    out --> gen

    idx -.-> dense
    idx -.-> mdrsearch
```

## Design choices

- **No graph and no LLM at indexing.** Indexing embeds each passage once. That's the whole indexing cost.
- **One non-generative LLM call at query time, per question.** The Decider reads the first 15 passages of the pool together, in pool order. It returns one score for each passage: the model's score for "yes, this passage helps" minus its score for "no". Above 0, the model leans to "yes". It writes no text. There's no decoding and no generated output to parse.
- **The pool order doesn't change.** A decision model can give different scores if it sees the candidates in a different order. In a dev test, shuffling the 15 passages changed the top 5 of more than half the questions, but not the mean recall ([Order of the passages](benchmarks.md#order-of-the-passages)). So the Decider always sees the candidates in pool order, and the same question on the same index always gives the same top 5.
- **Generation is a separate stage.** The optional answer step runs after retrieval. It doesn't change the retrieval result. The claim "one non-generative LLM call at query time" describes retrieval only. It doesn't describe generation.
- **Cheap updates.** A rebuild after adding documents costs only the embeddings of their new passages: with the same embedding cache (`skinnyrag index --cache`), every passage already embedded comes from the cache. Today the library rebuilds the whole index folder (there's no add or delete command yet), and a new embedding model means embedding every passage again.
- **Few settings.** You set only `top_k`, the index location and the two model servers: their address, and for the NVFP4 setup or a hosted route, the route and model name (plus a rate limit for free tiers). Every other value is a benchmark constant in `defaults.py`.

## The MDR requery

The requery comes from MDR, [Multi-hop Dense Retrieval](https://arxiv.org/abs/2009.12756) (Xiong et al., ICLR 2021). It finds the passage for the second hop of a question.

Take the question "Which country is the director of the film Inception from?". The dense search finds the passage about *Inception*, because the question names the film. That passage says that Christopher Nolan directed it. The passage that answers the question is about Nolan, and the question never names him. The dense search can miss it. Nolan is the bridge: the name that links the two passages.

The requery embeds the question and the seed passage together, as one text: the question, a newline, then the seed text. The bridge name is now part of the query text, so the query vector is close to the passage about Nolan, and the search finds it.

How SkinnyRAG runs it:

1. The 3 best passages of the dense search are the seed passages.
2. Each requery text is embedded in the query role, with the same model as the question. All 3 go in one batched request. MDR trains its own query encoder; SkinnyRAG trains nothing.
3. The 3 requery vectors are searched in one Milvus call, with 50 passages per seed.
4. The 3 lists are merged by round robin: rank 1 of seed 1, of seed 2, of seed 3, then rank 2 of each, and so on.
5. That list alternates with the dense list, dense first: dense rank 1, requery rank 1, dense rank 2, and so on. A passage already in the pool is skipped. The pool keeps the first 50 passages.

Because the lists alternate, the first 15 passages of the pool, which the Decider reads, mix single-hop candidates (from the dense search) and second-hop candidates (from the requery). The Decider scores all 15, so the final top 5 can hold both kinds. The merge order is a benchmark rule: `retrieval/requery.py` must not change it.

## Read the code in this order

You can understand the whole chain from one short method, then open each part only when you need it.

1. **`types.py`**: the words of the library. Passages, hits, search results, stage timings, and the four protocols (`Embedder`, `VectorStore`, `Decider`, `Generator`).
2. **`retrieval/pipeline.py`, `RetrievalPipeline.search_chunk`**: the whole search chain in six lines, one per step. Each step is a method just below it: `_dense_search`, `_select_seeds`, `_requery`, `_build_pools`, `_score_candidates` and `_rank`. The merge rules are in `retrieval/requery.py`, the final order in `retrieval/rerank.py`.
3. **`chain.py`**: the public `SkinnyRAG` class. It opens the parts, runs the pipeline on one question or many, and answers from the passages found.
4. **`clients/`**: how each model server is called. `transport.py` and `cache.py` are shared by the three clients.
5. **The rest, as needed:** `indexing/` (building an index), `eval/` (benchmarks and metrics), `cli/` (the commands) and `server/` (the Decider server).

Each block of the chart above lives in these modules:

| Block of the chart | Modules |
|---|---|
| Chunking | `indexing/documents.py`, `indexing/chunking.py`, `indexing/tokenizer.py` |
| Passage embeddings, query embedding, requery embedding | `clients/embeddings.py`, `clients/embedding_routes.py` |
| Milvus Lite index, dense search, requery searches | `retrieval/store.py`, `indexing/build.py` |
| Seeds, round-robin merge, interleave (pool) | `retrieval/pipeline.py`, `retrieval/requery.py` |
| Decider | `clients/decider.py`, `server/` |
| Sort by score, top 5 or top 10 | `retrieval/rerank.py`, `retrieval/pipeline.py` |
| Generation | `chain.py` (`SkinnyRAG.answer`), `answers.py`, `prompts/`, `clients/generation.py` |

### How the modules depend on each other

An arrow means "imports". `SkinnyRAG` in `chain.py` opens the clients and the store, then hands them to the pipeline. The pipeline itself imports no client: it only knows the protocols of `types.py` (the dashed arrow). So an embedder, a store or a Decider of your own works without a change to the search code.

```mermaid
flowchart TD
    CLI["cli/"] --> RUN["run_file.py<br/>run workflow"]
    CLI --> API["chain.py<br/>SkinnyRAG"]
    CLI --> EVAL["eval/<br/>benchmarks and metrics"]
    CLI --> SERVER["server/<br/>Decider server"]
    RUN --> API
    RUN --> EVAL

    API --> ENDPOINTS["endpoints.py<br/>URL or route name to settings"]
    API --> BUILD["indexing/"]
    API --> PIPE["retrieval/pipeline.py"]
    API --> ANSWERS["answers.py + prompts/"]

    PIPE --> RULES["retrieval/requery.py<br/>retrieval/rerank.py"]
    PIPE -.-> PROTOCOLS["types.py<br/>Embedder, VectorStore, Decider, Generator"]

    BUILD --> STORE["retrieval/store.py"]
    API --> STORE
    API --> EMB["clients/embeddings.py"]
    API --> DEC["clients/decider.py"]
    API --> GEN["clients/generation.py"]

    DEC --> REQUEST["decider_request.py"]
    SERVER --> REQUEST
    EMB --> INFRA["clients/transport.py + clients/cache.py"]
    DEC --> INFRA
    GEN --> INFRA
    GEN --> ANSWERS
```

## Modules

The **Stage** column names the part of the chart above that uses the module. Evaluation measures the search results against the gold passages. "Shared" means every stage uses it.

| Module | Stage | Role |
|---|---|---|
| `types.py` | Shared | The `Embedder`, `VectorStore`, `Decider` and `Generator` protocols. The frozen value objects, such as `Passage`, `Hit`, `SearchResult` and `StageTimings` |
| `defaults.py` | Shared | Every parameter in one place: the frozen constants of the benchmark chain and the operational defaults (endpoints, batch sizes, retries). Each value has a one-line note that names its source |
| `errors.py` | Shared | `SkinnyRAGError` and its subclasses |
| `parallel.py` | Indexing, search | Running the embedding batches and the Decider calls in parallel. When one fails, the calls still waiting are cancelled, so a dead server is reported after one round of retries, not after the whole queue |
| `chain.py` | Indexing, search, generation | `SkinnyRAG` itself. It opens or receives the embedders, the store, the Decider and the generator, and closes what it opened. It runs one question at a time or many questions in chunks, fills the embedding caches ahead of a run, and answers a question from its passages |
| `endpoints.py` | Shared | Turning a URL or route name into embedder and Decider settings, for the Python API and the CLI alike. An embedder URL without a model name gets the name the vLLM server serves; a Decider URL that ends with `/v1` is a Nemotron 3.5 Decision server |
| `run_file.py` | Search, generation, evaluation | The workflow of `skinnyrag run`, without the command line: read a question file, search every question (or reuse the pools of a run file), generate the answers, and write the run file. A failed answer that concerns one question is written to its record and the run goes on; 5 failures in a row stop the run |
| `answers.py` | Generation | The context of a cited answer. Overlapping passages of one document are merged into one numbered block. The `[n]` citations are read back and checked (`read_citations`). It also holds the abstention sentence, and `ReaderOptions`: the prompt, the passages and the `min_score` that the chain reads from any generator |
| `cli/` | Shared (command line) | The commands, one module per group: `search` and `run` (`search.py`), `ask` (`ask.py`), `index` and `prepare` (`index.py`), `eval` and `compare` (`evaluate.py`), `serve-decider` (`serve.py`); the options they share in `_options.py` |
| `clients/transport.py` | Indexing, search, generation | JSON over HTTP for every client. It keeps connections open and reuses them. It retries failed requests. It can space requests for a free tier with a rate limit |
| `clients/cache.py` | Indexing, search, generation | The SQLite caches for vectors, Decider scores and answers |
| `clients/embeddings.py` | Indexing, search | The embedding client and its cache keys. It sends texts in batches, reads the cache first, and runs batches in parallel |
| `clients/embedding_routes.py` | Indexing, search | The embedding routes (local vLLM, NIM, DeepInfra, OpenRouter, OpenCode Go, any OpenAI-compatible server): the request path, the payload and the answer shape of each one |
| `clients/decider.py` | Search | Client for the decision model. A route is the self-hosted Decider server, OpenRouter, or a Nemotron Decision server (vLLM or NIM). Before the first call, it checks which model the server serves. It sends at most 15 passages per call. It can use a cache |
| `clients/generation.py` | Generation | Client for chat completions (OpenRouter, OpenCode Go, or any server with an OpenAI-style chat API). It sends one request per question, reads the reasoning and provider-pin options, reads the citations back, and can use a cache |
| `indexing/documents.py` | Indexing | Loading documents: a folder of `.md` and `.txt` files, or one JSONL file |
| `indexing/chunking.py` | Indexing | Cutting documents into passages of at most 384 tokens. Each passage keeps its offsets (its start and end positions) in the source document |
| `indexing/tokenizer.py` | Indexing | The tokenizer that counts the tokens of each passage: found by path, in the Hugging Face cache, or downloaded once from its pinned revision, and checked against its pinned SHA-256 |
| `indexing/build.py` | Indexing | Building an index: chunk, embed the passages in batches, write them to Milvus Lite |
| `retrieval/store.py` | Indexing, search | The Milvus store. It builds an index in batches, opens an existing index and searches it |
| `retrieval/benchmark_layout.py` | Search | The layout of the frozen benchmark indexes, which the store reads in place: their manifest, collection name and passage spans |
| `retrieval/pipeline.py` | Search | The search stages for one chunk of questions: dense search, requery, pool, Decider call and ranking. It records the time of each stage, and holds `ChainSettings` |
| `retrieval/embed_ahead.py` | Search | Filling the embedding caches ahead of a run, with no Decider call (`SkinnyRAG.embed_ahead`), and counting the cache hits and requests |
| `retrieval/requery.py` | Search | The MDR requery and the interleave merge of ranked lists |
| `retrieval/rerank.py` | Search | The final ranking after the Decider call |
| `prompts/` | Generation | The prompts, as versioned text files. What each prompt version needs (citations, whole documents or a short answer), and the chat messages of one question (`build_messages`) |
| `eval/` | Evaluation | Preparing the five benchmarks (questions, gold spans, gold answers, split). Reading run files, recall metrics (R@k, All@k, nDCG@10, MRR@10), answer metrics (EM, F1, abstentions, answer in context) and the paired bootstrap of `compare`. Standard library only |
| `server/decider.py` | Search (Decider server) | The HTTP side of the Decider server (`skinnyrag serve-decider`): `GET /health` reports the checkpoint identity (503 while the model loads) and `POST /score` returns one true-minus-false margin per passage. It checks the key and the request, binds to 127.0.0.1 by default, and runs one GPU call at a time |
| `server/model.py` | Search (Decider server) | The Decider model behind the server: loading the pinned checkpoint, warmup on a full 15-passage question, and scoring from one numbered context. Needs the `[server]` extra and a CUDA GPU |
| `decider_request.py` | Search | The context request of the Decider (one numbered state, one yes-or-no question per passage), byte-identical to the benchmark server. The server, the OpenRouter route and the Nemotron route all send it |


## Ranking rules

These rules decide the final order. They're benchmark rules: changing one can change the published scores.

1. **Dense search.** Milvus returns the 50 best passages. They're sorted by score, then by passage id when two scores are equal. When several passages tie at rank 50, Milvus decides which ones are cut, as in the benchmark runs.
2. **Requery.** The 3 requery lists (50 passages each, sorted the same way) are merged by round robin. That list alternates with the dense list, dense first. A passage already in the pool is skipped, and the pool keeps 50 passages.
3. **Decider.** The first 15 passages of the pool go to the Decider in pool order. They come back sorted by Decider score, then by passage id when two scores are equal.
4. **Rest of the pool.** Passages 16 to 50 keep their pool order, with their search score as score.
5. **Top k.** `top_k` cuts the final ranking. The default is 5; a reader gets 10.

## Routes and caches

A route is one way to reach a model. Each cache key names the route, so scores or vectors from two routes never mix.

| Model | Route | Requests | Cache |
|---|---|---|---|
| Embedder | local vLLM | `POST /v2/embed` (a final `/v1` in the URL is removed for the requests) | One namespace per model, dimension, route and URL. With the benchmark model and the default endpoints, the keys are those of the benchmark runs, so the frozen caches still hit. |
| Embedder | NVIDIA NIM, DeepInfra, OpenRouter | `POST /embeddings` | Same rule. An OpenRouter proxy URL gets its own namespace. |
| Embedder | OpenCode Go, `openai_compatible` | `POST /embeddings` | One namespace per model, dimension, route and URL. The query namespace also includes the query instruction, and the passage namespace the passage instruction, so a new instruction never reads vectors made with another one. |
| Decider | Decider server (`skinnyrag serve-decider`) | `GET /health` once, then `POST /score` | Keys of the benchmark runs: model, revision and fast mode. |
| Decider | OpenRouter | `POST /decisions` | Own keys: OpenRouter serves a dated snapshot of Perplexity Decider Flash. |
| Decider | Nemotron 3.5 Decision (vLLM or NIM) | `GET /models` once, then `POST /systemone` | Own keys, which include the attention layout. |

## The index folder

`skinnyrag index` writes one folder:

- `milvus.db`: the Milvus Lite FLAT index of passage ids and vectors. New indexes use the inner product on unit vectors (the same ranking as cosine, and faster). The frozen benchmark indexes use cosine, and the store opens them too.
- `passages.sqlite`: the text of each passage and its place in the source document (`source_id`, `source_version`, `start`, `end`). Texts are read when needed, not at open.
- `manifest.json`: how the index was built: embedding model, route and dimension, chunk sizes, number of passages, snapshot id of the corpus, chunking profile id, metric and package version. It's written last, so an index without it is unfinished and can't be opened. Opening refuses a manifest that disagrees with the passage table.
- `.skinnyrag-build`: exists only while a build runs. Running the build again cleans the folder only when this marker is there, so files of another program are never deleted.

Milvus Lite lets one process at a time open an index, and the lock lasts until that process ends. To search one index from two programs at once, give each program its own copy of the index folder.

## Search in bulk

`search_many` and `skinnyrag run` process the questions in chunks of 256. Each stage runs for the whole chunk before the next one: one batched embedding request for the questions, one Milvus call for the dense searches, one for the requery searches, and two passage reads (the seed passages, then the passages the Decider reads). Decider calls can run in parallel when the route allows it; the Decider server of the BF16 setup scores one call at a time. The rankings are the same as with `search`, question by question, and a test checks it.
