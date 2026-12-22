<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/jeremypoulain/skinnyrag/main/assets/logo/skinnyrag-logo-dark.svg" />
    <img src="https://raw.githubusercontent.com/jeremypoulain/skinnyrag/main/assets/logo/skinnyrag-logo-light.svg" width="364" alt="SkinnyRAG logo" />
  </picture>
</div>

<p align="center"><strong>Multi-hop RAG without a knowledge graph</strong><br/>A simple, fast, graph-free retrieval baseline: one requery, one decision call, no LLM at indexing.</p>

<p align="center">
  <a href="https://pypi.org/project/skinnyrag/"><img src="https://img.shields.io/pypi/v/skinnyrag?logo=pypi&amp;logoColor=white" alt="PyPI version"/></a>
  <a href="#quickstart"><img src="https://img.shields.io/badge/Python-%3E%3D3.11-3776AB?logo=python&amp;logoColor=white" alt="Python ≥ 3.11"/></a>
  <a href="https://github.com/jeremypoulain/skinnyrag/actions/workflows/tests.yml"><img src="https://github.com/jeremypoulain/skinnyrag/actions/workflows/tests.yml/badge.svg?branch=main" alt="Tests"/></a>
  <a href="https://github.com/jeremypoulain/skinnyrag/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-green" alt="License: MIT"/></a>
</p>

<p align="center">
  <a href="#how-it-works">🏗️ <strong>How it works</strong></a> |
  <a href="#results">📊 <strong>Results</strong></a> |
  <a href="#is-it-for-you">🎯 <strong>Is it for you?</strong></a> |
  <a href="#quickstart">⚡ <strong>Quickstart</strong></a> |
  <a href="https://github.com/jeremypoulain/skinnyrag/blob/main/docs/architecture.md">📚 <strong>Docs</strong></a>
</p>

> Who was born first, the director of *Jaws* or the director of *Alien*?

The question names two films, but the answer is in the biographies of two people it never mentions. A single dense search may find both films and still miss the directors. Graph-based RAG can follow the link from film to director, but usually building the graph often takes an LLM pass over the whole corpus upstream.

**SkinnyRAG looks for the missing passages at query time, without a graph.** It searches once, then searches again with the question and the best passages found: the film's passage names the director, so the second search can find them. A decision model then ranks the results in one call. (It's Ridley Scott, by nine years.)

**Why this project?** Two things changed in 2026: open embedding models got much better, and decision models arrived, which can rank a whole list of passages in one call without writing any text. I wanted to see how far these two building blocks could take multi-hop retrieval in a simple chain, with no graph, no training and no fine-tuning. The result is a practical baseline you can use directly or compare your own system against. It's in the same spirit as [NLPlay](https://github.com/jeremypoulain/nlplay), my toolbox of (old 😉) NLP models.

- **No LLM to build the index.** 11,748 passages in 47 s on one RTX 5090.
- **Fast.** 0.24 s per question, with both models on one consumer GPU. No GPU, no problem: it also runs on hosted APIs.
- **Strong recall.** 86.0 mean recall@5 on the five HippoRAG 2 benchmarks, against 72.5 for dense search alone ([results](#results)).
- **Less work for the decision model.** One call on 15 passages, about 3,000 input tokens per question. [SAG2](https://arxiv.org/abs/2610.22588) sends about 103,000 with the same model family ([details](https://github.com/jeremypoulain/skinnyrag/blob/main/docs/benchmarks.md#other-recent-methods)).

> **Status: alpha.** The API can still change between releases.

## How it works

<p align="center">
  <img src="https://raw.githubusercontent.com/jeremypoulain/skinnyrag/main/assets/how_it_works.webp" width="900" alt="SkinnyRAG architecture: indexing once per corpus with no LLM; search with a dense search, an MDR requery from the 3 best passages, a pool of 50 and one call to the decision model on the first 15; optional generation from the top 10." />
</p>

1. A **Dense vector search** finds the passages whose embeddings are closest to the question's.
2. An **MDR requery** embeds the question together with each of the 3 best passages and searches again. A passage about a film often names its director, so the new search finds the director's passage.
3. One call to a **decision model** (the Decider) reads the first 15 passages found and scores them. It writes no text.

MDR is [Multi-hop Dense Retrieval](https://arxiv.org/abs/2009.12756) (Xiong et al., ICLR 2021), where this query form comes from. MDR trains its own encoder; here, the same embedder does both searches, as released. [docs/architecture.md](https://github.com/jeremypoulain/skinnyrag/blob/main/docs/architecture.md) explains each step.

## Results

<p align="center">
  <img src="https://raw.githubusercontent.com/jeremypoulain/skinnyrag/main/assets/scorecard.png" width="900" alt="Scorecard: SkinnyRAG (NVFP4 setup) against other methods on the five HippoRAG 2 benchmarks. Mean recall@5: SkinnyRAG 86.0, HyperAddress 85.7, HippoRAG 2 78.2." />
</p>

R@5 is the mean share of the needed passages that the top 5 holds. I chose the settings on separate dev questions, then ran each setup once on the 1,000 test questions of each benchmark. The values of the other methods come from their papers or repositories, on different hardware.

- **Level with [HyperAddress](https://arxiv.org/abs/2610.35412), but with a newer embedder.** The means are 86.0 and 85.7. With NV-Embed-v2, the embedder of HyperAddress and HippoRAG 2, SkinnyRAG reaches 83.2: 2.4 points below HyperAddress and 5.0 above [HippoRAG 2](https://arxiv.org/abs/2502.14802).
- **Other methods lead in two places.** HyperAddress is better on NQ (80.7 against 78.8). SAG2 with its strongest decision model is better on MuSiQue (86.1 against 83.9).
- **Some models may have seen benchmark data** ([details](https://github.com/jeremypoulain/skinnyrag/blob/main/docs/benchmarks.md#training-data-of-the-models)).

[docs/benchmarks.md](https://github.com/jeremypoulain/skinnyrag/blob/main/docs/benchmarks.md) has the full tables, the protocol and the answer scores (EM and F1).

### Where it gains, where it struggles

<p align="center">
  <img src="https://raw.githubusercontent.com/jeremypoulain/skinnyrag/main/assets/question_types.png" width="900" alt="Recall@5 by question type, dense search alone against SkinnyRAG. The largest gain is on questions that compare two bridges (56.1 to 97.7). Chains of 4 hops stay the weak point (42.6 to 56.3)." />
</p>

**Comparisons gain the most.** The film question above needs 4 passages, and names only two of them. On the 235 questions of this kind in 2WikiMultiHopQA, dense search put all 4 passages in the top 5 for 1.3% of the questions. SkinnyRAG did it for 90.6%.

**4-hop chains stay hard.** The top 5 hold all 4 passages for fewer than 1 question in 10: the requery reaches passages one hop away from those already found, not two ([by question type](https://github.com/jeremypoulain/skinnyrag/blob/main/docs/benchmarks.md#by-question-type)).

### What each stage adds

| Chain | Mean R@5 | Mean All@5 |
|---|---:|---:|
| Dense search alone | 72.5 | 43.2 |
| + decision model, no requery | 78.0 | 53.6 |
| + requery, no decision model | 77.8 | 52.9 |
| + requery + decision model | **86.0** | **69.9** |

All@5 is the share of questions whose needed passages are all in the top 5. Each stage alone adds about 5 points of R@5; together they add 13.5. The requery brings the missing passages into the list, and the decision model puts them in the top 5.

I also compared ten models at the ranking step. Liquid d1.3-ultra ranks best (86.9), and all seven decision models beat the three rerankers. See [the full comparison](https://github.com/jeremypoulain/skinnyrag/blob/main/docs/benchmarks.md#gemini-decision-2-jev-116-nemotron-35-decision-and-rerankers-on-the-same-passages).

## Is it for you?

**Choose SkinnyRAG if you want:**
- **One retriever for simple and multi-hop questions.** It gains recall@5 over dense search on all five benchmarks.
- **An index that's ready in minutes.** There's no graph to extract, check or repair.
- **Cheap updates.** With the cache, adding documents costs only the embeddings of their passages.
- **Results you can check.** Each passage comes with its score and its exact place in the source document.
- **Parts you can replace.** The embedder, the decision model, the vector store and the chat model are separate parts. With the 1.55B [Nemotron 1B](https://huggingface.co/nvidia/Nemotron-3.5-Embed-1B-NVFP4) in place of the 8B embedder, the mean recall@5 is still 83.1.

**Know its limits:**
- **Summaries of a whole corpus** aren't its job. Methods such as GraphRAG are made for that.
- **Updates rewrite the index folder.** There's no command yet to add or delete one document in place.
- **The built-in store is for one machine.** Milvus Lite keeps the vectors in RAM: plan for more than 32 GB at 1 M passages. Beyond that, connect your own vector store in Python.
- **The main setup needs a nightly vLLM for now** ([pinned build](https://github.com/jeremypoulain/skinnyrag/blob/main/docs/serving.md#the-nvfp4-setup-blackwell-gpus)).

## Quickstart

```bash
pip install skinnyrag
```

SkinnyRAG needs Python 3.11 or newer, and is tested on Linux only. On Windows, use WSL.

### Without a GPU

Every model runs on OpenRouter here, so one key is enough. This example searches SkinnyRAG's own documentation. For your documents, replace `docs/` with a folder of `.md` and `.txt` files, or a `.jsonl` file. Their text is sent to OpenRouter.

All the steps below cost less than 0.01 $ in December 2026.

```bash
git clone --depth 1 https://github.com/jeremypoulain/skinnyrag && cd skinnyrag  # only for its docs/ folder
export OPENROUTER_API_KEY=...
QUESTION="Which decision model does the setup for GPUs older than Blackwell use, and which command starts it?"

# 1. Build the index. The cache keeps the vectors, so a later rebuild embeds only the new passages.
skinnyrag index docs/ --out my_index --embedder openrouter --cache vectors.sqlite3

# 2. Find the passages that answer the question. No text is generated.
skinnyrag search my_index "$QUESTION" --embedder openrouter --decider openrouter

# 3. Optional: write the answer.
skinnyrag ask my_index "$QUESTION" --embedder openrouter --decider openrouter \
  --provider openrouter --model openai/gpt-4o-mini
```

The question asks for two things: the model and the command. Step 2 puts a passage that gives both first. It prints one JSON object per passage; here are the main fields of the first two:

```text
rank 1  score 6.88  serving.md     12726-13568  ### Decider server (`skinnyrag serve-decider`) …
rank 2  score 3.49  benchmarks.md    3879-4082  … older GPUs: [Nemotron-3.5-Embed-8B in BF16] …
```

And step 3 answers:

```text
The setup for GPUs older than Blackwell uses the Perplexity Decider Flash v1.3 decision model. The
command to start it is `skinnyrag serve-decider --checkpoint-path pplx-decider-flash-v1.3` [1].
```

The first two steps in Python:

```python
from skinnyrag import SkinnyRAG, load_documents

SkinnyRAG.build(load_documents("docs/"), "my_python_index", embedder="openrouter")

question = "Which decision model does the setup for GPUs older than Blackwell use, and which command starts it?"
with SkinnyRAG.open("my_python_index", embedder="openrouter", decider="openrouter") as rag:
    for hit in rag.search(question, top_k=5).hits:
        print(hit.rank, hit.passage.source_id, hit.passage.text[:80])
```

Each build writes a new folder: to rebuild, give another name. [docs/generation.md](https://github.com/jeremypoulain/skinnyrag/blob/main/docs/generation.md) covers written answers, in Python and with other chat models.

### With your own GPU

Two pairs of models run the same chain. Choose by GPU:

| Setup | GPU | Embedder | Decider |
|---|---|---|---|
| **NVFP4** (main setup, faster and more accurate on multi-hop questions) | Blackwell, such as an RTX 50 series card, 32 GB | [Nemotron-3.5-Embed-8B-NVFP4](https://huggingface.co/nvidia/Nemotron-3.5-Embed-8B-NVFP4) | [Nemotron-3.5-Decision-8B-NVFP4](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4) |
| **BF16** | older CUDA cards, 32 GB (24 GB with [a workaround](https://github.com/jeremypoulain/skinnyrag/blob/main/docs/serving.md#memory-on-one-card)) | [Nemotron-3.5-Embed-8B in BF16](https://huggingface.co/nvidia/Nemotron-3.5-Embed-8B-BF16) | [Perplexity Decider Flash v1.3](https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.3) |

Start the two servers as in [docs/serving.md](https://github.com/jeremypoulain/skinnyrag/blob/main/docs/serving.md), then give their URLs in place of `openrouter`.

## Project

[Issues](https://github.com/jeremypoulain/skinnyrag/issues) · [Contributing](https://github.com/jeremypoulain/skinnyrag/blob/main/CONTRIBUTING.md) · [Citation](https://github.com/jeremypoulain/skinnyrag/blob/main/CITATION.cff)

SkinnyRAG is [MIT licensed](https://github.com/jeremypoulain/skinnyrag/blob/main/LICENSE). The models have separate licenses: [OpenMDW 1.1](https://openmdw.ai/license/1-1/) for the two Nemotron models and Apache 2.0 for Perplexity Decider Flash v1.3.
