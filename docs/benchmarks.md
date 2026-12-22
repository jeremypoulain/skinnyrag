# Benchmarks

**In short**, with the NVFP4 setup, on the 1,000 test questions of each of the five HippoRAG 2 benchmarks (latency uses 200 per benchmark):
- **Recall:** a mean R@5 of 86.0, against 85.7 for HyperAddress and 78.2 for HippoRAG 2. The first two are close. Both other methods use the embedder NV-Embed-v2; with it, the SkinnyRAG chain reaches 83.2 ([comparison](#comparison-with-published-results)).
- **Answers:** with HippoRAG 2's reader model, Llama-3.3-70B, a mean F1 of 66.4, against 62.9 for HippoRAG 2 and 52.1 for GraphRAG ([answers](#answers-em-and-f1)).
- **Cost:** 0.24 s per question on one RTX 5090, and about 47 s to index MuSiQue, with no LLM ([latency](#latency-and-throughput), [indexing](#indexing-cost)).
- **Why it works:** the requery brings the missing passages into the pool, and the decision model puts them in the top 5. Each one alone adds about 5 points; together they add 13.5 ([stages](#what-each-stage-adds)).
- **Where it gains:** questions that need a second search, such as "compare the directors of these two films" (+41.6 points of R@5 over the dense search). **Where it struggles:** chains of 4 passages, where the top 5 hold every passage for only 8% of the questions ([by question type](#by-question-type)).
- **Other embedders:** I tried ten, from 8B down to 22M parameters. With Nemotron-3.5-Embed-1B, the 1.55B sibling of the main embedder, the mean R@5 is 83.1. With Harrier-OSS-v1-0.6B, a 0.6B embedder that runs on an 8 GB GPU, the mean R@5 is 82.1; with Qwen3-Embedding-8B and pplx-embed-v1-4b, 83.1. The decision model adds 8 to 10.5 points with each one ([other embedders](#other-embedders)).
- **Decision models:** on the same passages, Liquid d1.3-ultra ranks best (86.92), 0.35 point ahead of Jev 1.16 (86.57) and 0.49 ahead of Gemini Decision 2 (86.43). With open weights, Perplexity Decider v1.3 (86.34) is level with Gemini, and Nemotron 3.5 Decision (86.02) is within 0.6 point of Jev and Gemini. All of them beat the best reranker I tested, Jina reranker v3.5 (82.15) ([rankers](#gemini-decision-2-jev-116-nemotron-35-decision-and-rerankers-on-the-same-passages)).

**How I tested:** each setup ran once on all 1,000 test questions of each benchmark. Latency and energy use 200 of them. The values of the other methods come from their papers, so most comparisons aren't paired. The [protocol](#protocol) gives the details.

**Contents**
1. [Comparison with published results](#comparison-with-published-results): recall, other recent methods, how the methods work
2. [Answers (EM and F1)](#answers-em-and-f1)
3. [Latency and throughput](#latency-and-throughput), [indexing cost](#indexing-cost) and [energy](#energy)
4. [What each stage adds](#what-each-stage-adds), and the results [by question type](#by-question-type)
5. [Other embedders](#other-embedders), from 8B down to 22M parameters
6. [Gemini Decision 2, Jev 1.16, Nemotron 3.5 Decision and rerankers](#gemini-decision-2-jev-116-nemotron-35-decision-and-rerankers-on-the-same-passages)
7. [Checks on the design](#checks-on-the-design): number and order of the passages
8. [One million passages (RELEVER)](#single-hop-retrieval-on-one-million-passages-relever)
9. [Protocol](#protocol)
10. [Reproduce](#reproduce), and [repeating the results](#repeating-the-results)

**Words used on this page.** A *gold passage* is a passage needed for the answer. *R@5* is the mean share of gold passages found in the top 5. *All@5* is the share of questions with every gold passage in the top 5. The *pool* is the list of 50 passages that the two searches find, and *pool order* is its order before any ranking.

**The two setups.** *NVFP4* is the main one: [Nemotron-3.5-Embed-8B-NVFP4](https://huggingface.co/nvidia/Nemotron-3.5-Embed-8B-NVFP4) and [Nemotron-3.5-Decision-8B-NVFP4](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4). *BF16* is for older GPUs: [Nemotron-3.5-Embed-8B in BF16](https://huggingface.co/nvidia/Nemotron-3.5-Embed-8B-BF16) and [Perplexity Decider Flash v1.3](https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.3).

## Comparison with published results

This section gives R@5, R@2 and R@10, and the notes for all three. The values of the other methods are published in their papers, so these aren't paired comparisons, except for Zilliz (note ²).

With the NVFP4 setup, the mean R@5 over the five benchmarks is 86.02, against 85.66 for HyperAddress and 78.22 for HippoRAG 2. The two are close, with different setups and no paired run: SkinnyRAG is higher on MuSiQue, 2WikiMultiHopQA, HotpotQA and PopQA (+0.3 to +1.6 points), and HyperAddress on NQ (+1.9). On HyperAddress's questions, the gap is wider on stricter measures: the mean All@5 is 70.12 against 68.08, and the mean R@2 on MuSiQue, 2WikiMultiHopQA and HotpotQA is 81.43 against 76.53. The two methods use different embedders: with HyperAddress's own embedder, the SkinnyRAG chain is behind it on the mean, 83.22 against 85.66 (see [What each stage adds](#what-each-stage-adds)).

### Recall@5

R@k is the mean share of gold passages found in the top k. All@k (in parentheses) is the share of questions with every gold passage in the top k. Every value uses the 1,000 questions of each benchmark.

| Dataset | SkinnyRAG NVFP4 | SkinnyRAG BF16 | [HyperAddress](https://arxiv.org/abs/2610.35412) ¹ | PropRAG ⁴ | [HippoRAG 2](https://arxiv.org/abs/2502.14802) | [Zilliz + Jev 1.14](https://github.com/zilliztech/vector-graph-rag/tree/47590ad4eab5838cdcfec94f8a53ebfe70ebe330/evaluation/jev) |
|---|---|---|---|---|---|---|
| MuSiQue | **83.85** (64.7) | 80.62 (58.9) | 82.9 | 78.3 | 74.7 | 77.72 ² |
| 2WikiMultiHopQA | **99.20** (97.3) | 99.05 (96.9) | 97.6 | 94.1 | 90.4 | 95.50 ² |
| HotpotQA | **99.20** (98.6) | 98.85 (97.9) | 98.4 | 97.4 | 96.3 | — |
| NQ | 78.83 (50.9) | 79.86 (51.8) | **80.7** (50.4) | 77.9 | 78.0 | — |
| PopQA | **69.00** (38.2) | 67.30 (34.8) | 68.7 (38.1) | 56.2 | 51.7 | — |
| **Mean of the 5** | **86.02** (69.9) | 85.14 (68.1) | 85.66 | 80.78 | 78.22 | — |

The notes ¹ to ⁴ and the bold values are explained in [Notes](#notes) below.

### Recall@2

| Dataset | SkinnyRAG NVFP4, 1,000 questions | SkinnyRAG BF16, 1,000 questions | [HippoRAG 2](https://arxiv.org/abs/2502.14802), 1,000 questions ³ | SkinnyRAG NVFP4, HyperAddress questions ¹ | SkinnyRAG BF16, HyperAddress questions ¹ | [HyperAddress](https://arxiv.org/abs/2610.35412) ¹ |
|---|---|---|---|---|---|---|
| MuSiQue | 64.42 | 60.52 | 56.1 | **64.66** | 60.38 | 61.7 |
| 2WikiMultiHopQA | 85.45 | 84.90 | 76.2 | **85.56** | 85.31 | 80.6 |
| HotpotQA | **94.35** | 92.10 | 83.5 | 94.06 | 92.06 | 87.3 |
| NQ | **48.79** | 47.66 | 45.6 | **48.79** | 47.66 | — |
| PopQA | **49.40** | 49.00 | 43.9 | **49.40** | 49.00 | — |

### Recall@10

Of the methods in the Recall@5 table, only Zilliz + Jev 1.14 publishes R@10, on MuSiQue and 2WikiMultiHopQA. SAG2 also publishes it, on three benchmarks. R@10 matters for SkinnyRAG because a reader gets the top 10 by default. The answer tables below use the top 5, as each paper does. All@10 is in parentheses.

| Dataset | SkinnyRAG NVFP4, 1,000 questions | SkinnyRAG BF16, 1,000 questions | [Zilliz + Jev 1.14](https://github.com/zilliztech/vector-graph-rag/tree/47590ad4eab5838cdcfec94f8a53ebfe70ebe330/evaluation/jev), 1,000 questions | [SAG2](https://arxiv.org/abs/2610.22588), 1,000 questions ⁶ |
|---|---|---|---|---|
| MuSiQue | 87.28 (70.8) | 87.09 (70.4) | 81.97 ² | 86.62 (69.5); with d1-ultra: **89.72** (76.2) |
| 2WikiMultiHopQA | **99.33** (97.6) | 99.17 (97.2) | 95.53 ² | 97.43 (93.1) |
| HotpotQA | 99.50 (99.2) | **99.55** (99.3) | — | 99.00 (98.1) |
| NQ | 96.55 (89.3) | **97.05** (91.2) | — | — |
| PopQA | **71.30** (42.6) | 70.25 (40.5) | — | — |

### Other recent methods

<p align="center">
  <img src="../assets/same_embedder.png" width="900" alt="Mean recall@5 on MuSiQue, 2WikiMultiHopQA and HotpotQA, every method with NV-Embed-v2 except SAG2: dense search alone 80.2, HippoRAG 2 87.1, LinearRAG 87.3, SemFlowRAG 88.7, HyperReCo 89.7, SkinnyRAG 92.6, HyperAddress 93.0. For reference, SAG2, which has no embedder: 92.2. With NQ and PopQA added: HyperAddress 85.7, SkinnyRAG 83.2." />
</p>

Four papers from 2026 test on the same three multi-hop benchmarks, and one of them also on NQ and PopQA. The embedder differs from one method to the next, so the table names it. The row with NV-Embed-v2 is the fair one to compare with HyperAddress, HyperReCo, SemFlowRAG and HippoRAG 2.

| Method | Embedder | MuSiQue | 2WikiMultiHopQA | HotpotQA | Mean of the 3 |
|---|---|---|---|---|---|
| **SkinnyRAG, NVFP4 setup** | Nemotron-3.5-Embed-8B-NVFP4 | 83.85 | **99.20** | **99.20** | **94.08** |
| [HyperAddress](https://arxiv.org/abs/2610.35412) ¹ | NV-Embed-v2 | 82.9 | 97.6 | 98.4 | 92.97 |
| SkinnyRAG chain with NV-Embed-v2 | NV-Embed-v2 | 82.40 | 96.35 | 99.10 | 92.62 |
| [SAG2](https://arxiv.org/abs/2610.22588) with Jev 1.14, its default ⁶ | none (BM25) | 80.68 | 97.35 | 98.45 | 92.16 |
| [SAG2](https://arxiv.org/abs/2610.22588) with d1-ultra, tested on MuSiQue only ⁶ | none (BM25) | **86.12** | — | — | — |
| [HyperReCo](https://arxiv.org/abs/2609.32327) | NV-Embed-v2 | 74.5 | 97.8 | 96.8 | 89.7 |
| [EviReform](https://arxiv.org/abs/2608.13006) | bge-m3 | 73.03 | 97.75 | 96.70 | 89.16 |
| [SemFlowRAG](https://arxiv.org/abs/2606.28447) | NV-Embed-v2 | 75.2 | 94.8 | 96.1 | 88.7 |
| LinearRAG, run by HyperAddress, questions 200 to 999 ⁵ | NV-Embed-v2 | 73.8 | 92.2 | 96.0 | 87.3 |
| HippoRAG 2 | NV-Embed-v2 | 74.7 | 90.4 | 96.3 | 87.1 |

- **With the same embedder, the chain is just behind HyperAddress and ahead of the others on the mean.** The gap to HyperAddress is 0.35 point on these three benchmarks, and 2.44 over all five. On 2WikiMultiHopQA, HyperReCo is also ahead of the chain with NV-Embed-v2 (97.8 against 96.35).
- **SAG2 is ahead on MuSiQue with its strongest decision model.** With d1-ultra, a hosted model from Liquid AI, it reaches an R@5 of 86.12 against 83.85, and an R@10 of 89.72 against 87.28. Its paper tests d1-ultra on MuSiQue only. With its default model, Jev 1.14, SAG2 has a lower R@5 than the NVFP4 setup on the three benchmarks, and the R@10 on MuSiQue is close (86.62 against 87.28).
- **SAG2 is also close to SkinnyRAG in design.** Both use a decision model, and no LLM at indexing. SAG2 searches with BM25, so its index needs no embedder and no GPU. It runs two more rounds of search and scores about 331 passages per question on MuSiQue, in 3 requests. SkinnyRAG scores 15, in one call.
- **SkinnyRAG sends the decision model about 36 times fewer tokens than SAG2.** With Jev on MuSiQue, SAG2 sends about 103,000 input tokens per question, and SkinnyRAG 2,883. At the same full price (0.042 USD per million input tokens), 1,000 questions cost 4.33 USD for SAG2 and about 0.12 USD for SkinnyRAG. With these models, the R@5 is 80.68 for SAG2 (Jev 1.14) and 84.24 for SkinnyRAG (Jev 1.16). These costs cover the decision calls only: SkinnyRAG also needs an embedder, to index and for every question, and SAG2 doesn't. The SAG2 values come from its Tables 1 and 12. Mine are the tokens billed in my Jev run, on the NVFP4 pools.
- **Zilliz also sends many more tokens.** It makes about 6 calls and sends about 90,000 input tokens per question, a mean over MuSiQue and 2WikiMultiHopQA. On these two benchmarks, SkinnyRAG sends 3,100 on average, about 29 times fewer. I computed the Zilliz values from [its report and its audit file](https://github.com/zilliztech/vector-graph-rag/tree/47590ad4eab5838cdcfec94f8a53ebfe70ebe330/evaluation/jev/two-stage): 11,883 successful calls for 2,000 questions, and 162.8 M input tokens for the 1,800 questions of its main phase.
- **LinearRAG also builds its index without an LLM.** It's a graph method with no LLM tokens at indexing. On the same questions 200 to 999, the SkinnyRAG chain is ahead with the same embedder: a mean R@5 of 92.60 against 87.3, and a mean All@5 of 82.75 against 75.2. The NVFP4 setup reaches 94.12 and 87.17. The runs aren't paired.
- **HyperReCo gives better answers on 2WikiMultiHopQA.** With GPT-4o-mini, it reports an EM of 72.2, against 68.1 for SkinnyRAG. Its reader also gets the links between the passages, not only the passages. On MuSiQue it reports 39.9 against 41.9, and on HotpotQA 60.7 for both.
- SemFlowRAG reports 77.5 on NQ and 52.8 on PopQA, so its mean over the five benchmarks is 79.3.

### How the methods work

| Method | Graph | LLM at indexing | LLM at query time |
|---|---|---|---|
| **SkinnyRAG** | **none** | **no** | 1 non-generative call on 15 passages: Nemotron 3.5 Decision NVFP4, or Perplexity Decider Flash v1.3 in the BF16 setup |
| [HippoRAG 2](https://arxiv.org/abs/2502.14802) | knowledge graph of phrases (from triples) and passages, walked with Personalized PageRank | yes: triple extraction | generative: triple filtering (Llama-3.3-70B) |
| [Zilliz + Jev 1.14](https://github.com/zilliztech/vector-graph-rag/tree/47590ad4eab5838cdcfec94f8a53ebfe70ebe330/evaluation/jev) | entities and relations from triples, stored as vectors in Milvus | yes: triples extracted by GPT-3.5-Turbo with HippoRAG's pipeline, reused from the HippoRAG repository | non-generative: two scoring stages (Jev 1.14), every candidate relation, keeping the best 64, then 16 passages |
| [HyperAddress](https://arxiv.org/abs/2610.35412) | hypergraph: passages as vertices, entities as hyperedges | yes: index written by Qwen3.5-27B | non-generative: attention heads of Qwen3-4B, chosen per corpus |
| [SAG2](https://arxiv.org/abs/2610.22588) | none stored: passages that share a term are linked through the BM25 index, at query time | no | non-generative: 3 scoring requests (Jev 1.14 by default), at most 340 passage scores per question |

- [Latency](#other-methods-for-reference-only) and [indexing cost](#indexing-cost) compare what these methods cost.
- "Non-generative" means the model scores the candidates and writes no text.

### Notes

- **Bold** marks the highest R@k of the row. It doesn't mean that the gap is significant.
- ¹ R@5 of HyperAddress: its Tables 9 and 10, on all 1,000 questions of each benchmark. On MuSiQue, 2WikiMultiHopQA and HotpotQA, the first 200 questions are its development questions, so its main results use questions 200 to 999. It gives R@2 and All@5 only on those 800 questions, so I score SkinnyRAG on the same ones. There, All@5 is 65.4, 97.4 and 98.8 for the NVFP4 setup, against 62.0, 92.8 and 97.1, and R@5 is 83.88, 99.25 and 99.25, against 83.1, 97.5 and 98.4. For NQ and PopQA, every value uses all 1,000 questions.
- ² Zilliz publishes its results question by question, so these comparisons are paired, on the same 1,000 questions. SkinnyRAG is ahead by 6.1 points of R@5 on MuSiQue (95% CI +4.7 to +7.6) and 3.7 on 2WikiMultiHopQA (+2.8 to +4.6), and by 5.3 points of R@10 on MuSiQue (+3.9 to +6.7) and 3.8 on 2WikiMultiHopQA (+3.0 to +4.7).
- ³ HippoRAG 2 R@2: Table 9 of the paper (Llama-3.3-70B-Instruct setting, the one of its R@5 values).
- ⁴ PropRAG: the values its paper publishes, as listed in HyperAddress, Tables 9 and 10.
- ⁵ LinearRAG: [HyperAddress, Table 3](https://arxiv.org/abs/2610.35412), which runs its official code on questions 200 to 999 of each benchmark. The other rows of that table use all 1,000 questions.
- ⁶ SAG2: [Tables 1, 2 and 15 of its paper](https://arxiv.org/abs/2610.22588), on 1,000 questions and the same corpus sizes as here. It counts each source passage once, where I count SkinnyRAG's chunks. Counted its way, the NVFP4 setup gets almost the same values: on MuSiQue, an R@5 of 83.87 and an R@10 of 87.33. The paper calls these questions "development subsets", and [its GitHub README](https://github.com/Zleap-AI/SAG2) says that MuSiQue "was used for method development". So its MuSiQue scores come from questions its authors worked on, while SkinnyRAG was tuned on separate ones. Its agentic version, where a generative model (gpt-6.1-sol) calls SAG2 up to 3 times, reaches an R@10 of 95.39 on MuSiQue, 99.88 on 2WikiMultiHopQA and 99.65 on HotpotQA. It isn't in the tables, because SkinnyRAG uses no generative model for retrieval.
- SkinnyRAG's chunks aren't exactly the HippoRAG 2 chunks. For example, MuSiQue has 11,748 passages in SkinnyRAG's chunks and 11,656 in the HippoRAG 2 release. For the dense search, the effect is small: NV-Embed-v2 on SkinnyRAG's chunks gives the dense R@5 that HippoRAG 2 published, within 0.4 point on all five benchmarks (see [What each stage adds](#what-each-stage-adds)). I didn't measure the effect on the full chain. The passages still differ, so a value isn't identical passage by passage.
- SupportChain isn't in the tables. It reports gold coverage in the 5 passages given to its reader, which isn't a top-k retrieval recall.

## Answers (EM and F1)

A chat model answers each question from the top 5 of each retriever, and I score the answer with exact match (EM) and token F1, as in each paper. For each comparison, I use the reader, the prompt and the questions of that paper. The other numbers are the published values.

**With GPT-4o-mini and HippoRAG 2's prompt, on the 1,000 questions of HippoRAG 2** ([HippoRAG 2, Table 8](https://arxiv.org/abs/2502.14802)):

| EM / F1 | NQ | PopQA | MuSiQue | 2WikiMultiHopQA | HotpotQA | Mean of the 5 |
|---|---|---|---|---|---|---|
| *HippoRAG 2: dense search alone with NV-Embed-v2* | *43.5 / 59.9* | *41.7 / 55.8* | *32.8 / 46.0* | *54.4 / 60.8* | *57.3 / 71.0* | *45.9 / 58.7* |
| *HippoRAG 2: full method* | *43.4 / 60.0* | *41.7 / 55.7* | *35.0 / 49.3* | *60.5 / 69.7* | *56.3 / 71.1* | *47.4 / 61.2* |
| SkinnyRAG: dense search alone (BF16 embedder) | 43.2 / 59.9 | 42.6 / 56.6 | 34.0 / 46.9 | 51.4 / 58.2 | 57.7 / 72.7 | 45.8 / 58.9 |
| SkinnyRAG, BF16 setup | 44.5 / 60.9 | 44.6 / 58.0 | 40.5 / 54.9 | 66.6 / 76.6 | 60.4 / 75.5 | 51.3 / 65.2 |
| **SkinnyRAG, NVFP4 setup** | **44.5 / 61.1** | **45.1 / 58.6** | **41.9 / 55.8** | **68.1 / 77.2** | **60.7 / 75.6** | **52.1 / 65.6** |
| SkinnyRAG reader with the gold documents (upper bound) | 49.2 / 66.2 | 45.1 / 56.5 | 55.2 / 68.8 | 68.8 / 78.2 | 63.5 / 78.5 | 56.4 / 69.6 |

**With Qwen3.5-27B (thinking off) and HyperAddress's prompt, on questions 200 to 999** ([HyperAddress, Table 4](https://arxiv.org/abs/2610.35412)):

| EM / F1 | MuSiQue | 2WikiMultiHopQA | HotpotQA | Mean of the 3 |
|---|---|---|---|---|
| *HyperAddress: dense search alone with NV-Embed-v2* | *35.9 / 46.6* | *54.6 / 60.4* | *63.5 / 76.6* | *51.3 / 61.2* |
| *HippoRAG 2, run by HyperAddress* | *41.1 / 53.2* | *64.2 / 72.4* | *64.4 / 78.1* | *56.6 / 67.9* |
| *HyperAddress* | *46.5 / 59.1* | *66.8 / 75.1* | *67.1 / 80.1* | *60.1 / 71.4* |
| SkinnyRAG: dense search alone (BF16 embedder) | 34.9 / 47.4 | 53.4 / 59.2 | 62.1 / 75.0 | 50.1 / 60.5 |
| **SkinnyRAG, NVFP4 setup** | **48.9 / 61.5** | **68.5 / 77.1** | **68.5 / 81.2** | **62.0 / 73.2** |

**With Llama-3.3-70B-Instruct and HippoRAG 2's prompt, on the 1,000 questions of HippoRAG 2** ([HippoRAG 2, Table 2](https://arxiv.org/abs/2502.14802), which gives F1 only):

| F1 | NQ | PopQA | MuSiQue | 2WikiMultiHopQA | HotpotQA | Mean of the 5 |
|---|---|---|---|---|---|---|
| *GraphRAG* | *46.9* | *48.1* | *38.5* | *58.6* | *68.6* | *52.1* |
| *LightRAG* ᵃ | *16.6* | *2.4* | *1.6* | *11.6* | *2.4* | *6.9* |
| *RAPTOR* | *50.7* | *56.2* | *28.9* | *52.1* | *69.5* | *51.5* |
| *HippoRAG* | *55.3* | *55.9* | *35.1* | *71.8* | *63.5* | *56.3* |
| *HippoRAG 2: dense search alone with NV-Embed-v2* | *61.9* | *55.7* | *45.7* | *61.5* | *75.3* | *60.0* |
| *HippoRAG 2: full method* | *63.3* | *56.2* | *48.6* | *71.0* | *75.5* | *62.9* |
| SkinnyRAG: dense search alone (BF16 embedder) | 61.7 | 55.7 | 46.8 | 61.9 | 73.4 | 59.9 |
| **SkinnyRAG, NVFP4 setup** | 62.0 | **57.3** | **55.6** | **79.6** | **77.5** | **66.4** |

ᵃ LightRAG's values are those of HippoRAG 2, Table 2. They're far below every other method (1.6 F1 on MuSiQue), which suggests a problem in that run rather than LightRAG's real quality, so I don't draw conclusions from them.

- **Same reader, same start.** SkinnyRAG's dense search alone gives about the same answers as the NV-Embed-v2 dense search of each paper: the mean EM is 45.8 against 45.9 with GPT-4o-mini, and 50.1 against 51.3 with Qwen3.5-27B. With Llama-3.3-70B, the mean F1 is 59.9 against 60.0. Per benchmark, the gap stays within 3 points of EM. So the reader setup is close to theirs, and most of the gain should come from the requery and the decision model. It isn't a controlled comparison: the papers ran some of these readers on their own machines, and I called hosted ones (see [How the answers were scored](#how-the-answers-were-scored)).
- **The retrieval gain carries into the answers.** The largest gains are on the multi-hop benchmarks: +6.9 EM on MuSiQue and +7.6 on 2WikiMultiHopQA over HippoRAG 2, and +4.4 on HotpotQA. On 2WikiMultiHopQA, the answers almost match those from the gold documents.
- **Ahead of GraphRAG and the other structure-based methods** that HippoRAG 2 compares, with its reader: 66.4 mean F1 against 52.1 for GraphRAG, 51.5 for RAPTOR and 56.3 for HippoRAG. GraphRAG also needs 115.5 M LLM input tokens and 277 minutes to index MuSiQue ([HippoRAG 2, Table 12](https://arxiv.org/abs/2502.14802)); SkinnyRAG needs no LLM and about 47 s.
- **Ahead of HippoRAG 2's headline result.** With HippoRAG 2's own reader, Llama-3.3-70B, the mean F1 over the five benchmarks is **66.4 against 62.9** (+3.5). The gains are on MuSiQue (+7.0), 2WikiMultiHopQA (+8.6) and HotpotQA (+2.0). PopQA is 1.1 points above and NQ 1.3 points below, both inside the 95% interval of my own F1 (about ±2.6 points, over 1,000 questions). This interval leaves out the uncertainty of the published values, so it understates the real one.
- **Close to HyperAddress.** The means over its three benchmarks are 62.0 against 60.1 EM, and 73.2 against 71.4 F1. On each benchmark, the gap is inside the 95% interval of my own EM (about ±3.4 points, over 800 questions), which leaves out the uncertainty of the published values: +2.4 EM on MuSiQue, +1.7 on 2WikiMultiHopQA and +1.4 on HotpotQA.

### How the answers were scored

- The reader sees the top 5 of each ranking and answers once per question, with temperature 0. The prompts are `hipporag_qa_v1` (HippoRAG 2's QA prompt, used on every benchmark, as HippoRAG 2 does) and `hyperaddress_qa_v1` (HyperAddress's prompt). The answer is the text after `Answer:` (HippoRAG 2's prompt) or the first line of the reply (HyperAddress's prompt). EM and F1 use the SQuAD normalisation: lower case, no punctuation, no articles.
- Gold answers: the ones that HippoRAG 2's code accepts (the MuSiQue aliases, the NQ answer list, the PopQA answer and its Wikipedia title); one answer on 2WikiMultiHopQA.
- **PopQA aliases.** The PopQA file stores its other accepted answers as one JSON text. HippoRAG 2's code keeps this text as a single answer, so an alias such as "political leader" for "politician" never gives an exact match. The tables above follow that code, to compare like with like. `skinnyrag eval` accepts each alias, so it gives higher scores on PopQA: 48.8 EM and 61.9 F1 for the NVFP4 setup with GPT-4o-mini, in place of 45.1 and 58.6.
- Both prompts show whole documents, as in the HippoRAG 2 corpora where each passage is a document. When two of SkinnyRAG's chunks come from the same document, the reader still gets 5 different documents.
- GPT-4o-mini runs through OpenRouter, pinned to OpenAI (`skinnyrag run --generate --provider-order openai`). Qwen3.5-27B runs through OpenRouter, pinned to Alibaba, with thinking off and at most 32 output tokens, as in HyperAddress. Alibaba doesn't publish the precision it serves; HyperAddress ran the model on its own GPU with vLLM. Llama-3.3-70B-Instruct runs on DeepInfra (`--provider openai_compatible --provider-url https://api.deepinfra.com/v1/openai --provider-key-env DEEPINFRA_API_KEY`, model `meta-llama/Llama-3.3-70B-Instruct-Turbo`), which serves it in FP8; HippoRAG 2 ran it with vLLM, at a precision the paper doesn't give.
- The rankings are my saved runs, read with `--ranking`, so the answers start from the same rankings as the R@5 tables. To answer and score a run of your own (here `runs/musique-nvfp4.jsonl`, the NVFP4 run made in [Reproduce](#reproduce)):

```bash
skinnyrag run indexes/musique-nvfp4 --questions data/musique/questions.jsonl \
    --ranking runs/musique-nvfp4.jsonl \
    --out runs/musique-answers.jsonl --corpus data/musique/corpus \
    --passages 5 --prompt-version hipporag_qa_v1 \
    --generate --provider openrouter --model openai/gpt-4o-mini --provider-order openai
skinnyrag eval runs/musique-answers.jsonl --questions data/musique/questions.jsonl
```

**Notes.**
- **Qwen refusals.** Alibaba refused 1 to 10 of the 800 questions per benchmark (HTTP 400 or 403, a content filter). HyperAddress runs Qwen on its own GPU, so it doesn't meet this filter. I answered those questions with the same model on DeepInfra, with the same prompt and thinking off. They can't move a score of the NVFP4 setup by more than 1 point: it has 8 of them on MuSiQue, 1 on 2WikiMultiHopQA and 6 on HotpotQA.
- **Llama EM.** HippoRAG 2 gives only F1 for Llama-3.3-70B. My EM with this reader, NVFP4 setup, all 1,000 questions: 47.1 on NQ, 44.7 on PopQA, 43.7 on MuSiQue, 72.1 on 2WikiMultiHopQA and 64.7 on HotpotQA (mean 54.5); dense search alone: 47.6, 42.2, 35.5, 57.6 and 60.6 (mean 48.7).
- **Dense rows.** The dense search uses the BF16 embedder. Within the BF16 setup, the requery and Perplexity Decider Flash v1.3 add 5.5 points of mean EM over the five benchmarks (45.8 to 51.3).
- **Gold row.** The reader gets the gold documents of each question. On 2WikiMultiHopQA and PopQA, the full chain is within 1 point of its EM, so better retrieval can't add much there.
- **No closed-book row.** HippoRAG 2's "None" row (no passage) doesn't document its prompt. With HippoRAG 2's RAG prompt and no passage, GPT-4o-mini mostly answers that the passages don't contain the answer, so that run measures refusals, not knowledge.

## Latency and throughput

**Setup:** one RTX 5090 with both models of the setup on the card, inner-product indexes and 4 BLAS threads. The card was limited to 400 W by its owner (the factory limit is 575 W), so a card without this limit may be a little faster.

### Latency of one question

The time from the question text to the ranked top 5, one question at a time, with the NVFP4 setup. 200 test questions per benchmark, with no embedding or score cache. All times are in milliseconds. The last column gives the lowest and the highest of the five per-benchmark values.

| NVFP4 setup | MuSiQue | Five benchmarks |
|---|---|---|
| **Total, median** | **239** | **231 to 245** |
| Total, mean | 241 | 233 to 245 |
| Total, p95 | 287 | 245 to 304 |
| 1. Embed the question | 13 | 13 |
| 2. Dense search, 50 passages | 21 | 13 to 21 |
| 3. Embed the 3 requery texts | 28 | 26 to 29 |
| 4. Requery search, 3 × 50 passages | 28 | 18 to 28 |
| 5. Decision call on the first 15 passages of the pool | 150 | 145 to 175 |

- Steps 1 to 5 are medians of each step, so they don't add up exactly to the median total.
- **The decision call takes about two thirds of the time.** It's Nemotron 3.5 Decision with the fast attention layout ([protocol](#benchmarks-metrics-and-setups)).
- The two searches run on the CPU. The machine was rented, and I didn't control the load on its CPU, so a dedicated machine may make steps 2 and 4 a little faster.
- **Why it's fast:** with every model on one card, no step leaves the machine. In the first benchmark runs, the requery alone took 60 to 95 ms, while one round trip to the hosted embedding API took 0.7 to 1.0 s (median).

### Throughput

Questions answered per second on the same card, with several clients sending MuSiQue questions at the same time. The clients share 600 questions, with no cache. The median time of one question is in parentheses.

| Setup | 1 client | 4 clients | 8 clients |
|---|---|---|---|
| NVFP4 | **3.93** (250 ms) | **5.73** (693 ms) | **5.86** (1,363 ms) |
| BF16 | 2.76 (358 ms) | 3.45 (1,163 ms) | out of GPU memory |

- With the NVFP4 setup, the GPU is full at 4 clients: 8 clients add almost nothing.
- The Decider server of the BF16 setup scores one call at a time, so this setup gains little from more clients. With 8 clients, it ran out of memory on this 32 GB card ([memory advice](serving.md)).

### Other methods, for reference only

Mean retrieval time per question on MuSiQue, as each source reports it. The values from my runs, HyperAddress and HippoRAG 2 don't include the reader that writes the answer; I haven't checked how EvLink measures. The hardware and the way of measuring differ, so this isn't a paired comparison.

| Method | Retrieval time per question, MuSiQue | Hardware | How it's measured | Source |
|---|---|---|---|---|
| **SkinnyRAG, NVFP4 setup** | **0.24 s** | one RTX 5090, limited to 400 W | one question at a time, from the question text to the top 5 | this page |
| LinearRAG | 0.33 s | one RTX PRO 6000 | mean over the first 100 test questions | [HyperAddress, Table 8](https://arxiv.org/abs/2610.35412) |
| HyperAddress | 0.51 s | one RTX PRO 6000 | mean over the first 100 test questions; no token generated | [HyperAddress, Table 8](https://arxiv.org/abs/2610.35412) |
| HippoRAG 2 | 1.2 s | four H100 | total retrieval time divided by the number of questions; the query embeddings are computed in one batch; includes the triple filtering by Llama-3.3-70B | [HippoRAG 2, Table 12](https://arxiv.org/abs/2502.14802) |
| PropRAG | 1.2 s | one RTX PRO 6000 | mean over the first 100 test questions | [HyperAddress, Table 8](https://arxiv.org/abs/2610.35412) |
| HippoRAG 2, reranker off | 2.14 s | see the source | see the source | [EvLink, Table 12](https://arxiv.org/abs/2609.29695) |
| EvLink | 2.15 s | see the source | see the source | [EvLink, Table 12](https://arxiv.org/abs/2609.29695) |
| HippoRAG 2, run by HyperAddress | 2.80 s | one RTX PRO 6000 | mean over the first 100 test questions; triple filtering by Qwen3.5-27B | [HyperAddress, Table 8](https://arxiv.org/abs/2610.35412) |
| Zilliz + Jev 1.14 | ≈4.9 s | hosted models | Zilliz's own estimate, mean over MuSiQue and 2WikiMultiHopQA; model calls only, without the embedding and the search | [Zilliz](https://github.com/zilliztech/vector-graph-rag/tree/47590ad4eab5838cdcfec94f8a53ebfe70ebe330/evaluation/jev) |

- HippoRAG 2 calls its value "QA time per query". Its code times only the retrieval step (`retrieve()` in `HippoRAG.py`), and its dense baseline gets 0.3 s in the same table, so the value doesn't include the reader.
- HippoRAG 2 embeds all the questions in one batch before it ranks them. A batch is faster per question than one question at a time, which is how I measure.

On 2WikiMultiHopQA, EvLink measures 1.30 s for itself and 1.14 s for HippoRAG 2 with the reranker off.

## Indexing cost

Indexing embeds each passage once and calls no LLM. Most graph methods run an LLM over the whole corpus to build their index. LinearRAG and SAG2 are exceptions.

| Method | Corpus | Passages | GPU time | LLM tokens | Source |
|---|---|---|---|---|---|
| **SkinnyRAG, NVFP4 setup** | MuSiQue | 11,748 | about 47 s on one RTX 5090 | **0** | my runs |
| SAG2 | MuSiQue | 11,656 | **2.4 s** on an Apple M4 Pro, no GPU | **0** | [SAG2, Table 12](https://arxiv.org/abs/2610.22588) |
| LinearRAG | MuSiQue | — | 1.2 GPU hours | **0** | [HyperAddress, Table 8](https://arxiv.org/abs/2610.35412) |
| HyperAddress | MuSiQue | — | 2.3 GPU hours | 2.9 M | [HyperAddress, Table 8](https://arxiv.org/abs/2610.35412) |
| HippoRAG 2 | MuSiQue | — | 4.2 GPU hours | 6.1 M | [HyperAddress, Table 8](https://arxiv.org/abs/2610.35412) |
| SkinnyRAG, NVFP4 setup | the five benchmark corpora | 46,803 | about 3 min 20 s on one RTX 5090 | 0 | my runs |
| SkinnyRAG, NVFP4 setup | RELEVER | 1.08 M | about 2.6 hours on one RTX 5090 | 0 | my runs |

- Bold marks the lowest cost on MuSiQue.
- HyperAddress measured LinearRAG, HippoRAG 2 and itself on one RTX PRO 6000, with Qwen3.5-27B for the two that use an LLM. Their LLM tokens are the generated ones.
- The GPU hours of the other methods come from other hardware, so they show the order of magnitude, not a paired comparison.
- Zilliz doesn't report an indexing cost: its evaluation reuses the triples of HippoRAG, extracted with GPT-3.5-Turbo.
- HippoRAG 2's own paper reports 9.2 M tokens read, 3.0 M written and about 100 minutes on four H100, with Llama-3.3-70B ([HippoRAG 2, Table 12](https://arxiv.org/abs/2502.14802)).
- The energy of my indexing is in [Energy](#energy): about 4 Wh for MuSiQue.

## Energy

GPU energy on one RTX 5090 limited to 400 W, with the NVFP4 setup, in the same runs as [Latency](#latency-of-one-question) and [Indexing cost](#indexing-cost). `scripts/measure_energy.py` reads the energy counter of the card before and after each run. Only the GPU is counted, not the CPU or the rest of the machine.

| Work | GPU energy |
|---|---|
| One question, one at a time ᵃ | **83 J** (0.023 Wh); 78 to 89 J per benchmark |
| 1,000 questions, one at a time ᵃ | 23 Wh |
| Indexing MuSiQue, 11,748 passages | 14 kJ (3.9 Wh) |
| Indexing the five benchmark corpora, 46,803 passages | 61 kJ (17 Wh), about 1.3 J per passage |

- The mean power during the questions was 341 W.
- One run per benchmark. Each run includes the start of the process and the short pauses between questions, not only the model calls, and the energy the card uses at rest.
- The other papers report GPU hours, not energy (see [Indexing cost](#indexing-cost)).
- ᵃ 200 test questions per benchmark, 1,000 in total.
- To measure a run of your own, wrap the command with `python scripts/measure_energy.py --items <number of questions> -- <command>`. The script reads the GPU energy counter through NVML (`pip install nvidia-ml-py`). It reports the total energy, the energy above the idle power measured before the run, and both per item.

## What each stage adds

Does the lead come from the stages of the chain, or from a strong embedder? This section adds the stages one by one, then splits the results by question type.

### Stage by stage, on all 1,000 questions

Each setup, with each stage added in turn. The first row is the dense search alone. The second adds the requery and keeps the pool in its own order, with no Decider. The last row is the full chain. The NVFP4 and NV-Embed-v2 blocks have one more row, second: the decision model on the dense top 15, without the requery. The rows of a setup use the same embedder, passages and questions. [`scripts/stage_runs.py`](../scripts/stage_runs.py) makes the rows that leave a stage out. The two HippoRAG 2 rows, in italics, are the values from its paper. Its full method builds a knowledge graph with an LLM.

| Embedder | Stage, R@5 (All@5) | MuSiQue | 2WikiMultiHopQA | HotpotQA | NQ | PopQA | Mean |
|---|---|---|---|---|---|---|---|
| Nemotron-3.5-Embed-8B, BF16 | Dense search alone | 69.42 (37.3) | 75.83 (49.0) | 94.05 (88.5) | 73.68 (41.6) | 51.00 (2.1) | 72.80 (43.7) |
| | + requery (MDR query form, adapted: no training, 3 seeds, one round), pool order | 74.28 (46.1) | 90.35 (73.1) | 97.35 (94.9) | 73.90 (42.7) | 53.60 (7.8) | 77.90 (52.9) |
| | + Perplexity Decider Flash v1.3 | 80.62 (58.9) | 99.05 (96.9) | 98.85 (97.9) | **79.86** (51.8) | 67.30 (34.8) | 85.14 (68.1) |
| Nemotron-3.5-Embed-8B-NVFP4 | Dense search alone | 68.75 (36.4) | 75.62 (48.7) | 93.85 (88.2) | 73.53 (41.2) | 50.70 (1.7) | 72.49 (43.2) |
| | + Nemotron 3.5 Decision, no requery | 76.67 (51.2) | 81.35 (58.9) | 97.35 (94.9) | 78.83 (50.8) | 55.95 (12.0) | 78.03 (53.6) |
| | + requery, pool order | 74.12 (46.0) | 90.12 (72.7) | 97.15 (94.8) | 73.81 (42.5) | 53.90 (8.3) | 77.82 (52.9) |
| | + Nemotron 3.5 Decision | **83.85** (64.7) | **99.20** (97.3) | **99.20** (98.6) | 78.83 (50.9) | **69.00** (38.2) | **86.02** (69.9) |
| NV-Embed-v2 (my run) ᵇ | Dense search alone | 69.54 (37.9) | 76.10 (49.6) | 94.25 (88.9) | 75.64 (43.9) | 51.00 (2.1) | 73.31 (44.5) |
| | + Nemotron 3.5 Decision, no requery | 78.11 (52.8) | 82.08 (60.3) | 97.60 (95.3) | 78.92 (51.6) | 55.85 (12.0) | 78.51 (54.4) |
| | + requery, pool order | 72.40 (42.5) | 86.30 (65.9) | 96.75 (93.9) | 75.56 (44.1) | 51.35 (3.1) | 76.47 (49.9) |
| | + Nemotron 3.5 Decision | 82.40 (60.9) | 96.35 (88.7) | 99.10 (98.3) | 78.90 (51.2) | 59.35 (18.8) | 83.22 (63.6) |
| *NV-Embed-v2 (published by HippoRAG 2)* ᵃ | *Dense search alone* | *69.7* | *76.5* | *94.5* | *75.4* | *51.0* | *73.42* |
| | *HippoRAG 2 full method* | *74.7* | *90.4* | *96.3* | *78.0* | *51.7* | *78.22* |

- Bold marks the best R@5 of each column. The last row of the first two blocks is a full setup: BF16, then NVFP4.
- **The requery and the decision model need each other.** With the NVFP4 setup, the decision model alone, on the dense top 15, adds 5.5 points to the dense search (78.03). The requery alone, in pool order, adds 5.3 (77.82). Together they add 13.5 (86.02).
- **The requery finds passages that the dense search misses.** R@50, the recall of the whole pool, rises from 87.18 to 94.89 on average with the NVFP4 embedder (from 86.35 to 99.90 on 2WikiMultiHopQA). Alone, with no LLM call at all, the requery almost matches HippoRAG 2 and its graph: 77.82 against 78.22. On NQ, a single-hop benchmark, it costs nothing in the full chain (78.83 with and without it).
- **The decision model puts those passages in the top 5, and couldn't find them alone.** On the three multi-hop benchmarks, the full NVFP4 chain brings 1,213 gold passages into the top 5 that the dense search left out of its own top 5. For 780 of them (64%), the dense search ranked the passage below 15, so the decision model wouldn't read it without the requery. For 540 of those, the passage isn't even in the dense top 50. In the other direction, 42 gold passages leave the top 5.
- **Reading more dense results wouldn't replace the requery.** Take a perfect ranker, which would always put the gold passages first. On the dense top 50, with the NVFP4 embedder, it would reach a mean R@5 of 85.75, below the 86.02 of the real chain, which reads 15 passages. On the dense top 30, it would reach 84.16. This holds on 2WikiMultiHopQA, HotpotQA and PopQA. On the two others, a perfect ranker on the top 50 would beat the chain: 88.19 against 83.85 on MuSiQue, and 92.72 against 78.83 on NQ, a single-hop benchmark where the requery adds nothing.
- **The embedder doesn't explain the lead over HippoRAG 2.** With HippoRAG 2's embedder, NV-Embed-v2, the chain reaches 83.22, against 78.22 for the full HippoRAG 2 method, and it's ahead on every benchmark: by 7.7 points on MuSiQue and 6.0 on 2WikiMultiHopQA. SkinnyRAG's dense search with NV-Embed-v2 gives the published HippoRAG 2 values within 0.4 point on every benchmark (73.31 against 73.42 on average).
- **But being this close to HyperAddress depends on the embedder.** HyperAddress also uses NV-Embed-v2, and its mean R@5 is 85.66. The gap to the SkinnyRAG chain with that embedder is largest on PopQA (68.7 against 59.35). On MuSiQue, 2WikiMultiHopQA and HotpotQA, the mean is 92.97 against 92.62.
- **The Nemotron embedder adds about 3 points, through the requery.** As dense search alone, the two embedders are close (72.49 and 73.31). But the Nemotron requery finds more of the missing passages: the mean R@50 of the pool is 94.89 against 92.31.

ᵃ [HippoRAG 2](https://arxiv.org/abs/2502.14802), Table 3 (passage recall@5, 1,000 questions per benchmark). Its §4.4 uses NV-Embed-v2 as the retriever for HippoRAG 2 and for the methods it reproduces.

ᵇ [NV-Embed-v2](https://huggingface.co/nvidia/NV-Embed-v2) with the query instruction of the HippoRAG 2 code and no instruction for passages, in fp16, on one RTX 5090. Its licence (CC BY-NC 4.0) allows research use only, so SkinnyRAG uses it here as a control and offers no route for it.

### By question type

<p align="center">
  <img src="../assets/question_types.png" width="900" alt="Recall@5 by question type, dense search alone against SkinnyRAG. The largest gain is on questions that compare two bridges (56.1 to 97.7). Chains of 4 hops stay the weak point (42.6 to 56.3)." />
</p>

Where does the chain gain, and where does it struggle? This table splits the three multi-hop benchmarks by question type. NVFP4 setup, all 1,000 test questions of each benchmark. R@5 first, All@5 in parentheses.

| Benchmark | Question type | Questions | Dense search | + requery, pool order | + Nemotron 3.5 Decision, no requery | **Full chain** |
|---|---|---|---|---|---|---|
| MuSiQue | 2 hops | 518 | 76.35 (55.0) | 84.85 (72.2) | 83.40 (68.1) | **91.31** (83.6) |
| | 3 hops, one chain | 243 | 66.94 (20.2) | 69.14 (21.8) | 75.86 (41.2) | **83.68** (57.6) |
| | 3 hops, two branches that meet | 73 | 77.17 (38.4) | 76.71 (38.4) | 90.87 (72.6) | **92.69** (79.5) |
| | 4 hops, one chain | 108 | 42.59 (1.9) | 46.53 (1.9) | 48.61 (4.6) | **56.25** (8.3) |
| | 4 hops, the two other shapes ᶜ | 58 | 46.55 (0.0) | 47.41 (5.2) | 54.31 (1.7) | **58.19** (12.1) |
| 2WikiMultiHopQA | Comparison of two bridges | 235 | 56.06 (1.3) | 70.53 (8.9) | 59.36 (2.6) | **97.66** (90.6) |
| | Compositional | 413 | 72.15 (44.3) | 95.40 (90.8) | 81.23 (62.5) | **99.52** (99.0) |
| | Inference | 108 | 76.39 (52.8) | 90.28 (80.6) | 87.50 (75.0) | **99.54** (99.1) |
| | Comparison | 244 | **100.00** (100.0) | **100.00** (100.0) | **100.00** (100.0) | **100.00** (100.0) |
| HotpotQA | Bridge | 811 | 92.42 (85.5) | 96.49 (93.6) | 96.79 (93.8) | **99.08** (98.4) |
| | Comparison | 189 | **100.00** (100.0) | **100.00** (100.0) | 99.74 (99.5) | 99.74 (99.5) |

- **The largest gain is on questions that compare two bridges** (+41.6 R@5), such as "Which film has the older director, A or B?". They need 4 passages: the two films, then their two directors. The question names only the films. All@5 goes from 1.3 to 90.6, and neither the requery nor the decision model gets there alone.
- **Simple comparisons need no second search.** The question names both passages, so the dense search already finds them.
- **The decision model helps most when the branches are in the question.** On 3-hop questions with two branches, the requery alone changes nothing, and the decision model brings almost the whole gain.
- **Chains of 4 hops stay hard.** The full chain finds all 4 passages for only 8.3% of them.

By number of hops, the full chain gains on every MuSiQue group over the dense search:

| MuSiQue | Questions | Dense search | Full chain | Difference in R@5 (95% CI) |
|---|---|---|---|---|
| 2 hops | 518 | 76.35 (55.0) | 91.31 (83.6) | +14.96 (+12.84 to +16.99) |
| 3 hops | 316 | 69.30 (24.4) | 85.76 (62.7) | +16.46 (+14.24 to +18.78) |
| 4 hops | 166 | 43.98 (1.2) | 56.93 (9.6) | +12.95 (+10.39 to +15.51) |

### Which hop is missing

This table gives the share of questions whose passage for each hop is in the top 5, on MuSiQue. The dense search is in parentheses.

| Question shape | Questions | Hop 1 | Hop 2 | Hop 3 | Hop 4 |
|---|---|---|---|---|---|
| 2 hops | 518 | 95.8 (94.8) | 86.9 (57.9) | | |
| 3 hops, one chain | 243 | 96.3 (92.6) | 72.4 (39.9) | 82.3 (68.3) | |
| 3 hops, two branches that meet | 73 | 94.5 (87.7) | 94.5 (91.8) | 89.0 (52.1) | |
| 4 hops, one chain | 108 | 86.1 (89.8) | 54.6 (17.6) | 36.1 (21.3) | 48.1 (41.7) |

- **The chain repairs the second hop.** On 2-hop questions, the second passage goes from 57.9% to 86.9%. On chains of 3 and 4 hops, it gains 32 and 37 points.
- **The third hop of a 4-hop chain is the weak point** (36.1%). Each requery text is the question plus one seed passage, so it finds a passage one hop from that seed, such as the passage about the director of a film, and not a passage two hops away. A second requery step might help here; this version doesn't have one.
- **On 4-hop questions, most missing passages are lost before the decision model.** With the NVFP4 setup, 56.9% of the gold passages of the 166 questions reach the top 5. Another 18.5% never enter the pool of 50, 16.4% are in the pool but not in the 15 passages that the decision model reads, and it ranks the last 8.1% below the top 5.
- **The last hop is often easier than the middle ones.** One likely reason: the question describes the passage of its last step more directly.

ᶜ MuSiQue has two other 4-hop shapes, which mix a chain and a branch: 27 and 31 questions. These groups are too small to read one by one, so the table puts them together.

## Other embedders

How much of the score comes from the embedder? I ran the NVFP4 chain with ten other embedding models, from 8B down to 22M parameters. Only the embedder changes. The passages, the requery and the decision model stay the same: Nemotron 3.5 Decision NVFP4 reads the first 15 passages of the pool. The rows go from the largest model to the smallest.

<p align="center">
  <img src="../assets/other_embedders.png" width="900" alt="Mean recall@5 of the full chain with eleven embedders, from the largest to the smallest: Nemotron 8B 86.0, Qwen3 8B 83.1, pplx-embed 4B 83.1, Qwen3 4B 82.1, Nemotron 1B 83.1, EmbeddingGemma 2 80.5, Harrier 0.6B 82.1, pplx-embed 0.6B 81.0, Qwen3 0.6B 77.0, bge-m3 76.9, all-MiniLM-L6-v2 69.8. HippoRAG 2 is at 78.2." />
</p>

| Embedder | Stage, R@5 (All@5) | MuSiQue | 2WikiMultiHopQA | HotpotQA | NQ | PopQA | Mean |
|---|---|---|---|---|---|---|---|
| Nemotron-3.5-Embed-8B-NVFP4 (main setup) | Dense search alone | 68.75 (36.4) | 75.62 (48.7) | 93.85 (88.2) | 73.53 (41.2) | 50.70 (1.7) | 72.49 (43.2) |
| | + requery, pool order | 74.12 (46.0) | 90.12 (72.7) | 97.15 (94.8) | 73.81 (42.5) | 53.90 (8.3) | 77.82 (52.9) |
| | + Nemotron 3.5 Decision | **83.85** (64.7) | **99.20** (97.3) | **99.20** (98.6) | **78.83** (50.9) | **69.00** (38.2) | **86.02** (69.9) |
| [Qwen3-Embedding-8B](https://huggingface.co/Qwen/Qwen3-Embedding-8B), OpenCode Go | Dense search alone | 59.68 (26.1) | 74.50 (47.4) | 91.05 (82.7) | 70.22 (37.2) | 50.65 (1.3) | 69.22 (38.9) |
| | + requery, pool order | 63.33 (33.9) | 89.40 (69.7) | 94.45 (89.5) | 70.14 (38.5) | 53.10 (6.4) | 74.09 (47.6) |
| | + Nemotron 3.5 Decision | 75.43 (50.9) | 98.10 (94.5) | 98.50 (97.2) | 78.35 (50.2) | 64.95 (29.9) | 83.07 (64.5) |
| [pplx-embed-v1-4b](https://huggingface.co/perplexity-ai/pplx-embed-v1-4b), BF16 | Dense search alone | 62.12 (26.7) | 72.38 (43.3) | 87.80 (76.6) | 69.64 (37.4) | 50.30 (0.7) | 68.45 (36.9) |
| | + requery, pool order | 66.41 (34.9) | 87.20 (66.8) | 93.05 (86.9) | 69.84 (37.4) | 51.40 (2.9) | 73.58 (45.8) |
| | + Nemotron 3.5 Decision | 80.07 (58.5) | 97.80 (93.3) | 98.25 (96.9) | 78.07 (49.8) | 61.10 (22.4) | 83.06 (64.2) |
| [Qwen3-Embedding-4B](https://huggingface.co/Qwen/Qwen3-Embedding-4B), BF16 | Dense search alone | 58.06 (23.0) | 73.35 (45.5) | 89.50 (79.9) | 68.35 (35.7) | 50.65 (1.3) | 67.98 (37.1) |
| | + requery, pool order | 61.38 (29.5) | 86.60 (66.1) | 92.85 (86.4) | 68.83 (36.2) | 51.90 (3.9) | 72.31 (44.4) |
| | + Nemotron 3.5 Decision | 74.58 (48.7) | 96.70 (90.1) | 97.80 (96.0) | 78.26 (50.1) | 63.15 (26.3) | 82.10 (62.2) |
| [Nemotron-3.5-Embed-1B-NVFP4](https://huggingface.co/nvidia/Nemotron-3.5-Embed-1B-NVFP4) | Dense search alone | 63.98 (29.5) | 72.90 (43.6) | 92.90 (86.4) | 70.78 (38.2) | 50.90 (1.9) | 70.29 (39.9) |
| | + requery, pool order | 67.62 (36.3) | 84.82 (63.7) | 95.80 (92.1) | 71.07 (39.3) | 52.10 (4.6) | 74.28 (47.2) |
| | + Nemotron 3.5 Decision | 78.95 (57.2) | 95.28 (86.6) | 98.75 (97.8) | 78.92 (51.0) | 63.55 (27.3) | 83.09 (64.0) |
| [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2), F16 | Dense search alone | 55.44 (22.3) | 70.33 (41.6) | 89.45 (80.4) | 68.36 (35.4) | 49.80 (2.5) | 66.68 (36.4) |
| | + requery, pool order | 58.74 (29.1) | 79.12 (56.4) | 93.35 (88.2) | 69.76 (37.5) | 52.30 (8.1) | 70.65 (43.9) |
| | + Nemotron 3.5 Decision | 72.53 (47.4) | 89.38 (73.9) | 97.40 (95.5) | 78.28 (49.8) | 65.00 (30.5) | 80.52 (59.4) |
| [Harrier-OSS-v1-0.6B](https://huggingface.co/microsoft/harrier-oss-v1-0.6b), Q8_0 | Dense search alone | 57.60 (22.4) | 72.28 (43.5) | 85.50 (72.2) | 68.34 (35.4) | 50.30 (0.9) | 66.80 (34.9) |
| | + requery, pool order | 61.55 (30.3) | 84.47 (64.2) | 91.85 (84.8) | 68.59 (36.4) | 52.35 (5.1) | 71.76 (44.2) |
| | + Nemotron 3.5 Decision | 75.33 (49.7) | 94.17 (82.6) | 98.15 (96.9) | 77.78 (49.2) | 64.85 (29.8) | 82.06 (61.6) |
| [pplx-embed-v1-0.6b](https://huggingface.co/perplexity-ai/pplx-embed-v1-0.6b), int8 output | Dense search alone | 61.42 (26.0) | 72.02 (42.6) | 87.35 (75.6) | 67.78 (35.2) | 50.25 (0.5) | 67.77 (36.0) |
| | + requery, pool order | 64.50 (32.3) | 83.47 (61.0) | 91.50 (83.8) | 68.21 (36.2) | 51.10 (2.4) | 71.76 (43.1) |
| | + Nemotron 3.5 Decision | 76.43 (51.4) | 94.55 (84.6) | 97.55 (95.4) | 77.72 (50.0) | 58.70 (17.5) | 80.99 (59.8) |
| [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B), Q8_0 | Dense search alone | 55.97 (20.5) | 69.77 (39.2) | 80.60 (62.8) | 63.98 (31.3) | 49.95 (0.2) | 64.06 (30.8) |
| | + requery, pool order | 58.52 (26.3) | 80.70 (55.8) | 84.85 (70.9) | 64.29 (32.2) | 49.85 (0.3) | 67.64 (37.1) |
| | + Nemotron 3.5 Decision | 69.51 (40.9) | 91.15 (76.9) | 93.70 (88.1) | 76.89 (48.0) | 53.60 (7.5) | 76.97 (52.3) |
| [bge-m3](https://huggingface.co/BAAI/bge-m3), FP32 | Dense search alone | 53.85 (19.4) | 71.10 (41.5) | 85.20 (72.1) | 65.48 (31.4) | 50.30 (1.0) | 65.19 (33.1) |
| | + requery, pool order | 55.09 (23.2) | 79.07 (54.1) | 87.20 (76.3) | 65.33 (33.0) | 50.55 (1.5) | 67.45 (37.6) |
| | + Nemotron 3.5 Decision | 67.99 (39.3) | 88.70 (71.2) | 94.85 (90.6) | 77.62 (49.5) | 55.20 (10.7) | 76.87 (52.3) |
| [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), FP32 | Dense search alone | 48.88 (14.0) | 60.75 (26.4) | 73.45 (51.1) | 62.01 (29.1) | 44.65 (0.3) | 57.95 (24.2) |
| | + requery, pool order | 50.06 (17.3) | 64.18 (32.6) | 75.80 (56.3) | 62.23 (30.3) | 44.45 (0.5) | 59.34 (27.4) |
| | + Nemotron 3.5 Decision | 61.88 (30.6) | 74.00 (47.1) | 87.35 (77.0) | 76.84 (47.5) | 48.75 (1.4) | 69.76 (40.7) |

- Bold marks the best R@5 of each column. The Nemotron rows are those of [Stage by stage](#stage-by-stage-on-all-1000-questions). The sizes: 7.6B parameters for Qwen3-Embedding-8B, 4.0B for the two 4B models, 1.55B for Nemotron-3.5-Embed-1B, 0.7B for EmbeddingGemma 2, 0.6B for Harrier, pplx-embed-v1-0.6b, Qwen3-Embedding-0.6B and bge-m3, and 22M for all-MiniLM-L6-v2.
- **The 1.55B Nemotron is level with models 3 to 5 times larger.** Its mean R@5 is 83.09, 2.93 points below the 8B Nemotron. It's level with Qwen3-Embedding-8B (+0.02, 95% CI −0.42 to +0.45) and pplx-embed-v1-4b (+0.03, −0.39 to +0.47), and ahead of Qwen3-Embedding-4B (+0.99, +0.54 to +1.45) and Harrier (+1.03, +0.60 to +1.47). The balance changes with the benchmark: against Qwen3-Embedding-8B, it gains 3.52 points on MuSiQue, and loses 2.83 on 2WikiMultiHopQA and 1.40 on PopQA.
- **A 0.6B embedder gets within 4 points of the main setup.** With Harrier, the mean R@5 is 82.06, against 86.02 with the Nemotron embedder and 83.07 with Qwen3-Embedding-8B. Harrier is about 13 times smaller than the two 8B models. The decision model still needs its own GPU, or a hosted route ([serving.md](serving.md)).
- **The decision model adds 8 to 10.5 points with every embedder.** From the pool order to the full chain, the mean rises by 8.2 points with the Nemotron embedder, 8.8 to 9.9 with most others, 10.3 with Harrier and 10.4 with all-MiniLM-L6-v2.
- **The pool sets the limit.** The embedders rank in nearly the same order on the full chain and on R@50, the recall of the whole pool: 94.89 for Nemotron, 92.77 for Qwen3-Embedding-8B, 92.71 for Nemotron-3.5-Embed-1B, 92.58 for pplx-embed-v1-4b, 92.50 for Harrier, 91.80 for Qwen3-Embedding-4B, 90.94 for pplx-embed-v1-0.6b, 90.54 for EmbeddingGemma 2, 87.40 for bge-m3, 87.35 for Qwen3-Embedding-0.6B and 80.79 for all-MiniLM-L6-v2. The decision model can only rank the passages that the two searches found.
- **Size isn't the whole story.** pplx-embed-v1-4b is level with Qwen3-Embedding-8B on the mean (−0.01, 95% CI −0.45 to +0.42), with half the parameters. At 0.6B, Harrier is 5.09 points ahead of Qwen3-Embedding-0.6B (95% CI +4.60 to +5.60) and pplx-embed-v1-0.6b 4.02 points ahead (+3.56 to +4.50). bge-m3 is level with Qwen3-Embedding-0.6B (−0.10, 95% CI −0.61 to +0.42).
- **MuSiQue depends most on the embedder.** It ranges from 61.88 (all-MiniLM-L6-v2) to 83.85. After the 8B Nemotron, pplx-embed-v1-4b (80.07) and Nemotron-3.5-Embed-1B (78.95) do best there, against 74.58 for Qwen3-Embedding-4B. On PopQA the pplx-embed models do worse: 61.10 and 58.70, against 64.85 for Harrier. On NQ, every embedder, MiniLM included, stays within 2.1 points of the main setup.
- **Seven of the ten are above HippoRAG 2.** Its full method reaches 78.22 with NV-Embed-v2, a 7B embedder, and a graph built by an LLM. Qwen3-Embedding-0.6B, bge-m3 and all-MiniLM-L6-v2 are below. The runs aren't paired, and the embedders differ.
- **A hosted copy gives the same scores.** I also ran Qwen3-Embedding-0.6B through DeepInfra (`Qwen/Qwen3-Embedding-0.6B`, 1024-d). Its mean R@5 is 76.83, against 76.97 with the Q8_0 file on a local GPU: the difference is 0.14 point (95% CI −0.03 to +0.31).
- **NVFP4 costs the 1B Nemotron nothing measurable.** I also ran its BF16 version, with vectors from DeepInfra (`nvidia/Nemotron-3.5-Embed-1B-BF16`). Its mean R@5 is 83.14, against 83.09 in NVFP4: the difference is 0.05 point (95% CI −0.17 to +0.28).

**How these runs were made.** One run per embedder, from 2026-12-20 to 2026-12-22, on all 1,000 test questions of each benchmark. Every embedder reads the same passages: the chunker counts tokens with the Nemotron tokenizer in every setup. The query instructions come from the model cards; EmbeddingGemma 2 also has one for passages (see [Other embedding models](serving.md#other-embedding-models)). The pplx-embed models, bge-m3 and all-MiniLM-L6-v2 take no instruction. For each model I compared the vectors of my server with a reference run of the same weights (sentence-transformers, on the CPU): the cosine is at least 0.999. Nemotron-3.5-Embed-1B-NVFP4 is the exception: I compared it with the BF16 vectors of DeepInfra, on 64 questions and 256 passages, and the mean cosine is 0.99 (NVFP4 rounds the weights, so the vectors aren't identical). The decision model ran on a rented RTX 5090. The rows without it use the method of [`scripts/stage_runs.py`](../scripts/stage_runs.py), through a copy adapted for these runs; on PopQA with Harrier, the script gives the same pool and dense rankings for all 1,000 questions.

| Embedder | Route | Weights |
|---|---|---|
| Qwen3-Embedding-8B | `opencode_go`, 4096-d | the model of OpenCode Go (`qwen3-embedding-8b`) |
| pplx-embed-v1-4b | `openai_compatible` on a sentence-transformers server, 2560-d | `perplexity-ai/pplx-embed-v1-4b`, revision `06456497`, in BF16 |
| Qwen3-Embedding-4B | `openai_compatible` on vLLM (`--runner pooling`), 2560-d | `Qwen/Qwen3-Embedding-4B`, revision `5cf2132a`, in BF16 |
| Nemotron-3.5-Embed-1B-NVFP4 | the package's vLLM route, 2048-d, on vLLM 0.32.0 ([command](serving.md#nemotron-1b-on-vllm)) | `nvidia/Nemotron-3.5-Embed-1B-NVFP4`, revision `568022c4` |
| EmbeddingGemma 2 | `openai_compatible` on `llama-server`, 768-d | [`embeddinggemma-2-F16.gguf`](https://huggingface.co/unsloth/embeddinggemma-2-GGUF), sha256 `0d4350867eddbb94af485501a3d07e9374c47779d88f8a39cd1abd6a8e2d0901` |
| Harrier-OSS-v1-0.6B | `openai_compatible` on `llama-server`, 1024-d | [`harrier-oss-v1-0.6B-Q8_0.gguf`](https://huggingface.co/SuperPauly/harrier-oss-v1-0.6b-gguf), sha256 `f97092bd73f6814b8b1170ca855071bc468b5fa2cf61a6de7e1d2c4a8a6a50b0` |
| pplx-embed-v1-0.6b | `openai_compatible` on a sentence-transformers server, 1024-d | `perplexity-ai/pplx-embed-v1-0.6b`, revision `2c4d510d`, in FP32 |
| Qwen3-Embedding-0.6B | `openai_compatible` on `llama-server`, 1024-d | [`Qwen3-Embedding-0.6B-Q8_0.gguf`](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF), sha256 `06507c7b42688469c4e7298b0a1e16deff06caf291cf0a5b278c308249c3e439` |
| bge-m3 | `openai_compatible` on a sentence-transformers server, 1024-d | `BAAI/bge-m3`, revision `5617a9f6`, in FP32 |
| all-MiniLM-L6-v2 | `openai_compatible` on a sentence-transformers server, 384-d | `sentence-transformers/all-MiniLM-L6-v2`, revision `1110a243`, in FP32 |

- **The sentence-transformers server** is a small script of my own, not part of the package. It loads the model with `SentenceTransformer(path, trust_remote_code=True)` and answers `/v1/embeddings` with `model.encode(texts)`, with the default settings of each model. The pplx-embed models return int8 vectors (values from −127 to 127); the route L2-normalizes them like any other vector.
- **all-MiniLM-L6-v2 reads at most 256 tokens.** Its default setting cuts longer texts. The passages have up to 384 tokens, so the end of the longest ones is lost. I kept the default, as for every other model.
- **I didn't use the GGUF files of pplx-embed.** The community GGUF of pplx-embed-v1-0.6b gave wrong vectors when `llama-server` received several texts in one request (cosine 0.75 with the reference, against 0.9995 for one text per request).

`llama-server` is from llama.cpp, commit `efe3626`, built for CUDA. The command for Harrier is below; Qwen3-Embedding-0.6B used the same flags. EmbeddingGemma 2 used `--pooling mean`, with the same flash attention and cache type flags; its other flags differed, but they only change the speed.

```bash
llama-server -m harrier-oss-v1-0.6B-Q8_0.gguf --alias harrier --embedding --pooling last \
    --ctx-size 8192 --batch-size 2048 --ubatch-size 2048 --parallel 4 --n-gpu-layers 99 \
    --flash-attn off --cache-type-k f32 --cache-type-v f32 --cache-ram 0 --no-cache-prompt --port 8080
skinnyrag index data/musique/corpus --out indexes/musique-harrier --embedder openai_compatible \
    --embedder-url http://127.0.0.1:8080/v1 --embedder-model harrier --embedder-dimension 1024
skinnyrag run indexes/musique-harrier --questions data/musique/questions.jsonl --out runs/musique-harrier.jsonl \
    --embedder openai_compatible --embedder-url http://127.0.0.1:8080/v1 --embedder-model harrier \
    --embedder-dimension 1024 \
    --embedder-query-instruction $'Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: ' \
    --decider http://127.0.0.1:8300/v1
```

## Gemini Decision 2, Jev 1.16, Nemotron 3.5 Decision and rerankers on the same passages

This section also covers Perplexity Decider v1.3 and Liquid d1.3. Decision models are new: which one ranks passages best, and do they beat rerankers? Each row ranks the same 15 passages with a different model, as the full chain does: the first 15 passages of the pool, for all 1,000 test questions of each benchmark. Inside each block, the rows are paired: same questions, same passages.

<p align="center">
  <img src="../assets/decision_models.png" width="900" alt="Ten models rank the same 15 passages, mean recall@5: Liquid d1.3-ultra 86.9, Jev 1.16 86.6, Liquid d1.3 86.4, Gemini Decision 2 86.4, Perplexity Decider v1.3 86.3, Nemotron 3.5 Decision 86.0, Perplexity Decider Flash v1.3 85.4, Jina reranker v3.5 82.1, no ranker 77.8, Qwen3-Reranker-8B 77.2, bge-reranker-v2-m3 73.6." />
</p>

| Embedder of the pools | Ranker of the first 15, R@5 (All@5) | MuSiQue | 2WikiMultiHopQA | HotpotQA | NQ | PopQA | Mean |
|---|---|---|---|---|---|---|---|
| [Nemotron-3.5-Embed-8B-NVFP4](https://huggingface.co/nvidia/Nemotron-3.5-Embed-8B-NVFP4) | None (pool order) | 74.12 (46.0) | 90.12 (72.7) | 97.15 (94.8) | 73.81 (42.5) | 53.90 (8.3) | 77.82 (52.9) |
| | [bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) | 67.70 (36.9) | 76.55 (49.4) | 94.90 (90.1) | 71.46 (40.0) | 57.50 (15.5) | 73.62 (46.4) |
| | [Qwen3-Reranker-8B](https://huggingface.co/Qwen/Qwen3-Reranker-8B) | 71.88 (43.3) | 81.72 (58.6) | 95.80 (91.8) | 76.97 (46.5) | 59.45 (19.7) | 77.17 (52.0) |
| | [Jina reranker v3.5](https://huggingface.co/jinaai/jina-reranker-v3.5) | 76.29 (50.7) | 95.95 (88.6) | 98.30 (96.9) | 75.01 (43.2) | 65.20 (30.6) | 82.15 (62.0) |
| | [Perplexity Decider Flash v1.3](https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.3) | 80.73 (58.9) | 99.22 (97.4) | 98.85 (97.9) | 80.00 (51.8) | 68.25 (36.7) | 85.41 (68.5) |
| | [Perplexity Decider v1.3](https://huggingface.co/perplexity-ai/pplx-decider-v1.3) (27B, on NVIDIA's API) | 84.21 (64.9) | 99.28 (97.5) | 99.10 (98.4) | 79.78 (53.3) | 69.35 (38.8) | 86.34 (70.6) |
| | [Nemotron 3.5 Decision](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4) † | 83.85 (64.7) | 99.20 (97.3) | 99.20 (98.6) | 78.83 (50.9) | 69.00 (38.2) | 86.02 (69.9) |
| | *[Gemini Decision 2](https://openrouter.ai/google/gemini-decision-2) (hosted, closed weights)* | 85.23 (66.6) | **99.33** (97.6) | **99.35** (98.9) | 79.83 (52.8) | 68.40 (36.8) | 86.43 (70.5) |
| | *[Jev 1.16](https://openrouter.ai/typesafe/jev-1.16) (hosted, closed weights)* | 84.24 (65.6) | **99.33** (97.6) | 99.20 (98.6) | 80.32 (53.9) | **69.75** (39.6) | 86.57 (71.1) |
| | *[Liquid d1.3](https://openrouter.ai/liquid/d1.3) (hosted, closed weights)* | 85.29 (67.6) | 99.28 (97.5) | 99.00 (98.2) | 81.27 (56.1) | 67.35 (35.1) | 86.44 (70.9) |
| | *[Liquid d1.3-ultra](https://openrouter.ai/liquid/d1.3-ultra) (hosted, closed weights)* | **85.59** (67.8) | 99.28 (97.5) | 99.25 (98.7) | **81.59** (56.3) | 68.90 (37.9) | **86.92** (71.6) |
| [Nemotron-3.5-Embed-8B, BF16](https://huggingface.co/nvidia/Nemotron-3.5-Embed-8B-BF16) | None (pool order) | 74.28 (46.1) | 90.35 (73.1) | 97.35 (94.9) | 73.90 (42.7) | 53.60 (7.8) | 77.90 (52.9) |
| | [Perplexity Decider Flash v1.3](https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.3) † | 80.62 (58.9) | 99.05 (96.9) | 98.85 (97.9) | 79.86 (51.8) | 67.30 (34.8) | 85.14 (68.1) |
| | [Nemotron 3.5 Decision](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4) | 83.78 (64.7) | 99.12 (97.1) | 99.30 (98.8) | 79.09 (51.1) | 67.95 (36.1) | 85.85 (69.6) |

The paired difference in R@5 between the NVFP4 setup and each other ranker, over the 5,000 questions:

| NVFP4 setup, minus… | R@5 difference (95% CI) |
|---|---|
| bge-reranker-v2-m3 | +12.39 (+11.74 to +13.06) |
| Qwen3-Reranker-8B | +8.85 (+8.25 to +9.44) |
| Jina reranker v3.5 | +3.87 (+3.40 to +4.33) |
| Perplexity Decider Flash v1.3, same passages | +0.61 (+0.30 to +0.91) |
| BF16 setup (its own passages) | +0.88 (+0.54 to +1.23) |
| Perplexity Decider v1.3 | −0.33 (−0.61 to −0.03) |
| Gemini Decision 2 | −0.41 (−0.69 to −0.15) |
| Jev 1.16 | −0.55 (−0.82 to −0.27) |
| Liquid d1.3 | −0.42 (−0.74 to −0.10) |
| Liquid d1.3-ultra | −0.90 (−1.20 to −0.62) |

- Bold marks the best R@5 of each column. † marks the two setups.
- On the same passages, Perplexity Decider Flash v1.3 is 3.26 points ahead of the Jina reranker v3.5 (95% CI +2.81 to +3.73).
- **A decision model ranks better than a reranker.** On the same 15 passages, the Jina reranker v3.5 gains 4.3 points over the pool order, Perplexity Decider Flash v1.3 gains 7.6 and Nemotron 3.5 Decision gains 8.2. Over Jina, Nemotron 3.5 Decision gains most on MuSiQue (+7.6) and least on HotpotQA (+0.9), where both rankers are close to 100. Jina is also much smaller (0.6B parameters, against 4.5B and 8B), so this test doesn't separate the effect of the size from the effect of the model type.
- **A local open model comes within 0.6 point of Gemini and Jev.** Gemini Decision 2 is 0.41 point ahead of Nemotron 3.5 Decision on the mean, mostly on MuSiQue (+1.4) and NQ (+1.0). I called it through OpenRouter on 2026-12-19 (snapshot `google/gemini-decision-2-20261215`); the 5,000 questions cost 1.53 USD. Jev 1.16 is 0.55 point ahead, mostly on NQ (+1.5) and PopQA (+0.8). I called it through OpenCode Go on 2026-12-19 (model `jev-1.16`); the 5,000 questions cost 0.31 USD, at a half-price offer (about 0.62 USD at the full price). Neither model is a route of the package. Hosted models can change without notice, so a new run may not give the same scores.
- **Perplexity Decider v1.3 is the best open-weights model here, by a small margin.** On the mean, it's 0.33 point ahead of Nemotron 3.5 Decision, level with Gemini Decision 2 (−0.08, 95% CI −0.32 to +0.15) and 0.22 behind Jev 1.16 (95% CI 0.01 to 0.44). No single benchmark separates it clearly from Nemotron: each of the five intervals includes zero. It's 0.93 point ahead of its smaller Flash version (95% CI +0.64 to +1.22), mostly on MuSiQue (+3.5).
- **How I ran Perplexity Decider v1.3.** It has 27B parameters and about 49 GiB of weights, so it doesn't fit on an RTX 5090. I called it through NVIDIA's API on 2026-12-20 (model `perplexity-ai/pplx-decider-v1.3`), on the free tier. The API reports about 13 times more input tokens than OpenRouter for the same request, so it seems to read the passages again for each score, while my Flash runs read them once. On 300 dev questions, the two hosts gave the same R@5 on all but one question. Its training data may include MuSiQue questions ([details](#training-data-of-the-models)).
- **Liquid d1.3-ultra ranks best.** On the mean, it's 0.90 point ahead of Nemotron 3.5 Decision, 0.35 ahead of Jev 1.16 (95% CI +0.08 to +0.63), 0.49 ahead of Gemini Decision 2 (+0.24 to +0.75) and 0.58 ahead of Perplexity Decider v1.3 (+0.30 to +0.86). Most of the gain is on MuSiQue (+1.74 over Nemotron, 95% CI +1.16 to +2.34) and NQ (+2.75, +1.63 to +3.90); on PopQA it's level with Nemotron. Its smaller version, Liquid d1.3, is level with Jev, Gemini and Decider v1.3, but 1.65 points behind Nemotron on PopQA. I called both through OpenRouter on 2026-12-21 (models `liquid/d1.3` and `liquid/d1.3-ultra`), with the request of the package's `openrouter` route; the 5,000 questions cost 0.57 USD with d1.3-ultra and 0.27 USD with d1.3. OpenRouter bills them for the tokens they read once: about 2,300 input tokens per MuSiQue question.
- SAG2 reports its best MuSiQue score with d1-ultra, an older Liquid model ([above](#other-recent-methods)). With d1.3-ultra on SkinnyRAG's pools, the chain reaches an R@5 of 85.59 on MuSiQue, against 86.12 for SAG2 with d1-ultra. The versions and the pipelines differ, so this isn't a paired comparison.
- **Jev 1.16 and Gemini Decision 2 are level on the mean.** Jev 1.16 is 0.14 point ahead of Gemini Decision 2, but the 95% CI (−0.11 to +0.37) includes zero. Gemini is better on MuSiQue (+1.0, 95% CI +0.5 to +1.5), and Jev on PopQA (+1.4, 95% CI +0.8 to +2.0).
- **Jev 1.16 returns scores with two decimals, so ties are common.** For 1,853 of the 5,000 questions, the 5th and 6th passages have the same score. As for every ranker, I order them by passage id. Leaving them in pool order instead gives the same mean (86.56 against 86.57).
- The Jev 1.16 row isn't comparable with the Zilliz + Jev 1.14 values [above](#comparison-with-published-results): they come from another pipeline, with other passages and an older version of Jev.
- **Two other rerankers rank below the pool order.** [bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) (fp16, at most 512 tokens) and [Qwen3-Reranker-8B](https://huggingface.co/Qwen/Qwen3-Reranker-8B) (bf16, the probability of "yes") each score one passage at a time against the question, with the settings and the instruction of their model cards. I didn't tune them; the decision models weren't tuned per benchmark either. Against the pool order, bge loses 4.20 points (95% CI 3.56 to 4.83) and Qwen3 loses 0.66 (0.05 to 1.25). They lose most on 2WikiMultiHopQA (76.55 and 81.72, against 90.12 in pool order). One likely reason: there, the requery has already put the second passage of the question into the pool, but that passage, read alone, shares few words with the question. The decision models read the 15 passages together, in one call. Qwen3 does help on the two single-hop benchmarks (+3.2 on NQ and +5.6 on PopQA).
- **The gain doesn't depend on one model.** The two local decision models are within 0.8 point of each other on the mean. Nemotron 3.5 Decision is better on MuSiQue (+3.1) and PopQA (+0.7), and worse on NQ (−1.2, 95% CI −2.2 to −0.1).
- **The NVFP4 embedder costs no accuracy.** With the same decision model, its mean R@5 is level with the BF16 embedder or slightly above: +0.17 with Nemotron 3.5 Decision (95% CI −0.05 to +0.39) and +0.27 with Perplexity Decider Flash v1.3. Its pools are as good (R@50 94.89 against 94.81). So most of the +0.88 of the NVFP4 setup over the BF16 setup comes from the decision model.

## Checks on the design

Three checks on the dev questions: how many passages the decision model should read, whether reading more dense results could replace the requery, and whether the order of the passages matters.

### How many passages the decision model reads

The chain sends the first 15 passages of the pool to the decision model. I fixed this number for latency, before any run on the dev set below. This test shows what the choice costs in recall. NVFP4 setup, 1,000 dev questions per benchmark:

| Dev R@5 | 15 passages (the chain) | 20 passages (difference, 95% CI) | 30 passages (difference, 95% CI) |
|---|---|---|---|
| MuSiQue | 84.30 | 85.83 (+1.52, +0.94 to +2.13) | 87.22 (+2.93, +2.17 to +3.73) |
| 2WikiMultiHopQA | 99.50 | 99.60 (+0.10, +0.03 to +0.20) | 99.70 (+0.20, 0.00 to +0.40) |
| HotpotQA | 99.45 | 99.55 (+0.10, 0.00 to +0.25) | 99.45 (0.00, −0.25 to +0.25) |
| **All three** | 94.42 | 94.99 (+0.57, +0.37 to +0.78) | 95.46 (+1.04, +0.76 to +1.34) |
| Median decision call | **150 ms** | 217 ms | 380 ms |

- **15 passages cost some recall on MuSiQue:** 1.5 points against 20 passages, and 2.9 against 30. On 2WikiMultiHopQA and HotpotQA, the difference is 0.2 points at most.
- **More passages make the decision call longer:** 1.4 times with 20 passages, and 2.5 times with 30. This call is the longest step of a search.
- **Single-hop questions aren't in this test,** because NQ and PopQA have no dev set.
- I didn't vary the number of seed passages (3) or the pool size (50).

### Reading more dense results instead of the requery

Could the decision model skip the requery, and read more results of the dense search? This test compares the real chain with a perfect ranker, which would always put the gold passages first, on the dense results alone. No decision model can do better on those passages. NVFP4 setup, 1,000 dev questions per benchmark. Each cell gives the R@5 of the real chain, then of the perfect ranker, with the difference and its 95% CI:

| Passages read by each | MuSiQue | 2WikiMultiHopQA | HotpotQA |
|---|---|---|---|
| 15 | 84.30 / 79.68 (+4.62, +3.38 to +5.83) | 99.50 / 82.38 (+17.12, +15.72 to +18.52) | 99.45 / 98.30 (+1.15, +0.55 to +1.75) |
| 20 | 85.83 / 81.64 (+4.18, +2.95 to +5.41) | 99.60 / 83.60 (+16.00, +14.60 to +17.40) | 99.55 / 98.60 (+0.95, +0.40 to +1.50) |
| 30 | 87.22 / 84.41 (+2.82, +1.58 to +4.07) | 99.70 / 84.92 (+14.78, +13.40 to +16.15) | 99.45 / 98.95 (+0.50, −0.05 to +1.05) |
| Chain 15, perfect ranker 50 | 84.30 / 86.88 (−2.58, −3.86 to −1.28) | 99.50 / 86.62 (+12.88, +11.57 to +14.18) | 99.45 / 99.30 (+0.15, −0.30 to +0.60) |

- **For the same number of passages, the requery does at least as well as a perfect ranker on the dense results.** It's ahead everywhere, except on HotpotQA with 30 passages, where the two are level.
- **On MuSiQue, a perfect ranker on the dense top 50 beats the chain on 15 passages,** by 2.6 points. I didn't run a real decision model on the dense top 50, so this case is still open. When the chain reads 30 passages, the two are level (87.22 against 86.88).
- [What each stage adds](#what-each-stage-adds) gives the perfect ranker on the test questions.

### Order of the passages

The chain sends the first 15 passages to the decision model in pool order. To check that this order doesn't carry the result, I shuffled these 15 passages (one fixed shuffle per question) and scored them again. NVFP4 setup, 1,000 dev questions per benchmark:

| Dev R@5 | MuSiQue | 2WikiMultiHopQA | HotpotQA | Mean |
|---|---|---|---|---|
| Pool order (the chain) | 84.30 | 99.50 | 99.45 | 94.42 |
| Shuffled | 84.55 | 99.45 | 99.55 | 94.52 |
| Difference (95% CI) | +0.25 (−0.17 to +0.66) | −0.05 (−0.22 to +0.07) | +0.10 (−0.15 to +0.40) | +0.10 (−0.07 to +0.28) |
| Same top 5 (as a set) | 450 / 1,000 | 299 / 1,000 | 350 / 1,000 | 37% |

- **The order has no measurable effect on the recall.** Every interval contains 0.
- **It does change the top 5.** Only 37% of the questions keep the same top 5 passages, even as a set. So the score of one passage depends on the passages around it. On 2WikiMultiHopQA and HotpotQA, R@5 stays above 99 in both orders, so there almost all the changes are among the passages that aren't needed for the answer.

## Single-hop retrieval on one million passages (RELEVER)

[RELEVER](https://github.com/airbagdeer/Relever) is a single-hop benchmark: 1,100 queries over 1,080,071 paragraphs, with many relevant paragraphs per query. I ran the NVFP4 setup on it zero-shot, with the same chain as the other benchmarks (dense top 50, 3 seeds, pool of 50, one decision call on 15 passages), except for a chunk size of 1,280 tokens so that each paragraph stays one passage. The RELEVER paper compares methods on the 508 queries with at most 50 relevant paragraphs. P@R is the precision in the top R passages, where R is the number of relevant paragraphs of the query.

**Limits of this run.** It's my only test on a million passages, and it's older than the other results on this page (before 2026-12-19). At this size, Milvus Lite needs more RAM than the 31 GB of my test machine, so I searched the vectors with an exact search on the GPU, which the library doesn't include. So you can't repeat this run with the package alone.

| Queries with at most 50 relevant paragraphs (508) | nDCG@10 | P@10 | P@R | MRR |
|---|---|---|---|---|
| Nemotron-3.5-Embed-8B-NVFP4, dense search alone | 0.1768 | 0.1413 | 0.1286 | 0.3300 |
| SkinnyRAG NVFP4 setup (the full chain) | 0.2455 | 0.1695 | 0.1456 | 0.4761 |
| SkinnyRAG NVFP4 setup without the requery | **0.2541** | **0.1752** | 0.1531 | **0.4954** |
| Best published value (jina-embeddings-v4 late interaction; ColBERTv2 for P@R) | 0.2169 | 0.1705 | **0.1559** | 0.3906 |
| Qwen3-Embedding-8B (published) | 0.1647 | 0.1315 | 0.1210 | 0.3089 |

- Without the requery, the decision model raises the nDCG@10 of the dense search alone by 44% (0.1768 to 0.2541) and its MRR by 50% (0.3300 to 0.4954), on one million passages. With the requery (the full chain), it raises them by 39% and 44%.
- The requery doesn't help single-hop questions: it fills half of the pool with neighbours of the seed passages, and costs about 0.01 of nDCG@10. I report the full chain as the main row, because SkinnyRAG uses the same settings on every corpus.
- On all 1,029 queries with at least one relevant paragraph, the full chain reaches nDCG@10 0.394 and MRR 0.637 (without the requery: 0.409 and 0.651).
- The published rows are embedders alone, with no reranking step, so they're a reference point, not a like-for-like comparison. ColBERTv2 keeps the best P@R.
- Only 7 of the 11,000 top-10 passages of the full chain have no relevance judgement, so missing judgements don't change these numbers.

## Protocol

### Benchmarks, metrics and setups

- **Benchmarks:** the five 1,000-question test subsets released with HippoRAG 2: MuSiQue, 2WikiMultiHopQA, HotpotQA, NQ and PopQA. `skinnyrag prepare` downloads the HippoRAG 2 release of each one, questions and passages.
- **Small corpora.** Each test corpus holds the passages of its 1,000 questions, distractors included: 6,119 to 11,656 documents. Every method compared here uses these corpora, but a real corpus can be much larger. My only test on a large corpus is [RELEVER](#single-hop-retrieval-on-one-million-passages-relever), with one million passages.
- **Every score uses all 1,000 test questions of a benchmark,** so you can compare your own results with these. Two results don't, and they say so: HyperAddress's R@2, All@5 and answers (its questions 200 to 999, scored on the same questions for SkinnyRAG), and the latency and energy (200 questions per benchmark). The tests on the dev set use 1,000 dev questions per benchmark.
- **Metrics:**
  - R@5: the mean share of the gold passages found in the top 5. A gold passage counts as found if one returned passage covers its gold span. The returned passage must come from the same source and the same version as the gold span.
  - All@5: the share of questions with every gold passage in the top 5.
  - `skinnyrag eval` reports R@k and All@k for k = 2, 5, 10, 15 and 50, with nDCG@10 and MRR@10. R@15 measures the passages the Decider reads; R@50 measures the whole pool, so it shows what the dense search and the requery found before any ranking.
  - EM and F1 score the answers of a chat model: see [Answers (EM and F1)](#answers-em-and-f1).
- **Chain:** dense search for the top 50 passages, a requery from the 3 best of them (MDR query form), a pool of 50, then one decision call on the first 15 passages of the pool, in pool order. The same settings on every benchmark.
- **Two setups** run this chain. Every result on this page names its setup:
  - **NVFP4 setup (main):** Nemotron-3.5-Embed-8B-NVFP4 and Nemotron-3.5-Decision-8B-NVFP4, both on vLLM, on one RTX 5090. The decision model runs with its fast attention layout, where the passages don't see the question. On dev questions, the default layout was about 9 times slower and not measurably more accurate ([serving](serving.md#the-nvfp4-setup-blackwell-gpus)).
  - **BF16 setup:** Nemotron-3.5-Embed-8B in BF16 and Perplexity Decider Flash v1.3, on `skinnyrag serve-decider` in fast mode. Both models ran on one RTX 5090, one after the other.
- **Intervals:** paired bootstrap, 10,000 resamples, seed 20261212.

### Three question sets

Each set has its own job:

| Set | Questions | Used for | Command |
| --- | --- | --- | --- |
| test | the 1,000 HippoRAG 2 questions of each benchmark | the reported results, run once with the frozen settings | `skinnyrag prepare <benchmark> --out data/<benchmark>` |
| dev | 1,000 other questions, MuSiQue, 2WikiMultiHopQA and HotpotQA only | checking and tuning the design of the chain | `... --set dev --out data/<benchmark>-dev` |
| select | 1,000 more questions, the same three benchmarks | choosing between frozen setups, with a rule written down before the run | `... --set select --out data/<benchmark>-select` |

- **Where the dev and select questions come from.** HotpotQA and 2WikiMultiHopQA: the official dev sets, which also hold the HippoRAG 2 test questions. MuSiQue: the official train set. Almost every unused MuSiQue dev question shares a gold paragraph with a test question, because MuSiQue builds its questions by chaining the same paragraphs; MuSiQue train shares no paragraph with MuSiQue dev. HippoRAG 2 also tuned its settings on MuSiQue train questions.
- **No leak into the test set of the same benchmark.** The check runs within each benchmark, not across benchmarks. A question can join dev or select only if none of its gold passages is among the passages of the test questions (gold passages and distractors), and none of the test gold passages is among its own passages. A question with the same text as a test question is left out. Two sets can still use different paragraphs of the same Wikipedia article: 172 of the 1,000 MuSiQue dev questions have a gold paragraph from an article that also holds a test gold paragraph. Dev and select follow the same rule against each other.
- **Same mix as the test set.** Each set has the question types of its test set: the hop counts for MuSiQue, the four question types for 2WikiMultiHopQA, bridge and comparison for HotpotQA (hard questions only, as in HippoRAG 2). The draw uses seed 0 and doesn't depend on the order of the source file.
- **Same corpus recipe.** The corpus of each set is the union of the passages of its questions, as HippoRAG 2 built its test corpora. Dev and select corpora have about as many passages as the test corpus (MuSiQue 11,958 and 11,769 against 11,656; 2WikiMultiHopQA 6,135 and 6,131 against 6,119; HotpotQA 9,762 and 9,718 against 9,811).
- **NQ and PopQA have only a test set.** The chain uses the same settings on every benchmark, so these two show how it does outside multi-hop questions. HyperAddress does the same: it fixed its settings on MuSiQue and kept them for every benchmark ([section 5.1](https://arxiv.org/abs/2610.35412)).
- **Settings frozen before the test runs.** I chose the settings and checked the design on the dev questions, then ran each setup once on the test set. I didn't use the select set for this release.
- **Why Nemotron in NVFP4.** At that precision, its embedder and its decision model fit together on one card, so the whole chain runs on one GPU.
- **The comparisons of models also use the test questions.** The [other embedders](#other-embedders) and the [other decision models and rerankers](#gemini-decision-2-jev-116-nemotron-35-decision-and-rerankers-on-the-same-passages) ran on the same test sets, to show how much each part matters. Their scores didn't choose the main setup or any setting.
- **One correction after the runs.** On 9 of the 2WikiMultiHopQA test questions, the preparation had missed one gold passage, because the benchmark gives a sentence number that doesn't exist in that passage. I fixed it and scored the saved rankings again. No setting and no ranking changed. The R@5 and All@5 of both setups stayed the same; the 2WikiMultiHopQA R@5 of the other rows moved by about 0.2 point at most.

### Training data of the models

This section is about the data that the model makers used; I trained no model. Any method that uses these models has the same limit, including those built on NV-Embed-v2.

I read the model cards. None of them names MuSiQue, 2WikiMultiHopQA or PopQA. A card can leave things out, so this doesn't prove that the models never saw them. For two models, Perplexity Decider v1.3 and its Flash version, I found a possible link to MuSiQue (see below).

- Nemotron 3.5 Embed takes its text training data from Nemotron-3-Embed-8B, whose card names HotpotQA and NQ. NV-Embed-v2, the embedder of HippoRAG 2, was also trained on HotpotQA and NQ, so the comparison with the same embedder (see [What each stage adds](#what-each-stage-adds)) doesn't depend on this.
- Perplexity Decider Flash v1.3 credits much of its gains to the tasksource collection. Tasksource includes a HotpotQA task (is this sentence a supporting fact of the question?) built from the HotpotQA distractor set. All 1,000 HippoRAG 2 HotpotQA questions are in the HotpotQA dev set, none in its train set. Tasksource also holds [question-answering tasks](https://github.com/sileod/tasksource/blob/6597164c/src/tasksource/extractive_tasks.py) built from MuSiQue, HotpotQA and NQ. They were added on 2026-10-20, before the model came out on 2026-11-10. The MuSiQue copy it uses holds the official train set, the source of the dev and select questions here, and the official dev set, the source of the test questions. The card doesn't say which tasks or splits were used, so the model may have seen some of these questions. This concerns the BF16 setup only: the NVFP4 setup uses Nemotron 3.5 Decision. The card of the larger Perplexity Decider v1.3, which I only compare as a ranker, credits tasksource too.
- The Nemotron 3.5 Decision card names no training dataset. It says its training data was decontaminated against decision benchmarks, not against these five.
- Of the [other embedders](#other-embedders), two cards name some of the five benchmarks. The training data of all-MiniLM-L6-v2 includes NQ. Nemotron-3.5-Embed-1B takes its text training data from Nemotron-3-Embed-1B, whose card names HotpotQA and NQ, like the 8B. The other cards name none of them, and most don't list their datasets.
- Liquid d1.3 and d1.3-ultra are hosted models with closed weights. Their OpenRouter pages say nothing about their training data.
- The largest gains are on MuSiQue and 2WikiMultiHopQA. No card names them, but MuSiQue is in tasksource, so read the BF16 scores on MuSiQue with care. On HotpotQA, every method is near the top (96 to 99 R@5).

## Reproduce

With the BF16 setup, give the URLs of the embedder and of `skinnyrag serve-decider`:

```bash
pip install skinnyrag
skinnyrag prepare musique --out data/musique --download
skinnyrag index data/musique/corpus --out indexes/musique --embedder <url>
skinnyrag run indexes/musique --questions data/musique/questions.jsonl \
    --out runs/musique-bf16.jsonl \
    --embedder <url> --decider <url>
skinnyrag eval runs/musique-bf16.jsonl --questions data/musique/questions.jsonl
```

For the NVFP4 setup, start both vLLM servers as in [serving.md](serving.md#the-nvfp4-setup-blackwell-gpus), then give their URLs:

```bash
skinnyrag index data/musique/corpus --out indexes/musique-nvfp4 \
    --embedder http://127.0.0.1:8001/v1
skinnyrag run indexes/musique-nvfp4 --questions data/musique/questions.jsonl \
    --out runs/musique-nvfp4.jsonl \
    --embedder http://127.0.0.1:8001/v1 --decider http://127.0.0.1:8300/v1
```

To compare the two setups on the same questions, with a paired 95% interval:

```bash
skinnyrag compare runs/musique-bf16.jsonl runs/musique-nvfp4.jsonl \
    --questions data/musique/questions.jsonl
```

## Repeating the results

- **Most results come from the package itself.** I ran `skinnyrag prepare`, `index`, `run` and `eval` on the HippoRAG 2 release of each benchmark, on 2026-12-19, with the commands above. The exceptions:
  - The rows of [What each stage adds](#what-each-stage-adds) that leave a stage out (dense search alone, pool order, decision model without the requery) come from [`scripts/stage_runs.py`](../scripts/stage_runs.py). It runs the same chain with one stage replaced.
  - The other decision models and rerankers on the same passages, and the [checks on the design](#checks-on-the-design) (20 and 30 passages, perfect ranker, shuffled order) and the comparison of the two attention layouts, use saved pools with scripts that aren't in this repository.
  - The breakdowns [by question type](#by-question-type) and [by missing hop](#which-hop-is-missing) read the saved run files with scripts that aren't in this repository.
  - The [other embedders](#other-embedders) ran through the package, but the servers of the models aren't part of it: llama.cpp's `llama-server`, vLLM and a small sentence-transformers script of my own.
  - NV-Embed-v2 ran on a small server of my own: SkinnyRAG has no route for it (its licence allows research use only). RELEVER used an exact search on the GPU, as [its section](#single-hop-retrieval-on-one-million-passages-relever) says.
- **The chain is deterministic.** I ran both setups again offline, from the saved embeddings and decision scores: they returned the same top 5 for all 5,000 questions. Two passages with the same score are always ordered by passage id.
- **The model scores can move a little.** A GPU doesn't give exactly the same numbers with another card, another vLLM build or other batch sizes. So a run on your machine can change the order of a few passages with close scores, and move a benchmark by a few tenths of a point. The embedder is affected too: on another corpus, two runs of the NVFP4 embedder on the same card, with the same software, shared on average 47.4 of the 50 dense passages of each question. To compare two setups, keep the saved embeddings (`--cache`) and change one thing at a time.
