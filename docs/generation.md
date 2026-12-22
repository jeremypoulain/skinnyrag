# Answering questions

After retrieval, a chat model can write an answer from the best passages. This optional step doesn't change the search, requery or Decider ranking.

## Ask one question

These examples use an existing index in `my_index/` and read `OPENROUTER_API_KEY` from your environment. For other chat models, see [Choose a provider](#choose-a-provider).

### Command line

```bash
skinnyrag ask my_index/ "Who directed the film in which …?" \
  --embedder openrouter --decider openrouter \
  --provider openrouter --model openai/gpt-4o-mini
```

By default, the answer includes numbered citations. Each source shows the file, character range and start of the passage. Here's an example.

```text
The film was directed by Jane Doe [1].

Sources:
[1] 3f2a9c01b7de.md:0-412  # The Film The Film is a 1998 drama directed by Jane Doe …
```

- `--json` prints the whole answer as one JSON line: text, citations, abstention, provider, the model the provider actually served, token counts and cost.

- `--answer-cache answers.sqlite3` saves answers for [reuse](#reuse-cached-answers).

### Python

```python
from skinnyrag import GeneratorSettings, SkinnyRAG

generator = GeneratorSettings(provider="openrouter", model="openai/gpt-4o-mini")
with SkinnyRAG.open(
    "my_index/",
    embedder="openrouter",
    decider="openrouter",
    generator=generator,
) as rag:
    answer = rag.answer("Who directed the film in which …?")
    print(answer.text)
    for hit in answer.citations:
        print(hit.passage.source_id, hit.passage.start, hit.passage.end)
```

### Preview the context

Use `--show-context` or `rag.build_context(question)` to check which passages the chat model would see. Retrieval still runs and hosted retrieval calls may cost money. You don't need a generator, chat model or generation key.

```bash
skinnyrag ask my_index/ "Who directed the film in which …?" \
  --embedder openrouter --decider openrouter --show-context
```

## Choose a provider

Choose a model your provider serves. All three built-in providers use the OpenAI chat completions API and support every SkinnyRAG prompt. For other APIs, [write your own generator](#write-your-own-generator).

| Provider | Endpoint | Key | Models |
|---|---|---|---|
| `openrouter` | OpenRouter | `OPENROUTER_API_KEY` | Any OpenRouter model, for example `openai/gpt-4o-mini` |
| `opencode_go` | OpenCode Go | `OPENCODE_GO_API_KEY` | The models of an OpenCode Go plan |
| `openai_compatible` | Any URL, given with `--provider-url` | The variable you name with `--provider-key-env`, or no key | Any model that server serves |

OpenCode Go is built for coding agents and watches its traffic for abuse. Its chat requests must carry a session id in `x-opencode-session`; SkinnyRAG sends one id per client, so one per `ask` or per `run`.

### A server with an OpenAI-style chat API

Most hosted APIs and local servers accept the OpenAI chat-completions request: Z.AI, DeepInfra, Together, Groq, Mistral, or a local vLLM, SGLang or Ollama server. Use the `openai_compatible` provider with the server URL (the part before `/chat/completions`):

```bash
# A hosted API: the key is read from the variable you name, and sent only to this URL.
export ZAI_API_KEY=...
skinnyrag ask my_index/ "Who directed the film in which …?" \
  --embedder openrouter --decider openrouter \
  --provider openai_compatible --provider-url https://api.z.ai/api/paas/v4 \
  --provider-key-env ZAI_API_KEY --model glm-4.6

# A local server with no key, such as SGLang: leave out --provider-key-env.
skinnyrag ask my_index/ "Who directed the film in which …?" \
  --embedder openrouter --decider openrouter \
  --provider openai_compatible --provider-url http://127.0.0.1:30000/v1 --model Qwen/Qwen3-8B
```

From Python, the same settings are `GeneratorSettings(provider="openai_compatible", base_url=..., key_variable="ZAI_API_KEY", model=...)`.

- **Keys stay with their provider.** `openrouter` and `opencode_go` always call their own endpoint with their own key: they refuse `--provider-url` and `--provider-key-env`. So your OpenRouter key is never sent to another server.
- **Labels.** The run file and the answer cache name the provider `openai_compatible`, and the cache key holds the URL, so answers from two servers never mix.
- **Thinking.** `--reasoning-effort` is sent as the top-level `reasoning_effort` field, as the OpenAI API expects. A server that doesn't know the field may ignore it or refuse the request; leave the option out then.
- **Cost.** The cost is read from `usage.cost` when the server reports it. Most servers don't, and the run then logs that no cost was reported.

## Cited answers and abstention

The default prompt is `rag_v1`.

- **Passages shown once.** Two passages of the same document that overlap are merged into one numbered block, so the model never reads the same text twice.
- **Citations checked.** Each `[n]` is mapped back to its passage. An answer that cites nothing, cites a number that wasn't shown, or writes `[1, 2]` instead of `[1][2]` gets `citation_error=True`. It's logged and returned as is, never changed.
- **Abstention.** When the passages don't answer the question, the model replies `Insufficient evidence.` (in English, whatever the language of the question), and `abstained` is `True`. With no passage to show, the chain abstains without calling the chat model.
- **Language.** The answer is written in the language of the question.

### Set a minimum score

With `--min-score X` or `GeneratorSettings(min_score=X)`, SkinnyRAG skips the chat call and abstains if the best Decider score among the selected passages is below `X`.

There's no default threshold. Scores vary by corpus and Decider route. Run `ask --json` on a few dozen representative questions. Compare `top_score` for correct answers and abstentions before choosing a cutoff.

`min_score` applies to `ask` and `SkinnyRAG.answer` only. A run file answers every question, so `AnswerOptions` refuses a generator with a `min_score`.

## Answer a question file

`skinnyrag run --generate` writes one answer per question next to its ranked pool:

```bash
skinnyrag run my_index/ --questions data/musique/questions.jsonl --out runs/musique_answers.jsonl \
  --embedder openrouter --decider openrouter \
  --generate --provider openrouter --model openai/gpt-4o-mini --answer-cache answers.sqlite3
```

### Choose what the model sees

- `--passages N` shows the first N passages of the ranked pool (10 by default). `--passages 0` asks the question with no passage at all (closed book); it needs a short-answer prompt such as `reader_v1` or `hipporag_qa_v1`.
- `--ranking run.jsonl` takes the ranked pools from an existing run file instead of running retrieval. It opens only the index, to read the passage texts, so it needs no embedder and no Decider. Use it to try several readers on one retrieval run, or to answer from rankings made by another stage, such as dense search only.

### Control generation

- `--provider-order openai` (OpenRouter only) sends every call to these upstream providers, in order, with no fallback to another one. Without it, OpenRouter may route some questions to another provider of the same model.
- `--reasoning-effort none|low|medium|high` controls thinking on models that have it. `none` turns thinking off; OpenCode Go can't turn it off.
- `--max-tokens` is the answer budget. A cut answer (`finish_reason` `length`) is kept and counted by `eval`, never dropped.

### Read the run file

| Fields | Meaning |
|---|---|
| `answer`, `finish_reason` | Raw reply and why generation stopped |
| `provider`, `model`, `endpoint` | Requested provider, model and URL without credentials or query string |
| `served_model`, `served_provider` | Model and provider that handled the request, when reported |
| `prompt_version`, `passages` | Prompt and passage count |
| `abstained`, `citation_error`, `cited_passage_ids` | Whether the model abstained, whether citations were valid and which passages it cited |
| `usage` | Token counts and cost, when reported |

At the end of the run, the command logs the total reported cost.

### Reuse cached answers

The cache key includes the provider, endpoint, model, prompt version, exact messages, token budget, temperature, reasoning effort and provider order. It excludes the run, split and question id.

- Use the same `--answer-cache` to resume an interrupted run or expand a small trial. SkinnyRAG writes partial results and reuses matching answers.
- Add `--cache-only` to stop on a cache miss before paying for another answer.

### When a question gets no answer

An empty reply or HTTP 400, 403 or 422 leaves `answer` empty. The run records the reason in `generation_error` and continues. Evaluation counts the answer as wrong and increments `generation_failures`. Failures aren't cached, so a rerun with the same cache retries those questions.

The run stops on an invalid key (401), persistent quota or server errors, or five consecutive question failures. Check the model name and settings if several questions fail in a row.

## Prompts

A prompt is a versioned text file in `skinnyrag/prompts/`. A released file never changes; a change gets a new version, so past runs stay reproducible. Choose one with `--prompt-version` or `GeneratorSettings(prompt_version=...)`.

| Version | Answer | Use it for |
|---|---|---|
| `rag_v1` (default) | A cited answer, `[n]` after each claim, or exactly `Insufficient evidence.` | Applications |
| `reader_v1` | A short answer of a few words | Short-answer checks, closed book |
| `hipporag_qa_v1` | Reasoning after `Thought:`, then `Answer: …` | EM and F1 comparable with HippoRAG 2 and the systems that use its reader |
| `hyperaddress_qa_v1` | The answer only, scored on its first line | EM and F1 comparable with HyperAddress |

### `hipporag_qa_v1`: HippoRAG 2's reader

This is the QA prompt of HippoRAG 2 (`rag_qa_musique.py`, commit `d5c8329`), byte for byte: a system message, one worked example, then the passages and the question. Each passage is shown as `Wikipedia Title: {title}` followed by its text. The answer is the text after the first `Answer:` of the reply, as HippoRAG 2 reads it.

### `hyperaddress_qa_v1`: HyperAddress's reader

This is the QA prompt of HyperAddress's EM and F1 script (`analysis/answer.py` of `Sonnet1219/HyperAddress-dev`, commit `92912c9`), byte for byte: one system sentence asking for the answer only, then the titled passages, the question and `Answer:`. The answer is the first line of the reply. HyperAddress reports its scores with Qwen3.5-27B, thinking off, greedy, and a budget of 32 tokens, so match it with `--reasoning-effort none --max-tokens 32`.

### Whole documents

In `run --generate`, `hipporag_qa_v1` and `hyperaddress_qa_v1` get the **whole source document** of each passage shown, once per document, from the corpus folder (`--corpus`, by default `corpus/` next to the questions file). HippoRAG 2 shows whole paragraphs, and a few long paragraphs are cut into two chunks in a SkinnyRAG index.

`--passages` then counts documents, not chunks. When two of the best chunks come from one document, the reader gets the next document of the pool instead, so it reads 5 documents with `--passages 5`, as HippoRAG 2 and HyperAddress show 5 corpus passages. Without this rule, 18 % of the 2WikiMultiHopQA questions and 10 % of the PopQA questions would show only 4 documents or fewer.

## Score the answers

`skinnyrag eval` scores the answers when the run holds them. It reads the gold answers from `gold_answers.jsonl`, which `skinnyrag prepare` writes next to `questions.jsonl` (or from `--gold-answers`).

```text
answers: 1000, 1000 with gold answers
EM 41.20 [38.10; 44.30]   F1 54.70 [51.90; 57.40]
without abstentions: EM 45.00   F1 59.80
abstentions 84 (with all evidence shown: 21)   answers without all evidence shown 230
citation errors 3   cut by the token budget 0   no 'Answer:' marker 0
gold answer in the passages shown 78.40
```

(The numbers above only show the format.)

- **EM and F1** use the SQuAD normalisation (lower case, no punctuation, no articles, single spaces) and the best score over the gold answers of the question. The interval is a 95 % bootstrap interval. An abstention scores 0.
- **Abstentions with all evidence shown** are abstentions while every gold fact was in the passages shown: the reader missed it. **Answers without all evidence shown** are answers while a gold fact was missing: the answer may be a guess.
- **Gold answer in the passages shown** reads the corpus files (`corpus/` next to the questions file, or `--corpus`). It's the share of questions whose gold answer appears in the text the model was given: a ceiling for a reader that copies its answer from the passages.

`skinnyrag compare BASE NEW --questions Q --metric em` (or `f1`) gives the paired EM or F1 difference of two answer runs on the same questions, with the same bootstrap as R@k.

## Costs

OpenRouter reports the cost of each call. At its prices of December 2026, GPT-4o-mini costs 0.15 USD per million input tokens and 0.60 USD per million output tokens: about 0.0003 USD per question with 5 passages and `hipporag_qa_v1`, so about 0.30 USD for 1,000 questions. Check the current price before a large run.

## Write your own generator

For an API that isn't OpenAI-style, or to add your own logic, write a class with `provider`, `model` and a `generate(question, passages)` method. `build_messages` writes the messages of a SkinnyRAG prompt, and `read_citations` reads the `[n]` citations and the abstention back, as the built-in client does:

```python
from skinnyrag import SkinnyRAG
from skinnyrag.answers import read_citations
from skinnyrag.prompts import build_messages
from skinnyrag.types import GeneratedText, TokenUsage


class MyGenerator:
    provider = "my_api"
    model = "my-model"
    # Optional: without them, the chain uses rag_v1, 10 passages and no min_score.
    prompt_version = "rag_v1"
    passages = 5
    min_score = None

    def generate(self, question, passages):
        messages, blocks = build_messages(self.prompt_version, question, passages)
        text = call_my_api(messages)  # [{"role": ..., "content": ...}, ...]
        raw = GeneratedText(
            text=text, provider=self.provider, model=self.model, usage=TokenUsage(None, None), finish_reason="stop"
        )
        return read_citations(raw, blocks)


with SkinnyRAG.open("my_index/", embedder=..., decider=..., generator=MyGenerator()) as rag:
    print(rag.answer("Who directed the film in which …?").text)
```

You can also pass your generator to `SkinnyRAG(store, embedder, decider, generator=...)` or `skinnyrag.run_file.AnswerOptions(generator=...)`.

- Close its connections yourself. SkinnyRAG doesn't close a generator you supply.
- Set `endpoint` to a URL to include it in run files. Otherwise the field is `null`.
- If `generate` raises a `ServiceError` with a status in `skinnyrag.run_file.QUESTION_FAILURE_STATUSES`, the run records a failed answer and continues.
