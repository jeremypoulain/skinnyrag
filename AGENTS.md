# Repository instructions

SkinnyRAG is a Python library for graph-free multi-hop retrieval: a dense search, one requery, and one non-generative call to a decision model. An optional stage writes the answer. The package also builds indexes, prepares the benchmarks, scores runs, and serves one of the decision models.

Before a change, read:
- [docs/architecture.md](docs/architecture.md): the data flow, the modules, the ranking rules, the routes and the caches;
- [CONTRIBUTING.md](CONTRIBUTING.md): the design rules and the commit rules. This file doesn't repeat them;
- `docs/REFERENCE_NOTES.md`, if it exists: the maintainer's local notes. Git ignores it.

Do only what the task asks. Don't add an option, a command or a dependency that nobody asked for.

## Commands

- **Install:** `python -m pip install -e ".[dev]"`, or `uv sync --extra dev`.
- **Lint:** `ruff check . && ruff format --check .`
- **Types:** `mypy` (strict).
- **Fast unit tests:** `python -m pytest -m "not integration and not gpu" -n 4`.
- **CI tests:** `python -m pytest -m "not gpu" -n 4`.
- **One test:** `python -m pytest tests/retrieval/test_requery.py -k interleave`.

## What to check after a change

| Change | Checks |
| --- | --- |
| Comments, docstrings, Markdown, error messages | Ruff on the edited files. No pytest. |
| Pure code in one module (`requery`, `rerank`, `prompts`, settings) | Ruff, mypy, then the unit tests of the module. |
| A client, the store, the index build, the chain or the CLI | Ruff, mypy, then all the tests of the module, integration included. |
| Shared code (`types.py`, `errors.py`, `defaults.py`), or the end of a task | Ruff and mypy on the repository, then the CI tests. |
| Anything that can change a ranking: requery, rerank, chunking, embedding payloads, cache keys, benchmark preparation | The CI tests. Then say it in your report: the maintainer checks it against saved benchmark runs, which aren't in the repository. |

- To fix a failing test, run only that test until it passes. Then run the tests of its module once.
- Don't run a test again when nothing it covers has changed.
- Never run the `gpu` tests unless the maintainer asks: the GPU may be busy.

## Code rules

- **Names** are explicit and carry their unit: `retry_delay_sec`.
- **Constants** sit at the top of the module, or inside the one class or function that uses them.
- **Functions:** early returns, no nested functions. Put a blank line between steps. When a function has several steps, start each one with a one-line comment that gives its purpose.
- **Errors:** catch only the operation that can fail, with a specific exception. No broad `except Exception` (Ruff doesn't catch it), and never hide an error.
- **Docstrings:** Sphinx style (`:param name:`, `:return:`, never `:rtype:`). One line is enough for a simple helper.
- **CPU first.** Indexing, search and evaluation run without a GPU. A feature that needs a recent GPU is opt-in.
- **Optional packages** (`torch`, `transformers`, `pymilvus`) load through their lazy loader, so `import skinnyrag` works without them.
- **Output:** only the CLI prints and configures logging.
- **Secrets:** API keys come from environment variables (see `.env.example`). They never appear in logs, errors, traces or saved files. The library never reads a `.env` file.
- **Network:** batch the requests and reuse the connections. Never send one request per text in a loop.
- **Same input, same output:** when two passages have the same score, order them by passage id. Never rely on the order of a set or a hash. Seeds are explicit parameters.
- **Frozen defaults:** `defaults.py` holds the settings of the benchmark chain, each with a note on its source. Changing one changes the published results: ask first.
- **Prompts:** a released prompt file never changes. A change gets a new file with a new version name.
- **Downloads:** every benchmark file is pinned by URL, size and sha256.

## Tests

- **Every test must be able to fail on a plausible bug.** Name that bug before you write the test.
- Good targets: ranking ties, cache keys, request payloads, retries, secrets kept out of messages, and two paths that must agree (`search_many` and `search`, cached and not cached).
- Skip constants, getters, mocks that return what they were given, and what the end-to-end test already covers.
- One behaviour per test. Use parameters instead of copies.
- One test file per module, in the same folder structure: `src/skinnyrag/clients/embeddings.py` is tested by `tests/clients/test_embeddings.py`.
- Tests never use the network. Use the local fake servers of `tests/fakes.py`. Skip a test when an optional package is missing.
- **Markers:**
  - none: a unit test, on CPU, with no socket, well under 1 second;
  - `integration`: starts a fake server or Milvus Lite;
  - `gpu`: loads model weights.

## Writing

Readers are data and ML engineers, and many aren't native English speakers. This applies to docs, docstrings, comments and error messages.

- Use common words and short sentences, with one idea each. Explain a technical term once.
- Use the project's words: passage, question, seed passage, pool, requery, Decider call, route, run.
- Use contractions in the Markdown docs ("doesn't", "there's").
- An error message says what is wrong and how to fix it: "the Decider server reports fast=false: start it with `skinnyrag serve-decider --fast`".
- Bad: ":param seeds: Ordered dense head retained for requery."
  Good: ":param seeds: The 3 best passages of the dense search, in rank order. The requery starts from them."

Two traps in `README.md`:
- **Links are full public URLs,** because PyPI doesn't resolve relative ones.
- **The hosted quickstart shows real output,** with character positions in `docs/serving.md`. After a change to that file, tell the maintainer to check the output again: it needs paid API calls.

## Benchmarks

- **Tune on `dev` only.** Use `select` to choose between two finished setups, with a rule written before the run. Run `test` once per finished setup, and never use it to choose.
- **Every published score uses all 1,000 test questions** of a benchmark. Name any exception next to the score.
- Make no paid API call without the maintainer's explicit approval.

## Git

- Don't commit or push unless you're asked.
- Put user-visible changes in `CHANGELOG.md`.
- Never commit data, indexes, caches, runs, `.env` files or build outputs. Never write a private path in a tracked file.
- Several agents may work here at once. Change only the files of your task.
