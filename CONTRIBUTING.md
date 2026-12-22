# Contributing to SkinnyRAG

## Development setup

```bash
git clone https://github.com/jeremypoulain/skinnyrag.git
cd skinnyrag
python -m pip install -e ".[dev]"     # or: uv sync --extra dev
pre-commit install --hook-type pre-commit --hook-type commit-msg
```

If you work on the Decider server, add the `server` extra. Your machine needs a CUDA GPU. [docs/architecture.md](docs/architecture.md) describes how the package fits together. The design rules are [below](#design-rules).

## Checks

```bash
ruff check . && ruff format --check .
mypy                                        # strict
python -m pytest -m "not gpu" -n 4 --cov    # what the CI runs
```

`make check` runs the first three commands. Tests that need a CUDA GPU have the mark `gpu`, and CI doesn't run them. If your change can move the rankings (requery, rerank, chunking, embedding payloads or cache keys), say so in the pull request: the maintainer checks it against the frozen benchmark runs, which aren't in the repository.

## Code style

- Lines up to 120 characters, formatted with `ruff format`.
- Typed everywhere; `mypy --strict` passes.
- Put imports at module scope. Group them in this order: standard library, third-party, then `skinnyrag`. Optional dependencies (the `server` extra) load through the lazy loaders. If an optional package is missing, the loader raises an `ImportError`. The error names the extra that you must install.
- A bug fix comes with a test that fails without it.

## Design rules

The code in this repository should be a clear example of ML engineering code. Reviewers check these rules in every pull request.

**Interfaces and data**
- **Protocols at the boundaries.** `Embedder`, `Decider` and `VectorStore` are `typing.Protocol` definitions in `skinnyrag/types.py`. The chain uses only these protocols. The HTTP clients and the Milvus store are the concrete implementations. Tests pass fake implementations that follow the same protocols.
- **Immutable value objects.** `Document`, `Passage`, `Hit`, `StageTimings` and all settings objects can't change after creation. They're dataclasses with `frozen=True` and `slots=True`. Each one validates its fields in `__post_init__`. If a field is invalid, `__post_init__` raises `ValueError`. Don't use mutable default values. Don't pass a `dict[str, Any]` from one module to another.
- **One settings object per component** (`EmbedderSettings`, `DeciderSettings`, `IndexSettings`). Create each settings object from explicit arguments. API keys come from the environment in one place only: `read_api_key` in `clients/transport.py`. The tokenizer path and the standard Hugging Face cache variables locate the tokenizer file. There's no global configuration. There's no YAML settings file. There's no hidden singleton (one shared global object).

**Structure**
- **Composition over inheritance.** No class hierarchy is deeper than one level. `SkinnyRAG` joins an embedder, a store and a Decider. You pass these parts in. Or the `open` and `build` class methods create them.
- **One job per class.** Split a class that does two jobs, for example one that both sends HTTP requests and ranks passages. Size alone isn't a reason to split: the chain and the store have many public methods because they implement a protocol. Prefer pure functions where no state is needed. Merging, metrics and chunk boundaries are plain functions.
- **Explicit resource lifetimes.** A client that holds connections must implement `close()` and the context-manager protocol. `SkinnyRAG` closes the clients and stores that it opened itself.

**Errors, typing, logging, performance**
- **Errors.** `SkinnyRAGError` is the base class for errors. Its subclasses are `ConfigurationError`, `ServiceError`, `CacheMissError`, `StoreError` and `GpuMemoryError`. A `ServiceError` reports a network or HTTP failure. It carries the HTTP status and the route (the name of the failed request). It never carries the response body or the API key. Raise these errors, or raise `ValueError` or `TypeError` for invalid arguments. Never use `assert` for validation.
- **Typing.** `mypy --strict` passes. Don't use `Any` in public signatures. Don't add a `# type: ignore` comment without a reason on the same line.
- **Logging.** Log through the module logger only. Use DEBUG for detail about each request. Use INFO for a summary of each stage. A trace is data in a `StageTimings` object. It isn't a log line.
- **Performance.** Batch the embedding requests. Use one Milvus search call per query for all requery vectors. Keep one kept-alive connection per client. Do no work when a module is imported.

**Tests**
- Unit tests per module.
- An end-to-end test on a 10-document toy corpus, with the fake servers in `tests/fakes.py`.
- A check against the saved benchmark runs before each release. The maintainer runs it, because those runs aren't in the repository.
- Aim for 90% coverage of the core. CI reports the coverage but doesn't enforce a threshold yet.

**Documentation**
- Sphinx docstrings on every public object.
- Keep these files up to date: [docs/architecture.md](docs/architecture.md) for the data flow and the modules; `docs/benchmarks.md` for the protocol, the benchmark results, the latency and the energy; `docs/serving.md` for the model servers and their settings.

## Commit messages

The `commit-msg` hook and the CI check every message.

```
Merge the seed hit lists by round-robin interleave

Optional body: what changed and why, wrapped at 72 columns. Name the
benchmark number it affects, if any.
```

- **Subject**: write a sentence in the imperative mood, for example "Add", "Fix", "Keep" or "Refuse". Start with a capital letter. Use at most 90 characters. Don't end with a period. Don't add a `type:` prefix.
- **Body** (optional): separate the body from the subject with an empty line. The body explains why you made the change.
- **One logical change per commit**: put the tests in the same commit as the code they cover. Keep refactors in a separate commit from behaviour changes.

Examples:

```
Keep pool order for the Decider inputs
Refuse a Decider server that reports another revision
Reuse one kept-alive HTTPS connection for embeddings
Compare the top 5 against the frozen benchmark runs
```

## Pull requests

- Keep a pull request to one topic. Write what changed and why. List the tests that you ran: the CPU suite and any GPU tests.
- Pull requests are squash-merged. The title follows the subject rules above.
- User-visible changes go in `CHANGELOG.md` under "Unreleased".

## Releases

1. Move the "Unreleased" entries of `CHANGELOG.md` under the new version.
2. Set the version in `pyproject.toml`, `src/skinnyrag/__init__.py` and `CITATION.cff`, then run `uv lock`.
3. Commit with "Release X.Y.Z".
4. Rehearse with the manual "Publish to TestPyPI" workflow if the packaging changed.
5. Tag `vX.Y.Z` and push the tag. The `publish.yml` workflow then tests, builds and publishes the package to PyPI by trusted publishing. No token is stored.
