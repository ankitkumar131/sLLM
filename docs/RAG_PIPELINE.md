# RAG pipeline

Retrieval-augmented generation lets a small model answer questions about code it
was never trained on. The model stays small; the knowledge lives in an index.

This project uses a deliberately simple, inspectable pipeline:

```text
target repo/docs
      │
      ▼
[1] discover files ──► [2] chunk ──► [3] embed ──► [4] SQLite vector store
                                                           │
question ──► [5] retrieve (cosine + MMR) ──► [6] build prompt ──► Ollama/scratch ──► answer
                                                                              │
                                                              [7] eval hit@k / MRR
```

No vector server, no framework, no build tools. The store is one SQLite file
(`data/index/sllm.db`), and the embedding model is a 33M-parameter CPU model.

---

## 1. Discover files

`src/sllm/rag/ingest.py`

- Walks the target path with `os.walk`; prunes `rag.exclude_dirs` plus dotfiles.
- Keeps only files whose POSIX-relative path matches one of `rag.include`.
  Patterns are fnmatch-style; `**/*.py` also matches a root-level `app.py`.
- Skips empty files, files larger than `rag.max_file_kb`, and binary files
  (NUL byte in the first 8 KB).
- Builds the relative path once. That path is both citation metadata and part of
  the embedded text, so a question mentioning a filename ranks that file higher.

Default excludes cover `.git`, virtualenvs, `node_modules`, build outputs, and
the project's own `models/` and `data/index/` directories. Add language globs in
`config.yaml` when indexing something new.

## 2. Chunk

`src/sllm/rag/chunker.py`

Chunking is language-aware but dependency-free:

1. Pick a language from the file extension (`EXT_LANG`).
2. Split into logical blocks:
   - Markdown: before every heading level 1–4.
   - Code: before top-level `def` / `class` / `function` / `export` / `fn` /
     `struct` / `impl` / `const` declarations.
   - If no declarations exist, the whole file is one block.
3. Pack consecutive blocks into chunks up to `chunk.max_chars` (1400 by default).
4. Blocks that are themselves too large are split at blank lines near the
   character budget, falling back to hard line cuts.
5. Repeat the last `chunk.overlap_lines` lines at the start of the next chunk so
   a function signature or import block is not lost at a boundary.

Each chunk keeps its `path`, `start_line`, and `end_line`. Those ranges are what
the model is asked to cite, and they come from the original file, not from the
packed text.

Why not embeddings directly on whole files? A 2,000-line file produces a vector
that averages many unrelated functions. Small, coherent chunks retrieve better
and fit the context budget. Why not one function per chunk with no overlap?
Cross-boundary questions ("where is this called?") and long functions need the
overlap and the path metadata.

Tuning:

| Situation | Setting |
|---|---|
| Chunks cut functions in half | `max_chars: 1800–2200`, `overlap_lines: 12` |
| Many tiny, redundant results | lower `max_chars`, lower `overlap_lines` |
| Long Markdown guides lose context | raise `max_chars`; heading splits keep sections coherent |

## 3. Embed

`src/sllm/rag/embeddings.py`

- Model: `BAAI/bge-small-en-v1.5`, 384 dimensions, ~130 MB, CPU-fast.
- Embeddings are L2-normalized, so cosine similarity is a dot product.
- Documents are embedded as `"{relative_path}\n{chunk_text}"`.
- Queries get bge's retrieval prefix:
  `Represent this sentence for searching relevant passages: `.
- The model is loaded lazily and cached per process; the first ingest downloads
  it into the Hugging Face cache.

bge-small is a good fit for 8 GB RAM: it is far cheaper than bge-base/large or
bge-m3, and code retrieval is mostly lexical plus local context, which it handles
well. If you later upgrade RAM, `BAAI/bge-base-en-v1.5` (768-dim) is a drop-in
quality bump, but you must re-index with `--force`.

For a fully pretrained-free stack (the from-scratch track), set
`rag.embed_model: hashing:4096`. This uses signed feature hashing over words,
identifier parts, and punctuation: no model download, no neural network. It is
much more lexical — on the bundled sample, hit@3 stays at 100% but hit@1 falls
from 100% to 25%. Re-ingest into a fresh collection (or delete the store) when
switching between embedding types; vectors from different models are not
compatible.

## 4. Store

`src/sllm/rag/store.py`

```sql
chunks(id, collection, path, language, start_line, end_line, text, embedding BLOB, dim)
files(collection, path, mtime, size, file_hash, indexed_at)
meta(key, value)
```

- Collections are independent namespaces (`sample`, `myproject`, ...). A single
  chat session queries one collection.
- Incremental indexing: a file is skipped when `(mtime, size)` matches the
  `files` row. `--force` bypasses this; `--prune` deletes rows for files that no
  longer exist under the ingested root.
- Upserts are transactional per file; the old chunks for that path are replaced.
- Search loads a collection's matrix into memory, caches it by a revision
  counter, and multiplies by the query vector. For tens of thousands of chunks
  this is milliseconds on CPU and uses tens of MB.
- A dimension mismatch between the index and the configured embed model raises
  a clear error instead of returning garbage.

There is intentionally no ANN index. At 8 GB RAM and typical personal-repo
sizes (10k–50k chunks), brute-force numpy is simpler and fast enough. Swap in
FAISS or LanceDB if you reach hundreds of thousands of chunks.

## 5. Retrieve

`src/sllm/rag/retriever.py`

1. Embed the query and fetch a pool of `retrieve.pool` (30) candidates by cosine
   similarity.
2. Drop candidates below `retrieve.min_score` (0.25).
3. Re-rank with MMR:

   `score = λ · sim(query, doc) − (1 − λ) · max sim(doc, already_selected)`

   λ = 0.7 keeps relevance dominant while demoting near-duplicate chunks
   (common in code with repeated patterns). λ = 1 disables diversity.
4. Return `top_k` (6) hits.

MMR is worth the extra loop: without it, several overlapping chunks from the
same function crowd out other files. `/sources` and the `context:` line show the
scores that were used.

## 6. Build the prompt and answer

- The system prompt tells the model to use the excerpts, cite
  `[n] path (lines X-Y)`, and state when the context is insufficient.
- Context blocks are numbered and fenced. If they exceed
  `retrieve.max_context_chars` (6000), later blocks are truncated or dropped, so
  lower `top_k` rather than expecting the model to read past the budget.
- Only the user question and assistant answer enter conversation history. The
  retrieved context is not repeated on every turn, which saves context and
  avoids stale code being treated as current.
- History is trimmed to `ollama.history_max_chars` (6000 characters) by dropping
  the oldest turns.
- Generation uses Ollama with `temperature 0.2`, `num_ctx 4096`, `num_thread 6`.
  Streaming keeps the UI responsive on a 4-core CPU.

Note that `num_ctx` is the total window (system + context + history + answer).
6 chunks of 1400 chars is roughly 2,100 tokens plus prompt overhead, leaving
room for a few turns at 4096. If you see truncated answers, lower `top_k`,
lower `max_context_chars`, or raise `num_ctx` (and expect more RAM use).

## 7. Evaluate

`sllm eval --collection sample` reads `data/eval/qa.jsonl`:

```json
{"question": "How are tasks persisted to disk?", "files": ["tasklite/storage.py"]}
```

For each question it retrieves the top 10 chunks (no MMR), then computes:

- **hit@k** — fraction of questions where at least one expected file appears in
  the top k results. This is the metric that matters most for RAG: if the right
  file is not retrieved, the model cannot cite it.
- **MRR** — mean reciprocal rank of the first expected file. Rewards putting the
  right file first.

The command prints a table and lists misses with expected vs retrieved files.
`--generation` additionally asks the model every question and saves answers and
sources to `data/eval/answers.jsonl` for manual review.

Use a real held-out set (30–100 questions) for a new repo. Start from real
questions you asked while reading the code; avoid questions whose answer is in
the filename alone, which inflates scores.

## Add a repository

```powershell
.\scripts\sllm.ps1 ingest --path D:\work\my-api --collection my-api --prune
.\scripts\sllm.ps1 eval --qa data\eval\my_api_qa.jsonl --collection my-api
.\scripts\sllm.ps1 chat --collection my-api
```

Index only source and docs you are allowed to process. Do not index secrets,
`.env` files, customer data, or vendored code you do not need.

## Troubleshooting retrieval

| Symptom | Likely cause | Fix |
|---|---|---|
| hit@5 is high, hit@1 low | many similar files or chunks | lower `mmr_lambda`, raise `pool`, add path filters |
| All scores below threshold | query wording far from code vocabulary | lower `min_score` to 0.15–0.2, try a keyword-rich question |
| Right file retrieved, wrong lines | chunk boundary | raise `max_chars`/`overlap_lines`, re-index |
| New edits are missing | incremental index skipped file by mistake | `ingest --force` |
| Dimension mismatch error | changed `embed_model` | re-index all collections with `--force` |
| Answers cite stale code | index built before edits | re-run ingest after commits; add it to your workflow |

## Extension ideas

- **Hybrid retrieval**: add SQLite FTS5 BM25 scores and merge with dense results
  (reciprocal rank fusion). Code identifiers benefit from exact matching.
- **Reranker**: a small cross-encoder such as `BAAI/bge-reranker-base` on the top
  20 candidates; likely a few points of hit@1, at the cost of ~200 ms/query.
- **AST chunking**: tree-sitter per language, one node per function/class.
- **Git-aware indexing**: index only tracked files; add commit hash to metadata.
- **File summaries**: one LLM-generated summary per file, embedded separately,
  retrieved alongside chunks for "what does this module do" questions.
- **Metadata filters**: language, path prefix, or branch as a pre-filter.
