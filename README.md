# sLLM — a local small-LLM coding assistant

**Training for frontend completion without pretrained weights?** Start with the
[Latitude CPU runbook](docs/FRONTEND_SCRATCH.md) instead of the general quickstart.
It includes a local CPU benchmark, a tiny HTML overfit test, a pre-split byte-BPE
pipeline and a 5.85M-parameter training budget. Frontend evaluation and A2A
serving are proposed release steps, not claims of a trained assistant.

**One coding specialist at a time?** See the [swap runbook and cost comparison](docs/SPECIALISTS.md).
After the lean setup, `python -m sllm.swap demo --train` trains and runs two
independent 1.35M-parameter toy models in fresh CPU processes. Only the validated
JSON handoff crosses steps. This tests the one-model limit, **not coding ability**.
`bench`, `score` and `export` also work with your own scratch checkpoints. Optional
OpenVINO and A2A fixture dependencies are in [requirements-swap.txt](requirements-swap.txt).

A complete, self-contained project for running a coding assistant on **your**
laptop, with four working pipelines:

1. **RAG pipeline** — index your repositories and docs, retrieve relevant code,
   and answer questions with citations (`src/sllm/rag/`).
2. **Fine-tuning pipeline** — build a dataset, train a LoRA adapter on a
   pretrained small model, merge it, export GGUF, and register the result in
   Ollama (`src/sllm/finetune/`).
3. **From-scratch model pipeline** — train your own tokenizer and transformer
   from random weights, instruction-tune it with your own SFT loop, and run it
   without any external model server (`src/sllm/scratch/`).
4. **Evaluation pipeline** — measure retrieval quality (hit@k, MRR) and capture
   generated answers for review (`src/sllm/eval/`).

Two model tracks share the RAG, evaluation, and tooling layers:

| Track | Weights | Best for | Quality |
|---|---|---|---|
| **Own it** (`scratch`) | Trained here from random init | Learning, research, owning every line | Modest: 0.8–15M params, code-like text |
| **Baseline** (`ollama`) | Qwen2.5-Coder 1.5B (pretrained) | Daily coding Q&A and edits | Good for the hardware |

Everything runs locally. The scratch generator has **zero pretrained weights**;
with retrieval enabled, the default embedder is bge-small (set
`rag.embed_model: hashing:4096` for a fully pretrained-free stack). The baseline
track uses Ollama for quality.

---

## Your machine, measured

| Component | Detected | Notes |
|---|---|---|
| Laptop | Dell Latitude 3420 | Business ultrabook, serviceable RAM/SSD |
| CPU | Intel Core i5-1145G7, 4 cores / 8 threads | Tiger Lake, AVX2/AVX-512 |
| RAM | 8 GB (one 8 GB SODIMM, 2667 MHz) | ~3.5–4 GB free for models in practice |
| GPU | Intel Iris Xe (integrated) | Shares RAM, no CUDA → CPU inference |
| Storage | ~308 GB free on C:, ~237 GB free on D: | Plenty; project lives on D: |
| OS / Python | Windows, Python 3.11.9 | Git and WSL Ubuntu also available |

### What fits (and what does not)

| Model (Ollama tag) | Q4 size | Approx. speed* | Verdict |
|---|---|---|---|
| `qwen2.5-coder:0.5b` | ~0.4 GB | 25–40 tok/s | Fast, noticeably weaker; the only practical local **training** target |
| **`qwen2.5-coder:1.5b`** | **~1.1 GB** | **10–18 tok/s** | **Default.** Best quality that fits comfortably |
| `qwen2.5-coder:3b` | ~2 GB | 5–8 tok/s | Works with apps closed; slower and tighter on RAM |
| `deepseek-coder:1.3b` | ~1 GB | 8–15 tok/s | Older alternative, similar footprint |
| `qwen2.5-coder:7b` | ~4.7 GB | < 2 tok/s / swapping | Not recommended on 8 GB |
| Anything 13B+ | 8 GB+ | — | Does not fit |

\* Ballpark on this CPU at 4k context with Q4 quantization. The first reply is
slower because the model must load.

**Biggest upgrade:** a second 8 GB SODIMM (→ 16 GB, dual channel). The Latitude
3420 has two RAM slots and officially supports 32 GB. That makes 3B models
comfortable and improves tok/s. Next is any CUDA GPU, but that is not available
in this laptop, so the project is designed around CPU.

---

## Architecture

```text
          ┌──────────────────────────── D:\sLLM ────────────────────────────┐
          │                                                                  │
 repos ──►│ RAG: ingest ─► chunk ─► embed ─► SQLite ─► retrieve ─► prompt   │
          │                                         │                        │
          │                    ┌────────────────────┴──────────────┐         │
          │                    ▼                                   ▼         │
          │      Ollama (Qwen2.5-Coder 1.5B)          scratch GPT (own)      │
          │      pretrained quality baseline           tokenizer + weights   │
          │                    │                       trained from random   │
          │                    └────────────► answer ◄──────────┘            │
          │                                                                  │
 prompts ►│ LoRA: dataset ─► train ─► merge ─► GGUF ─► ollama create        │
 corpus ─►│ Scratch: prepare ─► pretrain ─► SFT ─► chat                     │
          │                                                                  │
          │ Eval: hit@k / MRR + saved answer samples                        │
          └──────────────────────────────────────────────────────────────────┘
```

By default, `sllm chat` and `sllm ask` run **your from-scratch model**: a
character-level GPT trained in this repo from random weights. The pretrained
**Qwen2.5-Coder** baseline via Ollama is opt-in with `--baseline`; it reasons
better, but it is not your model. RAG runs on
**sentence-transformers** (`BAAI/bge-small-en-v1.5`, 384-dim, ~130 MB)
with a small SQLite vector store, so there is no Chroma/FAISS build or server to
manage. If you want no pretrained components at all, set
`rag.embed_model: hashing:4096` for a dependency-free lexical retriever, at some
cost in retrieval quality. The scratch track replaces the generator entirely.

---

## Quickstart

From PowerShell in `D:\sLLM`:

```powershell
# 1. Create .venv and install deps. Ollama is optional (baseline only).
.\scripts\setup.ps1

# 2. Check hardware, deps, index.
.\scripts\sllm.ps1 doctor

# 3. Index the bundled sample repo.
.\scripts\sllm.ps1 ingest --path .\data\corpora\sample\tasklite --collection sample

# 4. Measure retrieval on the bundled questions.
.\scripts\sllm.ps1 eval --collection sample

# 5. Train your own model once: 12 MB of Python, ~90 min on this CPU.
.\scripts\sllm.ps1 scratch prepare --hf-dataset codeparrot/codeparrot-clean --max-mb 12
.\scripts\sllm.ps1 scratch train --profile small

# 6. Chat with your model (the default), with citations.
.\scripts\sllm.ps1 chat --collection sample

# While your model trains, the pretrained baseline is still available:
.\scripts\sllm.ps1 chat --baseline --collection sample
```

The from-scratch model is a 5M-parameter character-level GPT. A 12 MB corpus and
~90 minutes of CPU training teach it indentation and common code patterns; it
imitates code, it does not reason like Qwen. That is the honest ceiling at this
hardware scale. For a real knowledge assistant, use `--baseline`; for ownership,
train and chat with the scratch track. Details:
[`docs/SCRATCH_MODEL.md`](docs/SCRATCH_MODEL.md).

Inside chat:

```text
Own model (default)   /rag on|off  /temp 0.8  /topk 40  /max 300
                      /sources  /model <checkpoint>  /stats  /quit
Baseline (--baseline) /index <path>  /stats  /rag on|off  /k 8
                      /model <ollama-tag>  /sources  /clear  /quit
```

One-shot use:

```powershell
# Your model (default)
.\scripts\sllm.ps1 ask --collection sample "How does TaskLite persist tasks?"

# Pretrained Qwen baseline
.\scripts\sllm.ps1 ask --baseline --collection sample "How does TaskLite persist tasks?"
```

Index your own project (this repo, for example):

```powershell
.\scripts\sllm.ps1 ingest --path D:\path\to\repo --collection myproject --prune
.\scripts\sllm.ps1 chat --collection myproject
```

Re-ingesting is incremental: unchanged files are skipped based on mtime/size.
Use `--force` to re-embed everything (required if you change `embed_model`).

---

## Commands

| Command | What it does |
|---|---|
| `doctor` | Hardware fit, baseline, deps, index stats |
| `ingest --path P [--collection C] [--force] [--prune]` | Chunk, embed, index files |
| `chat [--collection C] [--baseline] [--checkpoint P] [--k N]` | Chat with your model (Qwen with `--baseline`) |
| `ask "question" [...] [--baseline]` | One-shot answer with sources |
| `stats` | Indexed collections and counts |
| `build-dataset --input f.jsonl [--seed] [--out DIR]` | Normalize data to chat JSONL |
| `train [--max-examples N] [...]` | LoRA fine-tune |
| `merge` | Merge adapter into base weights |
| `export-gguf --llama-cpp PATH [--register]` | GGUF conversion + Ollama import |
| `eval [--generation]` | Retrieval metrics and answer samples |
| `scratch prepare --path P [--hf-dataset D]` | Build character tokenizer + token bins |
| `scratch prepare-frontend --train-dir A --val-dir B` | Fit byte BPE on pre-split local frontend code; stream deduplicated bins to `data/scratch/frontend` |
| `scratch prepare-code --train-dir A --val-dir B --out C [--tokenizer T]` | Stage approved web, Python and SQL code with new or frozen byte BPE |
| `scratch train [--profile small] [--max-steps N]` | Pretrain from random weights; optionally `--init-from` your own base for a new training schedule |
| `scratch sft --base models\scratch-base.pt` | Own SFT loop on chat JSONL |
| `scratch chat [--model P] [--collection C]` | Chat with your own checkpoint |
| `scratch sample "prompt"` | One-shot completion |

Each subcommand accepts `--config <path>`; defaults live in `config.yaml`
(scratch training flags carry their own defaults).
The wrapper `scripts\sllm.ps1` runs `.venv\Scripts\python.exe -m sllm`. You can
also activate the venv and call `sllm ...` directly.

---

## RAG pipeline in one page

1. **Collect** — walks the target path, applies `rag.include` globs, skips
   `rag.exclude_dirs`, binary files, and files over `max_file_kb`.
2. **Chunk** — language-aware: splits at top-level definitions for code and at
   headings for Markdown, packs blocks up to `chunk.max_chars`, and repeats the
   last `overlap_lines` lines in the next chunk.
3. **Embed** — `BAAI/bge-small-en-v1.5`, normalized vectors. Each embedded text
   is prefixed with its relative path so filenames influence retrieval. Queries
   get bge's recommended retrieval instruction prefix.
4. **Store** — SQLite (`data/index/sllm.db`) with chunk text, line ranges,
   float32 embeddings, and a `files` table for incremental indexing. The matrix
   is cached in memory per collection and invalidated by a revision counter.
5. **Retrieve** — cosine similarity for a pool of 30 candidates, score threshold,
   then MMR (λ=0.7) to reduce near-duplicate chunks; returns top-k with paths and
   line ranges.
6. **Answer** — numbered context blocks are inserted into the prompt; the model
   is instructed to cite `[n] path (lines X-Y)` and to say when the context is
   insufficient. History is kept, minus the RAG context, and trimmed to a char
   budget.
7. **Evaluate** — `data/eval/qa.jsonl` lists questions and expected files;
   `sllm eval` reports hit@1/3/5/10 and MRR and prints misses.

Tuning guidance and internals: [`docs/RAG_PIPELINE.md`](docs/RAG_PIPELINE.md).

Typical knobs:

| Symptom | Change |
|---|---|
| Answers miss the right code | lower `min_score`, raise `pool`, raise `top_k` |
| Too much irrelevant context | raise `min_score` (0.3–0.4), lower `mmr_lambda` (more diversity) |
| Long files cut mid-function | raise `max_chars` to 1800–2200 and `overlap_lines` to 12 |
| Index build slow | ignore large generated dirs, lower `max_file_kb`, use faster SSD path |
| Citations wrong | check line ranges; re-index with `--force` after edits |

Embedding-model changes require a full re-index (`--force`) because dimensions
and vector spaces differ. The store detects and reports dimension mismatches.

---

## Fine-tuning pipeline in one page

```powershell
# 1. Assemble examples (chat, Alpaca, prompt/completion, or Q&A JSONL).
.\scripts\sllm.ps1 build-dataset --input data\datasets\my_pairs.jsonl --seed

# 2. Smoke-test the loop (fast, tiny).
.\scripts\sllm.ps1 train --max-examples 20 --epochs 1

# 3. Real CPU run: Qwen2.5-Coder-0.5B, LoRA, fp32.
.\scripts\sllm.ps1 train --epochs 2

# 4. Merge the adapter into the base model.
.\scripts\sllm.ps1 merge

# 5. Convert to GGUF and quantize, then register with Ollama.
.\scripts\sllm.ps1 export-gguf --llama-cpp C:\tools\llama.cpp --register

# 6. Chat with your LoRA-tuned baseline model.
.\scripts\sllm.ps1 chat --baseline --model sllm-coder
```

**Reality on this machine:** CPU LoRA is only practical for ≤1B models. A
200–500-example run on the 0.5B model takes hours, not minutes. The 1.5B model
needs a GPU. The same repo runs unchanged on a free Colab/Kaggle T4; the full
recipe is in [`docs/FINETUNE_PIPELINE.md`](docs/FINETUNE_PIPELINE.md).

What the pipeline does:

- **Normalize** four input formats, prepend a consistent system prompt, validate
  roles, dedupe by content hash, filter short answers, split train/val.
- **Tokenize** with the model's chat template and mask the prompt tokens so loss
  is computed only on the assistant answer.
- **Train** LoRA adapters (r=16, α=32) on attention + MLP projections; fp32 on
  CPU, fp16/bf16 on GPU; no 4-bit quantization (unreliable on Windows CPU).
- **Merge** with `peft`, save a standalone HF model, then convert to GGUF f16,
  quantize to Q4_K_M, and create an Ollama model via a generated Modelfile.

Use RAG for *knowledge* (your repos, API docs) and fine-tuning for *behavior*
(style, format, tool-call patterns). Fine-tuning does not reliably inject facts;
that is what the index is for.

---

## From-scratch track in one page

Own the tokenizer, weights, training loop, SFT loop, and inference:

```powershell
# 1. Build a corpus. Use your repos, or 10-50 MB of local code.
.\scripts\sllm.ps1 scratch prepare --path D:\work\my-api --max-mb 25

# 2. Pretrain from random weights (hours for a real corpus; minutes for a smoke test).
.\scripts\sllm.ps1 scratch train --profile small --epochs 1

# 3. Instruction-tune on the same chat JSONL used by the LoRA pipeline.
.\scripts\sllm.ps1 scratch sft --base models\scratch-base.pt --epochs 3

# 4. Run it.
.\scripts\sllm.ps1 scratch chat --model models\scratch-sft.pt
.\scripts\sllm.ps1 scratch sample "def add(a, b):"
```

What is owned:

- **Tokenizer** — default character vocabulary with EOT/UNK, or opt-in
  byte-level BPE trained locally from your code using `tokenizers`.
- **Model** — decoder-only GPT: learned positions, pre-norm blocks, fused QKV,
  causal scaled dot-product attention, GELU MLP, tied embeddings
  (`src/sllm/scratch/model.py`).
- **Pretraining** — random crops from `train.bin`, AdamW, warmup + cosine decay,
  gradient clipping, validation loss, checkpointing, resume, sampling.
- **SFT** — chat headers, prompt masking, an own PyTorch loop; no HF Trainer.
- **Inference** — temperature/top-k/top-p sampling, repetition penalty, optional
  RAG, interactive chat.

Model profiles (approximate, vocab ~128):

| Profile | Params | Feasible corpus | Expected result |
|---|---|---|---|
| `nano` | 0.8M | 1–10 MB | code-like fragments, fast experiments |
| `small` | 5M | 10–50 MB | indentation and common patterns |
| `medium` | 14M | 30–100 MB | better syntax, still weak reasoning |

This is a **learning and ownership track**, not a Qwen replacement. A 5M-char
corpus and hours of CPU training produce a model that imitates local code style;
it cannot reason like a 1.5B pretrained model. That is a property of scale, not a
bug in the pipeline. Details, timings, and the scaling ladder:
[`docs/SCRATCH_MODEL.md`](docs/SCRATCH_MODEL.md).

RAG is shared between tracks. On the scratch model the 256-character context is
the limit, so retrieval adds keywords more than grounded reasoning. **Your model
is the default** for `chat` and `ask`; use `--baseline` when answer quality
matters, and the scratch track when ownership and the full stack matter.

---

## Project layout

```text
D:\sLLM
├─ config.yaml                  # all knobs
├─ pyproject.toml               # package + deps (core / [scratch] / [train])
├─ scripts\setup.ps1            # venv, deps, Ollama, model pull
├─ scripts\sllm.ps1             # command wrapper
├─ src\sllm\
│  ├─ cli.py                    # subcommands
│  ├─ config.py                 # YAML + defaults + path resolution
│  ├─ doctor.py                 # environment check
│  ├─ rag\
│  │  ├─ chunker.py             # code/Markdown-aware chunking
│  │  ├─ embeddings.py          # cached SentenceTransformer + hashing fallback
│  │  ├─ ingest.py              # walk → chunk → embed → upsert
│  │  ├─ store.py               # SQLite + numpy cosine search
│  │  └─ retriever.py           # MMR, context, prompt assembly
│  ├─ chat\chat.py              # Ollama session, streaming, commands
│  ├─ scratch\
│  │  ├─ tokenizer.py           # character and byte-BPE tokenizers
│  │  ├─ data.py                # corpus walk, splits, token bins
│  │  ├─ frontend.py            # disk-backed frontend corpus preparation
│  │  ├─ model.py               # GPT + sampling + checkpointing
│  │  ├─ train.py               # pretraining loop
│  │  ├─ sft.py                 # instruction tuning (masked loss)
│  │  ├─ prompting.py           # shared chat format
│  │  ├─ output.py              # console-safe sample printing
│  │  ├─ chat.py                # own-model interactive chat
│  │  └─ generate.py            # one-shot completion
│  ├─ finetune\
│  │  ├─ build_dataset.py       # format normalization, dedupe, split
│  │  ├─ train_lora.py          # SFT loop (transformers + peft)
│  │  ├─ merge_lora.py          # adapter merge
│  │  └─ export_gguf.py         # llama.cpp convert/quantize + Ollama
│  └─ eval\evaluate.py          # hit@k, MRR, answer capture
├─ data\
│  ├─ corpora\sample\tasklite\  # demo repo for RAG
│  ├─ datasets\                 # seed + your JSONL + generated train/val
│  ├─ eval\qa.jsonl             # retrieval questions
│  ├─ scratch\                  # tokenizer, train.bin, val.bin (generated)
│  └─ index\sllm.db             # generated
├─ models\                      # adapters, merged model, GGUF, scratch checkpoints (generated)
├─ tests\test_scratch.py        # tokenizer/model/SFT/corpus smoke tests
└─ docs\
   ├─ RAG_PIPELINE.md
   ├─ FINETUNE_PIPELINE.md
   ├─ FRONTEND_SCRATCH.md
   └─ SCRATCH_MODEL.md
```

Generated datasets, indexes, and models are gitignored.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `Cannot reach Ollama` | Open the Ollama app or run `ollama serve`; check `ollama.host` |
| `model not found` | `ollama pull qwen2.5-coder:1.5b` (or your tag) |
| Extremely slow replies / disk thrash | Reduce `num_ctx` to 2048, close browser tabs, use 1.5B not 3B |
| First ingest hangs | It is downloading bge-small (~130 MB); check network/HF access |
| `Embedding dimension mismatch` | `ingest --force` with the current `embed_model` |
| Answers ignore the repo | check `sllm stats`, collection name, and `eval` hit rates |
| Training runs out of memory | 0.5B model, `--max-seq-len 256`, `--gradient-checkpointing`, batch 1 |
| Training is very slow | expected on CPU; use `--max-examples` for tests and Colab for real runs |
| `export-gguf` says convert script missing | pass a llama.cpp checkout; `llama-quantize` can come from release binaries |
| Ollama create fails | run it from `D:\sLLM\models`: `ollama create sllm-coder -f Modelfile.sllm-coder` |
| Quantized model quality is poor | train longer/better data; try `--quant q5_k_m`; evaluate before exporting |
| `scratch chat` says model not found | run `scratch prepare`, `scratch train`, then `scratch sft` (or pass `--model`) |
| `sllm chat` says own model not found | train with `scratch prepare` + `scratch train`, or add `--baseline` for Qwen |
| Baseline answers but own model babbles | expected until real training: 10–50 MB corpus, `small` profile, ~90 min CPU |
| `scratch sft` skips every example | the prompt is longer than the checkpoint block size; retrain with `--block-size 256` or larger |
| Scratch output is gibberish | expected after minutes of CPU training on a small corpus; see `docs/SCRATCH_MODEL.md` |

Set `SLLM_DEBUG=1` to see full Python tracebacks. `SLLM_HOME` overrides the
project root used for config-relative paths.

---

## Honest limitations and next steps

- An 8 GB, 4-core laptop is the floor for this workflow. 1.5B gives useful RAG
  answers and code edits, not 7B-level reasoning.
- CPU training is a learning exercise, not a fast iteration loop. Treat local
  runs as smoke tests; train real adapters on a free GPU.
- The chunker is heuristic. AST/tree-sitter chunking and a cross-encoder reranker
  are the best next quality improvements.
- Retrieval is dense-only. Hybrid BM25 + dense, or a small reranker, usually adds
  several points of hit@1 on code.
- `num_thread=6` leaves headroom for Windows on a 4C/8T chip. Measure `tok/s` and
  adjust; more threads is not always faster.
- A RAM upgrade to 16 GB is the best hardware investment for this project.
