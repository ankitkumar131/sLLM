# From-scratch model track

For a CPU-only **frontend** experiment with no pretrained components, follow
[the dedicated runbook](FRONTEND_SCRATCH.md). It covers `scratch prepare-frontend`,
a from-zero byte-BPE vocabulary, laptop calibration, training budgets, evaluation
and an A2A design. The examples and token rates below describe the default
**character** path, not BPE throughput.

For sequential specialists with a **single live model**, see [the swap runbook](SPECIALISTS.md). It shows how to fit or freeze one byte BPE with `scratch prepare-code`, start a new domain run with `scratch train --init-from` and measure fresh-process inference with `python -m sllm.swap`.

This track owns the model end to end:

- tokenizer trained on your corpus (character-level by default or byte BPE for frontend)
- transformer implementation (attention, blocks, loss, sampling) in
  `src/sllm/scratch/model.py`
- pretraining loop and optimizer schedule
- supervised fine-tuning loop with prompt masking
- inference, chat, and optional RAG retrieval
- checkpoints that are plain PyTorch files, portable and inspectable

No pretrained weights, no Hugging Face model classes, no Ollama. PyTorch is used
as the tensor/autograd substrate, which is the normal meaning of "from scratch"
outside a teaching exercise that also reimplements automatic differentiation.

`sllm chat` and `sllm ask` run this model by default. The pretrained Qwen
baseline is still one flag away (`--baseline`) for comparison and for answers
that need real reasoning.

The generator is entirely owned. Retrieval is shared with the Ollama track and
uses bge-small by default; for a fully pretrained-free stack, set
`rag.embed_model: hashing:4096` and re-ingest with `--force`. The hashing
embedder is lexical (not neural), so expect lower retrieval quality — measured
on the bundled sample, hit@3 stays at 100% while hit@1 drops from 100% to 25%.

## What is realistic on this laptop

Scaling laws are unforgiving. A model's quality depends mostly on parameters and
training tokens. On an 8 GB CPU laptop:

| Profile | Params | Layers/dim | Approx. speed* | Expected quality |
|---|---|---|---|---|
| `nano` | ~0.8M | 4 / 128 | 3,000–6,000 tok/s | Character statistics, keywords, short code fragments |
| `small` (default) | ~5M | 6 / 256 | 1,000–3,000 tok/s | Indentation, common tokens, plausible function shapes |
| `medium` | ~14M | 8 / 384 | 300–900 tok/s | Better syntax, still unreliable reasoning |

\* Measured ballpark on the i5-1145G7 with 4–6 threads, fp32, block 256. Longer
sequences and more layers reduce throughput.

For comparison, a 1.5B model is ~300× larger than `small`. Training it from
random weights on this CPU would take months and still needs billions of tokens.
The point of this track is a complete, owned pipeline and a model that reflects
your corpus — not a replacement for Qwen. Use `--baseline` for Qwen quality, and
this track to learn, experiment, and own every file.

A useful target for `small`: 10–50 MB of code (~10–50M characters). At the
measured ~2.2k tokens/s, 12 MB is ~90 minutes per epoch; 30 MB is ~4 hours. That
is enough to produce code-like text and local patterns, not to answer arbitrary
programming questions.

## Pipeline

```text
corpus dirs / HF stream
        │
        ▼
 prepare ──► char tokenizer + train.bin / val.bin + meta.json
        │
        ▼
 train ────► models/scratch-base.pt (+ -best, -latest, log)
        │
        ▼
 sft ──────► models/scratch-sft.pt   (instruction format, masked loss)
        │
        ▼
 chat/sample ──► own inference (optional RAG from the shared index)
```

## 1. Build a corpus

The bundled sample is ~7k characters — enough to verify plumbing, not to learn
code. Point at real text:

```powershell
# Your own repositories (repeat --path for several roots)
.\scripts\sllm.ps1 scratch prepare --path D:\work\my-api --path D:\work\my-lib

# Python standard library as a local code corpus (~30 MB, Windows path)
.\scripts\sllm.ps1 scratch prepare `
  --path "$env:LOCALAPPDATA\Programs\Python\Python311\Lib" `
  --max-mb 30 --out data\scratch
```

Optional Hugging Face streaming (no full download). Check the dataset license
and content; many code datasets are filtered subsets of public repositories:

```powershell
.\scripts\sllm.ps1 scratch prepare `
  --hf-dataset codeparrot/codeparrot-clean --hf-split train `
  --hf-field content --max-mb 30
```

`prepare`:

- walks local roots or streams HF rows, filters local files by extension, skips
  binaries and huge files, buffers the selected texts up to `--max-mb` of UTF-8 input,
- holds out `--val-fraction` of files for validation,
- builds a sorted character vocabulary from the training split plus two special
  tokens (`<|endoftext|>`, `<|unk|>`),
- writes `train.bin`, `val.bin` (uint16 token arrays), `tokenizer.json`, and
  `meta.json` to `data/scratch`.

Character tokenization is deliberate. It needs no tokenizer library, handles any
identifier or punctuation, and gives a tiny model a small embedding table. The
cost is longer sequences: a 256-token block is ~256 characters, not ~1,000
characters like a BPE model. For a laptop-scale model, that trade is favorable.

Do not include secrets, customer code, or license-incompatible sources. The
model memorizes corpus text more readily than a large pretrained model.

## 2. Pretrain

```powershell
# Smoke test: a few steps on the bundled sample, ~1 minute.
.\scripts\sllm.ps1 scratch prepare --path .\data\corpora\sample\tasklite
.\scripts\sllm.ps1 scratch train --profile nano --block-size 128 --max-steps 20

# Real run on 10-50 MB, default small profile.
.\scripts\sllm.ps1 scratch train --data-dir data\scratch --epochs 1
```

Defaults: 6 layers, 4 heads, 256-dim, block 256, batch 8 × grad-accum 2 (4,096
tokens per optimizer step), AdamW lr 3e-4 with cosine decay and warmup, dropout
0.1, grad clip 1.0. Checkpoints and evaluation use the held-out split.

Key flags:

| Flag | Meaning |
|---|---|
| `--profile nano/small/medium` | Architecture preset |
| `--n-layer/--n-head/--n-embd` | Manual overrides; `n_embd` must divide by `n_head` |
| `--block-size` | Context length in characters; 128–256 is the CPU sweet spot |
| `--batch-size`, `--grad-accum` | Tokens/step = batch × accum × block |
| `--epochs`, `--max-steps` | Total optimizer steps |
| `--resume` | Continue from `*-latest.pt` |
| `--sample-every` | Print a sample during training |
| `--threads` | PyTorch CPU threads; 4–6 on this 4C/8T chip |

Watch the printed loss. Character-level cross-entropy starts near `ln(vocab)`
(~4.4 for an 80-char vocab) and should fall steadily. Lower validation loss is
the objective; samples are the qualitative check. Expect long plateaus and
overfitting if the corpus is repetitive.

Outputs:

- `models/scratch-base.pt` — final checkpoint with model config and tokenizer
- `models/scratch-base-best.pt` — best validation loss
- `models/scratch-base-latest.pt` — rolling checkpoint for `--resume`
- `models/scratch-base.log.jsonl` — loss/lr/tokens per evaluation

Time estimates for 10M characters:

| Profile | Throughput | 1 epoch |
|---|---|---|
| nano | ~4,000 tok/s | ~40 min |
| small | ~2,000 tok/s | ~1.5 h |
| medium | ~600 tok/s | ~5 h |

These are rough; measure your own step logs. Training longer on more data helps
until validation loss stops improving. For a first serious run, 1–2 epochs on
20–50 MB with `small` is a good use of a night; start with `nano` to validate the
whole pipeline.

## 3. Instruction-tune (own SFT loop)

The pretrained model continues from the same pretrained checkpoint and trains on
chat JSONL. The format is the same one `build-dataset` produces:

```powershell
.\scripts\sllm.ps1 build-dataset --seed --out data\datasets
.\scripts\sllm.ps1 scratch sft --base models\scratch-base.pt --epochs 3
```

Prompt encoding uses visible headers:

```text
### System
You are sLLM...

### User
Write a function that ...

### Assistant
<answer><|endoftext|>
```

Only assistant content and the end token contribute to the loss; headers and
user text are masked with `-100`. This is the same idea as the HF LoRA pipeline,
implemented directly. Both training and evaluation shift the masked targets one
token ahead of the inputs. `--max-len` is capped by the checkpoint's block size.
Examples longer than that keep the assistant answer and trim the prompt from the
left, which matches how chat trims over-long prompts at inference.

Ten seed examples will overfit immediately. For a char-level model, use hundreds
of short, consistent examples. Expect format compliance, not reliable reasoning.
The sample generation printed after SFT is the quick sanity check.

## 4. Run it

```powershell
# One-shot completion
.\scripts\sllm.ps1 scratch sample --model models\scratch-sft.pt "def add(a, b):"

# Interactive
.\scripts\sllm.ps1 scratch chat --model models\scratch-sft.pt

# With RAG (uses the same index as the Ollama path)
.\scripts\sllm.ps1 ingest --path .\data\corpora\sample\tasklite --collection sample
.\scripts\sllm.ps1 scratch chat --collection sample
```

Chat commands: `/rag on|off`, `/temp`, `/topk`, `/max`, `/sources`, `/model`,
`/stats`, `/quit`.

The context window is 256 characters by default, so retrieved context is heavily
truncated. RAG with a scratch model is a pipeline demonstration, not a strong
grounding mechanism. Increase `--block-size` during training if you want longer
prompts, at higher training cost.

## 5. Evaluate

Validation loss is the objective metric. For a qualitative check, generate the
same 20 prompts before and after SFT and score:

- valid indentation and Python syntax fragments
- repetitive loops
- use of identifiers from the corpus
- response to the requested topic
- refusal when the prompt is outside the corpus

Retrieval evaluation is independent of the generator:

```powershell
.\scripts\sllm.ps1 eval --collection sample
```

This tells you whether RAG supplies the right context. A weak generator can
still fail to use it.

The plain-python smoke suite covers tokenization, forward/backward, checkpoint
roundtrip, SFT masking, and corpus preparation:

```powershell
.\.venv\Scripts\python.exe tests\test_scratch.py
```

## Why not train bigger here?

| Target | Data | Compute | Feasible on 8 GB CPU? |
|---|---|---|---|
| 5M params | 10–50M chars | hours | Yes |
| 50M params | 0.5–2B tokens | days–weeks | Painful; 16 GB helps |
| 500M params | 10B+ tokens | GPU-weeks | No |
| 1.5B params | 30B+ tokens | GPU-months/years | No |

Memory during training is roughly `params × 16 bytes` for fp32 weights,
gradients, and AdamW states, plus activations. A 14M model is ~250 MB of state;
a 1.5B model is ~24 GB before activations. This is why the default is small.

## Scaling ladder for later

1. Upgrade RAM to 16–32 GB; train `medium` at block 384.
2. Move `train`/`sft` to a CUDA machine (the code selects CUDA automatically);
   add bf16 autocast and a 50–100M model.
3. Measure the optional byte-BPE tokenizer on your domain. Start a new run if
   changing vocabularies; token IDs from different tokenizers aren't compatible.
4. Use a larger reviewed corpus with near-duplicate and license filtering.
5. Add evaluation beyond loss: syntax validity, unit tests for generated
   functions, retrieval-grounded QA.

The current model is intentionally simple and readable. That is the point: every
line that determines its behavior is in this repo.
