# A frontend model from random weights on a Latitude 3420

**Build a short code completer, not an autonomous React engineer.** On a four-core i5-1145G7 with 3.5–4 GB free, you can own the tokenizer, model, training run and data. You cannot reasonably train a reliable general HTML/CSS/JS/TS/React generator, editor **and** reviewer from zero. More disk, quantizing the final weights or wrapping the model in an agent protocol will not fix that.

Start with one measurable skill: given a short prefix in one design system, suggest the next **8–64 tokens** of markup, a CSS rule or a TSX prop list. Have the caller supply the relevant snippet, not an entire file. A template lookup might be better. If so, ship the lookup, not an unproven model.

**Status in this checkout:** Phase 0, CPU calibration, local byte-BPE preparation, pretraining, sampling and optional supervised training on *your own* checkpoint are runnable. The larger runs, near-duplicate audit, frontend task suite, fill-in-the-middle (FIM) training and A2A service below are a plan, not trained weights, benchmark scores or a running endpoint. No Ollama, pretrained generator, learned embedder, teacher model or external model download is needed.

For the **one-model-at-a-time** variant, see [the specialist runbook](SPECIALISTS.md). It adds a two-worker isolation demo, paired prefix scoring, branching from your own scratch checkpoint, measured OpenVINO deployment trials and a restricted A2A fixture. The fixture doesn't serve general frontend completions.

## 1. The limits are different for training and inference

### Training budget

I would spend **one night** testing the idea and cap any one serious run at **seven days of wall time**. The table assumes plugged-in CPU training in FP32, no paging, one process, and 24-hour days. The times include a 20% planning allowance for validation, saves and some slowdown, **not** data acquisition or human review. They are estimates for the Latitude, not measurements on it.

| Experiment | Target tokens processed | Estimated sustained train tokens/s | Elapsed incl. allowance |
|---|---:|---:|---:|
| 0 · 1.81M, repetitive HTML, 128 context | 204,800 **characters** | 2,500–6,000 | 41–98 s plus startup |
| 1 · **5.85M**, 256 context, 4,096 byte-BPE vocabulary | 20.48M | 1,000–2,500 | **2.7–6.8 h** |
| 2 · same 5.85M architecture, more data | 102.4M | 1,000–2,500 | **13.7–34.1 h** |
| 2 · 15.87M stretch, 256 context, same BPE | 153.6M | 300–900 | **2.4–7.1 days** |
| Cost check only: same 15.87M at ~20 tokens/parameter | 317M | 300–900 | 4.9–14.7 days |

**Practical upper end: ~10–16M parameters**, not a physical maximum. The 153.6M-token run needs at least **305 tokens/s** to finish in a week. At eight hours per day that run takes about **7–21 nights**. If you require ~20 tokens/parameter it needs ~630 tokens/s to finish in a continuous week. That ratio is a rough budgeting comparison from much larger models, not a law or a guarantee for tiny code models. A 34M model might fit in RAM, but at an estimated 150–450 tokens/s, ~675M tokens means **21–63 continuous days**. I would not buy that experiment with this CPU.

Where the ranges come from: a rough training cost per target token is `6 × dense parameters + 12 × layers × context × width` FLOPs (full attention estimate, omitting small operations). Here the tied vocabulary matrix is used for the output projection; exclude the position table. This gives ~39M FLOPs/token for `small`, ~104M for `medium`. I am budgeting roughly 30–100 effective GFLOP/s, **not** assuming peak AVX-512 throughput. Power limits, memory channels, kernel dispatch, dropout, Windows background activity and cooling can move the result outside these ranges. Measure before buying a week of wall time.

For perspective only: 500M parameters with ordinary FP32 AdamW would take **8 GB just for training state**. At 10B tokens even `6ND` alone is ~3 × 10¹⁹ FLOPs, ~9.5 years at 100 GFLOP/s. Broad coding ability is a different, accelerator-scale research project: rented or otherwise external compute, much more licensed data and repeated evaluations. This is a rejection of that local run, not a recommendation or a promised quality threshold.

### Inference budget

Define usable as ≥5 generated tokens/s with one warm request. Never compare parallel *training* tokens/s with autoregressive *generation* tokens/s.

| Backend and conditions | Planning range, not measurements |
|---|---|
| This repo, FP32, 5.85M, batch 1, 192 input + 64 output | ~15–50 generated tokens/s, roughly 1.3–4.3 s for 64 |
| Same, 15.87M | ~6–20 tokens/s, roughly 3–11 s for 64 |
| Hypothetical supported 1–2B **inference-only** model, optimized native Q4, KV cache, short context | ~6–13 tokens/s around 1B; ~4–9 around 2B. Near 2B is marginal for a 5 tokens/s floor. |

The existing [`generate`](../src/sllm/scratch/model.py) recomputes the whole prefix every token. With this backend, plan around **15–30M** as the upper interactive range at this prompt length and measure; do not assume llama.cpp speeds. With a native cached engine, budget **~1–2B Q4** for interactive inference, not training. As a sanity bound, 2B × ~0.65 bytes/weight including quantization metadata ≈ 1.3 GB read per token. Assuming 10–15 GB/s sustained, even the bandwidth ceiling is ~8–12 tokens/s before compute and runtime costs. Keep room for cache, scratch space and the server. A ~3B Q4 file may fit, but ~3–6 tokens/s and less headroom make it a poor target. **None of those large weights are supplied or needed here.**

There is no defensible parameter count at which useful frontend work is assured. A **5.85M–15.87M** model may learn local conventions, matching tags, common declarations and repeated prop patterns. It may also mostly memorize. Multi-file reasoning, new framework APIs, requirements-to-app generation and trustworthy reviews are out of scope.

## 2. What to own

| Layer | Yours | Reuse without borrowing learning |
|---|---|---|
| Tokenizer | Alphabet/normalization policy, corpus, merges, special IDs, saved vocabulary and round-trip tests | Repo character tokenizer for the smoke test; Rust `tokenizers` byte-BPE trainer for real code. No `from_pretrained`. |
| Architecture | [`GPTConfig`, attention, residual blocks, MLP, positions, tied head](../src/sllm/scratch/model.py), initialization and experiments | Known Transformer ideas; PyTorch tensors, autograd, CPU BLAS and scaled dot-product attention. Custom implementation need not mean inventing new math. |
| Data | Permission ledger, exclusions, repository-family splits, dedupe, packing, holdouts | Python, SQLite, SHA-256 and NumPy memory maps. No hosted dataset required. |
| Pretraining | Random initialization, shifted next-token targets, batching, LR schedule, validation and checkpoints | `torch.optim.AdamW`, not external model weights or a pretrained framework class. |
| Instructions / edits | Optional examples that you write or derive deterministically from permitted **training** code, assistant-only next-token loss on **your** base | [`scratch sft`](../src/sllm/scratch/sft.py) and a fixed template. No LoRA on someone else's model. Skip this entirely for raw prefix completion. |
| Evaluation / serving | Private tasks and expected behavior, baselines, release gates, prompt format, routing | Parsers, type checkers, test runners, HTTP and A2A protocol libraries. They do not supply knowledge to the weights. |

Do not run the general README's `setup.ps1`, `ingest`, `build-dataset --seed`, top-level `train`, `export-gguf` or `chat` defaults for this experiment. They include other tracks, optional pretrained components or mismatched data. Use `scratch sample` for plain prefixes. A chat prompt costs context and is not how an untuned base model was trained.

## 3. Exact architecture and RAM budget

Keep the implementation in this repo. The recommended model is `--profile small --block-size 256` with exactly 4,096 learned vocabulary entries **including** the byte alphabet and control IDs. A tiny fit sample may yield fewer entries; check `meta.json`.

| Choice | Reason |
|---|---|
| Causal decoder, 6 blocks, width 256, 4 heads × 64, fused QKV | Small, aligned dense matrices. No encoder or second model. |
| Full causal multi-head attention, 256 tokens, learned absolute positions | Already implemented. At 256 tokens, a short window would throw away useful context. Sliding-window attention, GQA and RoPE are not prerequisites. Do not extend a learned position table at serving time. |
| Pre-LayerNorm, final LayerNorm, residuals, biased linear layers, GELU MLP 256 → 1,024 → 256, dropout 0.1 | Straightforward FP32 optimization; no dependence on GPU-specific kernels. |
| Byte-level BPE, no case folding or whitespace normalization, tied embedding/output projection | Encodes unseen UTF-8 identifiers without UNK. Tying saves 1,048,576 parameters. Doubling the vocabulary adds another ~1.05M weights and doubles the logit tensor. |
| Microbatch 4 × 256, accumulate 2; AdamW 3e-4, β=(0.9, 0.95), decay 0.1, clip 1.0, warmup then cosine to 10% | 2,048 targets/update. Accumulation avoids storing eight sequences' activations simultaneously. Use 2 × 4 or 1 × 8 if memory is tight. |

For this *specific* GPT with biases and weight tying, `P = L(12d² + 13d) + d(V + T + 2)`. It gives **5,853,184** parameters, or **15,867,648** for `medium` (8 blocks, width 384, 6 heads × 64, MLP 1,536, same V and T).

| Allocation | 5.85M | 15.87M |
|---|---:|---:|
| FP32 weights alone, `4P` | 22.3 MiB | 60.5 MiB |
| Weights + gradients + two FP32 Adam moments, `16P` | 89.3 MiB | 242.1 MiB |
| Resumable checkpoint, ~`12P` before metadata | 67 MiB | 182 MiB |
| Hypothetical batch-1 FP32 KV cache, `2LTd × 4` at 256 | 3 MiB | 6 MiB |

These are **not peak process memory**. For the small microbatch, one logit tensor is 16 MiB and a materialized attention-score tensor is 4 MiB **per layer**, before backward, saved activations, workspace, allocator, Python, PyTorch and resident file pages. Doubling T quadruples the attention-score term. Plan on **~1–2 GiB** process memory for the small run initially, measure peak, target **under 2.5 GiB** and stop on sustained paging or ~3 GiB. Close browsers and WSL if using native Windows. Don't train, tokenize, serve and run Node tests at once. Iris Xe shares system memory; assume no speedup from it, FP16, BF16, IPEX or OpenVINO.

## 4. Runbook — native Windows PowerShell, Python 3.11

### Setup and calibration

From the repository root. The lean install uses `src` directly and does not install RAG/LoRA dependencies. The versions below describe a reproducible CPU experiment, not a requirement to replace an existing working environment.

```powershell
py -3.11 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install torch==2.6.0 numpy==2.2.6 tokenizers==0.22.2 PyYAML rich psutil
$env:PYTHONPATH = (Resolve-Path .\src).Path
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
$env:RAYON_NUM_THREADS = '1'
& $py tests\test_scratch.py
& $py tests\test_frontend.py
& $py scripts\bench_scratch_cpu.py --profile small --threads 4 --steps 20
& $py scripts\bench_scratch_cpu.py --profile small --threads 4 --steps 300 --target-tokens 102400000
& $py scripts\bench_scratch_cpu.py --profile small --threads 4 --decode-only
```

Repeat the short test with 2 and 6 threads; run the long test with the winner until rates stabilize, ideally ≥10 minutes. The [benchmark](../scripts/bench_scratch_cpu.py) uses synthetic IDs, the actual `train_step` including backward, clipping and AdamW, three warm-ups, then fixed-length greedy decoding. No writes or model downloads. Use the slower sustained rate, not turbo boost. Peak working set is process-wide; `--decode-only` starts fresh. Add real corpus, checkpoint I/O and server overhead separately.

```text
session tokens = updates this session × microbatch × accumulation × context
planned hours  = 1.2 × target tokens / sustained training tokens per second / 3600
```

For example, if you get only 600 tokens/s, the 102.4M run costs **57 hours**, not one night. Real long-run throughput is in `models/*.log.jsonl`; don't add the same overhead twice to an already end-to-end rate.

**Sanity evidence, not Latitude measurements:** in a Linux sandbox with two virtual Xeon CPUs, PyTorch 2.6 on CPU, `small` (20 timed updates) ran at 3,031 train tokens/s, 37.9 decode tokens/s and 1,077 MiB process peak. `medium` (8 timed updates, batch 2) gave 1,337 / 19.5 and 1,232 MiB. Short synthetic trials check the script and arithmetic, not laptop thermals or quality.

### Phase 0 — prove learning and save/reload, not generalization

```powershell
New-Item -ItemType Directory -Force data\scratch\toy-src | Out-Null
1..400 | ForEach-Object { "<button class='primary' type='button'>Save $_</button>" } |
    Set-Content -Encoding utf8 data\scratch\toy-src\buttons.html
& $py -m sllm scratch prepare --path data\scratch\toy-src --extensions .html --out data\scratch\toy
& $py -m sllm scratch train --data-dir data\scratch\toy --out models\toy.pt `
    --profile nano --n-embd 192 --block-size 128 --batch-size 4 --grad-accum 2 `
    --max-steps 200 --eval-interval 100 --eval-iters 4 --log-interval 50 --threads 4 --device cpu
& $py -m sllm scratch sample --model models\toy.pt --temperature 0 --max-new-tokens 48 '<button class='
```

Expect a tokenizer, two bins, a log and checkpoints in a few minutes after installation. This is deliberately one repeated template, with a leaky character split. In the sandbox the 1,811,328-parameter run reproduced `class='primary' type='button'>Save 1</button>`. That proves it can overfit and reload, **not** that it can generate new UI. Do not carry this model or tokenizer forward.

### Phase 1 — fit real BPE, pretrain from fresh weights

Stage the two approved trees described in section 5 first. Review the actual token counts before training. Budget minutes to tens of minutes for processing a few hundred MB on SSD, potentially much longer for many little files. Rights review and curation can take days.

```powershell
& $py -m sllm scratch prepare-frontend --train-dir D:\web-approved\train `
    --val-dir D:\web-approved\val --out data\scratch\web-v1 --vocab-size 4096
Get-Content data\scratch\web-v1\meta.json
& $py -m sllm scratch train --data-dir data\scratch\web-v1 --out models\web-pilot.pt `
    --profile small --block-size 256 --batch-size 4 --grad-accum 2 --max-steps 10000 `
    --lr 0.0003 --warmup 300 --eval-interval 500 --eval-iters 10 --save-interval 500 `
    --threads 4 --device cpu
& $py -m sllm scratch sample --model models\web-pilot-best.pt --temperature 0 `
    --max-new-tokens 32 'export function Button('
```

Start with **10–30M deduplicated training BPE tokens**. Both bins need >256 tokens. Random crops are sampled **with replacement**; 20.48M targets is a compute budget, not a guarantee of one complete pass or 20.48M distinct tokens. Initial uniform loss is near `ln(4096) = 8.32` nats. Compare validation loss **and** the same held-out tasks against a cheap baseline before spending more.

### Phase 2 — scale evidence before parameters

* With ~50–100M deduplicated training tokens, rerun the small configuration from scratch with `--max-steps 50000 --warmup 1000 --out models\web-full.pt` (replace the pilot flags). A completed pilot has already decayed its LR. Alternatively plan 50,000 total updates from the start and stop early at a failing gate. Do not count two separately initialized runs as one.
* To resume an interrupted run, repeat its **same** command, data, batch settings and **total** step target, adding e.g. `--resume models\web-full-latest.pt`. Keep the tokenizer frozen. Do not silently replace the corpus or vocabulary mid-run. Keep the best checkpoint by validation loss, then select by **development** task performance.
* Consider `medium` only if more data and small-model task gains justify it. First time `& $py scripts\bench_scratch_cpu.py --profile medium --batch-size 2 --threads 4 --steps 50`. The 153.6M budget is `--profile medium --batch-size 2 --grad-accum 4 --max-steps 75000` with a new output path and new random weights. Stop if validation worsens or development scores plateau over several checks.
* Only for constrained instructions: write ~1,000–5,000 short, verified pairs using the same prompt format at train and serve time. One or two passes at ≤256 positions/example means ≤2.56M positions; allow roughly **10–60 min** for small-model SFT, depending on padding, batch size and evaluation. This can teach format, not reasoning. Use separate project-family validation pairs and prefilter overlong examples rather than losing their requirements to truncation. No generic seed prompts.

```powershell
# Optional. Both JSONL files are yours, not supplied data.
& $py -m sllm scratch sft --base models\web-full-best.pt --train-file D:\pairs\train.jsonl `
    --val-file D:\pairs\val.jsonl --out models\web-sft.pt --epochs 1 --lr 0.00005 `
    --batch-size 4 --grad-accum 1 --max-len 256 --threads 4 --device cpu
```

One line per example, e.g. `{"messages":[{"role":"system","content":"Return only JSX."},{"role":"user","content":"Submit button labelled Pay"},{"role":"assistant","content":"<button type=\"submit\">Pay</button>"}]}`. `scratch sft` uses `### System`, `### User`, `### Assistant` headers. The stock interactive chat uses a Python-oriented system prompt; an adapter must use **your training prompt**, not that default. For whitespace-sensitive continuation, prefer raw pretraining over chat SFT, which strips outer whitespace.

If you previously ran the old `scratch sft` loop in this repository, **do not trust its loss**: it scored the visible token instead of the next one. This checkout shifts both training and validation targets. Redo that SFT stage from your own base; pretraining already used shifted targets.

### Phase 3 — inference and interoperability

First benchmark a single loaded FP32 model. Budget seconds for loading, minutes for latency trials and **tens of minutes to a few hours per variant** for the evaluation below. Building the validators and adapter is engineering work (days, not inference time). Quantize only if the end-to-end result is better. Section 7 is a design, not a CLI command that already starts a server.

## 5. Corpus strategy on 8 GB

1. **Permission first.** Best: work you own, code explicitly licensed to you for this use, and fixtures you authored. Avoid employer/client code without permission. Candidates for per-file review include [Preact](https://github.com/preactjs/preact/blob/main/LICENSE), [Radix Primitives](https://github.com/radix-ui/primitives/blob/main/LICENSE), [Bootstrap](https://github.com/twbs/bootstrap/blob/main/LICENSE) and [React Router](https://github.com/remix-run/react-router/blob/main/LICENSE.md). Their top-level MIT notices are leads, not blanket rights for copied examples, docs, dependencies, assets or every subdirectory. Pin revisions, inspect local exceptions, preserve required copyright/license/NOTICE files and assess training, redistribution and output obligations. Public, on npm or in a dataset does not mean cleared. Exclude unknown rights or obtain permission. No automated tool here grants legal clearance.
2. **Stage only approved source.** Maintain a ledger outside the token stream: project/fork family, URL, commit, relative path, raw hash, license/SPDX, notice path, permission basis, opt-outs, split. Remove secrets, personal data, customer identifiers, generated artifacts, fixtures copied from dependencies and long repetitive bundles. Review near-verbatim outputs before release. A few hundred MB of clean text are more useful than downloading a multi-TB code dump.
3. **Split before fitting.** Group forks, versions and repeated templates together. For example, compute 5-token shingles per file, 64-value MinHash sketches and SQLite-backed LSH buckets; verify near matches (e.g. Jaccard ≥0.85) and keep whole families together. This near-duplicate step is a recommended external audit, not in the command. Hold out roughly 90/5/5 by family under `D:\web-approved\{train,val,test}\<repo>\...`. Keep `test` out of both input trees and check it for overlap separately. Don't put variants of a benchmark template in training. Start with a tracked mix such as 40% TSX/JSX, 25% TS/JS, 20% CSS/SCSS, 15% HTML by actual tokens; cap dominant repositories. Narrow the mix if one skill wins.
4. **What `prepare-frontend` actually does.** The [local path](../src/sllm/scratch/frontend.py) walks files, excludes common dependency/build trees, minified names, binary or invalid UTF-8, files >128 KiB and lines >2,048 characters. It removes a BOM, converts line endings to LF and preserves remaining whitespace. A temporary SQLite file under the output directory holds normalized documents keyed by SHA-256. Exact duplicate files are removed across splits, validation taking priority. The BPE fit uses at most **4 MiB of training text** in digest order, not an unbounded frequency table over the entire corpus. It seeds all 256 bytes and learns merges; version the actual `tokenizer.json`. Check JSX, whitespace, Marathi, emoji and punctuation round-trips. The general `scratch prepare` path buffers its input and is for the tiny character experiment here.
5. **Pack and measure.** One document at a time → IDs + one EOT → flat `uint16` files; `manifest.jsonl` records split, normalized digest, relative path, offset and length in tokens. `meta.json` records bytes and token counts. The trainer memory-maps `train.bin` and `val.bin` and converts only sampled windows to int64. 100M IDs = **200 MB** on disk. `train_bytes/train_tokens` gives your bytes/token; at 2–4 that would be 200–400 MB of original text for 100M tokens, not 100 MB. Allow a few GB of D: workspace for sources, staging and checkpoints. One bin per split is enough here. For much larger collections, prefilter to disk shards (e.g. 32 MiB), fit one shared vocabulary, then concatenate aligned ID shards per split on disk; the current trainer reads a single bin per split. Never build a corpus-sized Python list of IDs.

## 6. Evaluation and a ship decision

`sllm eval` measures **retrieval**, not this generator. Build a small, versioned **development** suite plus a sealed test set, independent of tokenizer fitting and SFT. For the first 100 development cases use 20 per row. A case stores `id, family, language, prefix, suffix, maxNewTokens, fixture, assertions`. The base model sees **only the prefix**. Supply constraints in that prefix (e.g. a comment) or test them only after instruction training. For completion, score the reconstructed file, not the raw fragment.

| Slice | Example and objective checks |
|---|---|
| HTML | Complete a form control. `html-validate` plus `parse5` DOM assertions for `label`/`id`, input type and accessible name. A forgiving parse alone is not validity. |
| CSS | Complete a responsive grid rule. `css-tree` parse and property/value checks, then assert the intended selector, media query and declarations. |
| JavaScript | Complete a pure event/state utility. Parse and run deterministic input/output tests with edge cases, not substring matching. |
| TypeScript | Complete props or a typed helper. `tsc --strict --noEmit -p <fixture>` with pinned local types; assert the expected interface. |
| JSX/TSX | Finish a short button. Typecheck against a fixed React harness, render with `react-dom/server` if isolated, assert `type`, label, disabled state and prop usage. |

Use a separate locked Node workspace (e.g. `npm install -D typescript @types/react @types/react-dom react react-dom parse5 html-validate css-tree`), one job at a time. Generate first, unload the model, then validate. Treat all generated code as untrusted: no executing it on your normal host. Use a disposable isolated runtime with no network, credentials or writable host tree, explicit memory/time caps and no package installation from outputs. If isolation is unavailable, stick to static/AST checks and mark behavioral tests **unverified**, not passed.

* Log held-out next-token loss on fixed windows, **bits per UTF-8 byte** (`sum NLL / (ln(2) × bytes)` on identical scored text) across tokenizers, syntax/typecheck rate, full assertion pass rate, exact matches where unique, repetition, abstentions, latency and peak memory. Do not compare character perplexity directly to BPE perplexity.
* Record deterministic greedy pass@1 and, separately, success on **any of three** independently sampled candidates (fixed seeds, e.g. temperature 0.6, top-p 0.95). For more samples the usual pass@k estimator is `1 - C(n-c,k)/C(n,k)` per case, `c` passing out of `n ≥ k`. Don't call best-of-three pass@1. At 15–50 tokens/s, 100 × 64 generated tokens costs ~2–7 min, or ~6–21 min for three candidates, plus validation. Load the model once.
* Compare with a training-only snippet table and a backoff 5-gram or nearest-prefix baseline. Freeze thresholds on development cases. Suggested release bar **per advertised skill**, on ≥100 fresh cases: ≥95% valid returned suggestions, ≥60% full greedy task success across **all requests** (abstentions count as failures), ≥10 percentage points above the strongest baseline, ≥80% coverage, warm p95 ≤5 s for 64 tokens, peak service memory <2 GiB. Inspect paired wins and uncertainty; retest borderline results on more cases. Zero automatic writes/execution or known leakage of sensitive data. These are targets, not expected scores.
* Edits need independent before/after checks and no changes outside the requested span. Reviews need labeled faulty **and clean** cases, e.g. ≥90% precision, ≥70% recall and ≤5% false positives on clean cases. Until separately proven, do not advertise either. A deterministic checker may be the better reviewer.

## 7. A2A contract and minimal CPU serving design

Use the [A2A 1.0 HTTP+JSON binding](https://github.com/a2aproject/A2A/blob/v1.0.1/docs/specification.md), not a raw `/generate` route labeled A2A. A possible adapter uses `a2a-sdk[http-server]==1.4.1`, Starlette, Pydantic and Uvicorn. Publish `GET /.well-known/agent-card.json` with an HTTPS service base in `supportedInterfaces`, `protocolBinding: HTTP+JSON`, `protocolVersion: "1.0"`, JSON input/output modes, auth information, no streaming or push, and only the tested `frontend.complete` skill. Use `POST /message:send` relative to that base, `A2A-Version: 1.0`, `Content-Type: application/a2a+json`. Return an immediate `Message` for a short synchronous response. The envelope is A2A; the data inside the part is your **application schema**.

Example request and illustrative response (not a model result):

```json
{"message":{"messageId":"req-27","role":"ROLE_USER","parts":[{"mediaType":"application/json","data":{"schema":"frontend.v1","op":"complete","language":"css","prefix":".card { display: ","maxNewTokens":16}}]}}
```

```json
{"message":{"messageId":"resp-27","contextId":"ctx-27","role":"ROLE_AGENT","parts":[{"mediaType":"application/json","data":{"schema":"frontend.v1","status":"suggestion","insertText":"grid; }","stopReason":"eot","checks":["css-parse"],"modelVersion":"web-v1"}}]}}
```

* Require one bounded data part, `op=complete`, a supported language (`html|css|js|ts|jsx|tsx` only as tested), nonempty UTF-8 prefix, integer `maxNewTokens` 1–64. Reject unknown fields, unsupported skills and oversized inputs. Count the **encoded** prompt including any controls; allow ≤192 input and ≤64 new tokens within 256. No implicit history or silent truncation. Return only the insertion, never the input prefix; include actual token counts and latency as telemetry. On repetition, invalid bytes or failed validation, return `status: abstain`, empty text and a reason. Do not invent confidence or report checks you didn't run.
* An edit extension can later take `prefix`, `oldText`, `suffix`, `instruction` and `baseHash`, returning a replacement span for the caller to check. A review extension can return `diagnostics: [{rule, start, end, message}]` with agreed offset units. Do not let the model apply a patch. The server owns validation, JSON serialization and tool dispatch; the model is the **callee** and need not generate tool calls.
* BPE reserves `<|endoftext|>`, `<|fim_prefix|>`, `<|fim_suffix|>`, `<|fim_middle|>`. Only EOT is currently inserted. For infilling, train on explicitly encoded `FIM_PREFIX prefix FIM_SUFFIX suffix FIM_MIDDLE missing EOT` sequences before exposing suffix-aware edits. Insert control IDs in code; literal marker text is deliberately ordinary input. No `<|tool_call|>` token is needed for A2A. If the model itself must later request tools, first define and train delimited call/result examples, constrain output to an allowlisted schema and have an external controller validate them. Reserving tokens alone teaches nothing.

**Minimal process:** one Uvicorn worker, one resident trusted local checkpoint, `torch.set_num_threads(4)`, `model.eval()`, `torch.inference_mode()`, one active request, a bounded queue, deadline and cancellation between tokens. Load once with `load_checkpoint(..., device="cpu")` and discard the payload including optimizer state. Encode the prefix, call `generate(model, ids, max_new_tokens=n, temperature=0, eot_id=tok.eot_id)` with a `[1, T]` long tensor, collect only new IDs up to EOT, decode once, validate the candidate, return the typed data part. Do not call the one-shot CLI per request. Authenticate remote clients over TLS, cap request bytes before parsing, avoid logging source text and never accept checkpoint paths, install instructions or commands from callers.

**Quantization order:** FP32 first. If latency justifies it, test PyTorch 2.6 dynamic INT8 on the block linears only, retaining the tied head and embeddings. Recheck throughput, RSS and task pass rates, not just file size. The following is an optional in-memory experiment on an already loaded CPU model:

```python
from torch import nn, qint8
from torch.ao.quantization import default_dynamic_qconfig, quantize_dynamic

spec = {name: default_dynamic_qconfig for name, layer in model.named_modules()
        if isinstance(layer, nn.Linear) and name != "lm_head"}
int8_model = quantize_dynamic(model.eval(), spec, dtype=qint8)
```

At 22 MiB of FP32 weights, a tested KV cache may be more valuable than compression. OpenVINO CPU is another optional experiment after graph export and numerical parity tests. **This scratch `.pt` is not a GGUF file.** The repo's `export-gguf` is for the other pipeline. llama.cpp would need a supported GPT-style architecture mapping, tensor layout conversion, exact byte-BPE and control-ID metadata, and token/logit parity tests. Only then compare Q5_K_M with Q4_K_M where supported. Keep FP32 if conversion, runtime, quality or memory savings do not justify the added complexity.
