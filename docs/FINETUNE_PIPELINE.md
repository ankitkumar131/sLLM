# Fine-tuning pipeline

Fine-tuning changes **how** the model responds (style, structure, refusal
behavior, output formats). RAG changes **what it knows**. Use both for different
jobs.

This pipeline tunes a pretrained model. To own the tokenizer, weights, and
training loop too, see [`SCRATCH_MODEL.md`](SCRATCH_MODEL.md); the chat format and
dataset files are shared.

| Need | Use |
|---|---|
| Answer questions about your repo, docs, tickets | RAG |
| Make answers consistently short and cite sources | system prompt (already in config) |
| Teach a house style, commit-message format, SQL dialect, review checklist | LoRA fine-tune |
| Teach a new library or API surface | RAG (fine-tuning memorizes unreliably) |
| Improve general coding ability | use a larger/better base model |

Pipeline:

```text
raw pairs / chat logs / Alpaca / Q&A
        │
        ▼
 build-dataset ─► train.jsonl / val.jsonl
        │
        ▼
 LoRA SFT (CPU: 0.5B, GPU: 1.5B)
        │
        ▼
 merge adapter ─► standalone HF model
        │
        ▼
 GGUF f16 ─► Q4_K_M ─► ollama create ─► sllm chat --model sllm-coder
```

---

## 1. Data

Supported input formats and examples: [`data/datasets/README.md`](../data/datasets/README.md).
`build-dataset` accepts chat, Alpaca, prompt/completion, and Q&A records, even
mixed in one file.

Quality rules that matter more than hyperparameters:

- 200–2,000 examples for a focused adapter. Ten examples only smoke-test code.
- One consistent persona and answer style. The pipeline prepends the same system
  prompt to every example, so the data should agree with it.
- Real prompts from your work. Synthetic textbook questions teach textbook tone.
- Complete, runnable code. One broken example teaches invented APIs.
- Include "unknown" cases: "I can't verify this from the provided code; here is
  how I would check." This reduces confident hallucination.
- Keep examples under ~1,600 tokens; longer ones are truncated by
  `max_seq_len` and may lose the answer entirely.

Build and inspect:

```powershell
.\scripts\sllm.ps1 build-dataset --input data\datasets\my_pairs.jsonl --seed
Get-Content data\datasets\stats.json
Get-Content data\datasets\train.jsonl -TotalCount 2
```

The command writes `train.jsonl`, `val.jsonl`, and `stats.json` under
`data/datasets`. Duplicates are removed by content hash, short answers are
dropped, and the split is shuffled with a fixed seed.

## 2. What training does

`src/sllm/finetune/train_lora.py`

1. Loads `AutoTokenizer` and `AutoModelForCausalLM` from the config base model.
2. Renders each conversation with the **model's own chat template**, truncates to
   `max_seq_len`, and builds labels.
3. Masks all prompt tokens with `-100`, so loss is computed only on assistant
   tokens. If the answer is entirely truncated, the example is skipped.
4. Adds LoRA adapters to `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj,
   down_proj` (auto-detected), r=16, α=32, dropout 0.05.
5. Runs a standard `Trainer` loop: batch 1 × grad-accum 8 = effective batch 8,
   lr 2e-4, 2 epochs, `adamw_torch`. fp32 on CPU, fp16/bf16 on CUDA.
6. Saves only the adapter (~10–20 MB for 0.5B) plus tokenizer and
   `training_meta.json`.

Only LoRA weights are trained, so optimizer memory stays small. It is still a
full forward pass per token, which is why CPU training is slow and GPU training
is not.

## 3. Train locally (CPU)

This machine: i5-1145G7, 4 cores / 8 threads, 8 GB RAM, no CUDA.

```powershell
# Install the training extras once.
.\scripts\setup.ps1 -Train

# 20-example smoke test (minutes). Use this to verify the loop.
.\scripts\sllm.ps1 train --max-examples 20 --epochs 1

# A real toy run on Qwen2.5-Coder-0.5B.
.\scripts\sllm.ps1 train --epochs 2 --max-seq-len 512

# Fastest end-to-end check: a 135M model finishes steps in seconds.
.\scripts\sllm.ps1 train --base-model HuggingFaceTB/SmolLM2-135M-Instruct `
  --output-dir models\smollm-lora --max-examples 20 --epochs 1 `
  --max-seq-len 128 --batch-size 1 --grad-accum 1
```

The 135M run only validates that data, masking, merge, and export work; it is
not a useful coding assistant. Use it to time the loop before committing hours
to 0.5B training.

Expect **hours**, not minutes. A rough guide for 0.5B fp32, 4 threads, seq 512:
200–500 examples × 1–2 epochs is usually a multi-hour job. Measure the smoke run
and scale.

Memory math: 0.5B fp32 weights ≈ 2 GB. The base model is frozen, but activations
and the PyTorch/Windows overhead add up. Keep:

- batch size 1, grad-accum 8–16
- `max_seq_len` 256–512
- `--max-examples` capped for experiments
- no other heavy apps while training
- `--gradient-checkpointing` if you see memory pressure (slower, less activation
  memory)

The script warns if you point a CPU run at a >1B model. A 1.5B fp32 model is
~6 GB of weights alone and will not train comfortably on 8 GB.

Checkpoints are written per epoch to `models/sllm-coder-0.5b-lora`.
`training_meta.json` records device, token counts, targets, and wall time.

## 4. Train on a free GPU (Colab T4)

The same code path runs on CUDA and selects fp16. For a 1.5B adapter, use Colab
or Kaggle.

### Option A: clone the repo

```python
!nvidia-smi
!git clone https://github.com/YOURNAME/sLLM.git
%cd sLLM
!pip install -q -e ".[train]"
!sllm doctor
```

### Option B: upload a zip (no GitHub account)

Zip the project **without** `.venv`, `models`, and `data/index`, upload it:

```python
from google.colab import files
files.upload()          # choose sLLM.zip
!unzip -q sLLM.zip -d /content
%cd /content/sLLM
!pip install -q -e ".[train]"
```

### Dataset and training

Upload your JSONL (or mount Drive):

```python
from google.colab import files
files.upload()          # choose my_pairs.jsonl
!mkdir -p data/datasets
!cp my_pairs.jsonl data/datasets/

!sllm build-dataset --input data/datasets/my_pairs.jsonl --seed
```

For a 1.5B LoRA on a T4 (16 GB):

```python
!sllm train \
  --base-model Qwen/Qwen2.5-Coder-1.5B-Instruct \
  --train-file data/datasets/train.jsonl \
  --output-dir /content/adapter \
  --epochs 2 --max-seq-len 1024 --batch-size 2 --grad-accum 8 \
  --lora-r 16 --max-examples 0
```

If you hit CUDA OOM, add `--gradient-checkpointing`, lower `--max-seq-len` to
768, or lower `--batch-size` to 1. A 1.5B LoRA run on ~1,000 examples is usually
30–90 minutes on a T4. Free Colab disconnects; mount Drive and set
`--output-dir /content/drive/MyDrive/sllm/adapter` for longer runs.

### Merge and export to GGUF in Colab

```python
!sllm merge --adapter /content/adapter --output /content/merged

!git clone --depth 1 https://github.com/ggml-org/llama.cpp /content/llama.cpp
!pip install -q gguf
!cd /content/llama.cpp && python convert_hf_to_gguf.py /content/merged \
  --outfile /content/sllm-coder-f16.gguf --outtype f16

from google.colab import files
files.download("/content/sllm-coder-f16.gguf")
```

Use a current llama.cpp checkout; older converters do not know newer
architectures. Qwen2.5 1.5B f16 GGUF is ~3 GB, so the download is manageable.

### Quantize and register on the laptop

1. Download the latest Windows CPU release of llama.cpp
   (`llama-bXXXX-bin-win-cpu-x64.zip`) from its GitHub releases and extract it.
2. Quantize:

```powershell
C:\tools\llama\llama-quantize.exe C:\downloads\sllm-coder-f16.gguf `
  D:\sLLM\models\sllm-coder-q4_k_m.gguf Q4_K_M
```

3. Create the Ollama model from `D:\sLLM\models`:

```powershell
@"
FROM ./sllm-coder-q4_k_m.gguf
PARAMETER temperature 0.2
PARAMETER num_ctx 4096
PARAMETER top_p 0.9
"@ | Set-Content Modelfile.sllm-coder -Encoding utf8

ollama create sllm-coder -f Modelfile.sllm-coder
.\scripts\sllm.ps1 chat --model sllm-coder
```

Alternatively, if you download the **merged HF model** to the laptop and have a
llama.cpp checkout, let the project do everything:

```powershell
.\scripts\sllm.ps1 export-gguf --llama-cpp C:\tools\llama.cpp --register
```

`export-gguf` runs `convert_hf_to_gguf.py` (needs the repo, Python `gguf`, and
`transformers`), then `llama-quantize`, writes a Modelfile, and optionally calls
`ollama create`.

## 5. Test the adapter

Before exporting, compare base vs adapter on the same held-out prompts:

```powershell
# Base model
.\scripts\sllm.ps1 ask --no-rag "Write a function that validates an email address."

# Adapter (after Ollama registration)
.\scripts\sllm.ps1 ask --model sllm-coder "Write a function that validates an email address."
```

Check:

- Does it follow your style and formatting?
- Does it still write correct code on general tasks (catastrophic forgetting)?
- Does it cite sources when RAG is enabled (the adapter may have seen no RAG
  context; the system prompt still asks for citations)?
- Does it invent APIs more or less often than the base model?
- Is output truncated? That is a `num_predict`/context issue, not necessarily the
  adapter.

Keep a 20–50 prompt regression list and score pass/fail manually. Automated code
benchmarks are expensive and noisy at this scale; human review is more useful
for a personal adapter.

## Hyperparameters

| Setting | Default | Notes |
|---|---|---|
| `lora_r` | 16 | 8 for tiny datasets, 32–64 for larger behavior changes |
| `lora_alpha` | 32 | common 2× rank; scale roughly with r |
| `lora_dropout` | 0.05 | 0.1 if overfitting |
| `learning_rate` | 2e-4 | LoRA tolerates 1e-4–3e-4; lower for instability |
| `epochs` | 2 | 1–3; more overfits a small dataset |
| `max_seq_len` | 512 | 1024 on GPU for longer examples |
| effective batch | 8 | batch 1 × grad-accum 8 (CPU), 2 × 8 (T4) |
| `max_examples` | 0 | cap for smoke tests |
| `gradient_checkpointing` | off | enable to trade speed for memory |

Train loss going down while outputs get worse usually means overfitting or a
template problem, not a learning-rate problem.

## Pitfalls

- **Template mismatch.** Always fine-tune with the tokenizer and chat template
  from the same base model, and import the GGUF with its embedded template. Do
  not hand-write a template in the Modelfile unless you know it matches training.
- **Answer masked away.** If `max_seq_len` truncates before the assistant
  answer, the example contributes no loss. The script skips those, but a dataset
  full of long prompts silently shrinks.
- **Pad token.** The script reuses `eos_token` when no pad token exists and masks
  padding with `-100`; keep `tokenizer.pad_token` set if you port the code.
- **fp16 on CPU.** Not used; CPU runs in fp32. CUDA chooses bf16 when supported,
  otherwise fp16.
- **Transformers 5 compatibility.** `torch_dtype` became `dtype` and
  `TrainingArguments.gradient_checkpointing` became `activation_checkpointing`.
  `src/sllm/finetune/compat.py` picks the right kwargs for 4.x or 5.x, so both
  work.
- **Merging skipped.** An adapter alone cannot be converted to GGUF. Merge first.
- **Quantization surprise.** Compare f16 and Q4_K_M outputs. Q4 usually preserves
  style; if not, try Q5_K_M.
- **Training data leakage.** Do not train on your evaluation prompts, and do not
  put secrets in datasets. Adapters can memorize.
- **Fine-tuning does not add knowledge.** If the adapter must answer about your
  private code, index it with RAG and fine-tune for answer style only.

## Checklist

- [ ] 200+ clean, consistent examples (or a deliberate smaller experiment)
- [ ] `build-dataset` stats look sane; spot-check 5 examples
- [ ] Smoke run with `--max-examples 20` finishes
- [ ] Full run on CPU (0.5B) or Colab (1.5B)
- [ ] Merge and export; Ollama model answers
- [ ] Compare against base on 20 held-out prompts
- [ ] Re-run RAG evaluation to confirm the assistant still cites correctly
- [ ] Record dataset version, base model, hyperparameters, and eval notes
