# Datasets

Drop your fine-tuning data here, then run:

```powershell
.\scripts\sllm.ps1 build-dataset --input data\datasets\my_data.jsonl --out data\datasets
.\scripts\sllm.ps1 train
```

Supported input formats (one JSON object per line, or a JSON list):

1. Chat / ShareGPT style
```json
{"messages": [
  {"role": "system", "content": "You are a coding assistant."},
  {"role": "user", "content": "Write a binary search in Python."},
  {"role": "assistant", "content": "```python\n...\n```"}
]}
```

2. Alpaca style
```json
{"instruction": "Write a binary search", "input": "", "output": "..."}
```

3. Prompt / completion
```json
{"prompt": "Explain how HTTP caching works.", "completion": "..."}
```

4. Question / answer
```json
{"question": "What does the GIL do?", "answer": "..."}
```

`build-dataset` adds a consistent system prompt if one is missing, validates
roles, deduplicates, removes examples where the answer is shorter than
`--min-chars`, shuffles, and writes `train.jsonl`, `val.jsonl`, and `stats.json`.

`seed_examples.jsonl` is a tiny bundle used to smoke-test the pipeline. Ten
examples are not enough to teach style or skills. Aim for 200–2,000 high-quality
examples for a meaningful adapter, and keep a held-out set for evaluation.

Data quality beats quantity:

- Use real prompts from your own work, not generic textbook questions.
- Keep one style: concise explanations, complete runnable code.
- Remove broken code, invented APIs, and answers that dodge the question.
- Include a few "I don't know / here is what I would verify" answers to reduce
  confident hallucination.
- Do not train on secrets, customer data, or license-incompatible code.
