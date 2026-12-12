# One model at a time: a coding pipeline for the Latitude 3420

**Build the swapper. Don't budget for four competent coding agents.** On an i5-1145G7, 8 GB RAM with 3.5–4 GB available, and no CUDA, I would count on **zero** reliable, independently trained, general-purpose specialists or learned planners. Even a reliable general React generator from random weights is not a credible local target. It is possible to train four small networks. That doesn't mean any of them will beat a snippet table. Splitting one problem into four also introduces three opportunities to lose a requirement.

The closest useful product is a **template-driven scaffold with optional 8–64-token completions**. Start with one design system and one frontend slot. Add a specialist only where it beats the best non-neural alternative on held-out work. A deterministic step is allowed to fill a slot without loading a model. A missing capability must block the task, not trigger an optimistic summary. You own the data decisions, tokenizer, GPT implementation, weights from random initialization, training, controller and tests. Nothing in this path requires a pretrained model, embedder, teacher, GPU or remote API.

**What's here:** [two real toy models and a rule planner](../src/sllm/swap/fixture.py), [process isolation and timing](../src/sllm/swap/pipeline.py), [training/inference and OpenVINO export](../src/sllm/swap/worker.py), [a paired prefix score](../src/sllm/swap/scoring.py), [an optional A2A fixture](../src/sllm/swap/server.py), and [new/frozen BPE preparation](../src/sllm/scratch/frontend.py) plus [checkpoint branching](../src/sllm/scratch/train.py). **Not here:** trained coding weights, a general task parser, a login generator, a project editor, a safe code execution service or a passed functional benchmark. The login plan and production gates below are designs, not results.

## Try the proof first

Native Windows PowerShell, Python 3.11.9 x64, from the checkout on D:. Skip venv creation if you already have a working one. Use this lean environment instead of the general RAG/LoRA setup. `PYTHONPATH` and `$py` need setting in each new shell.

```powershell
py -3.11 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install torch==2.6.0 numpy==2.2.6 tokenizers==0.22.2 PyYAML rich psutil
$env:PYTHONPATH = (Resolve-Path .\src).Path
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
$env:RAYON_NUM_THREADS = '1'
& $py -m sllm.swap demo --train --threads 4
& $py -m sllm.swap demo --label Back --threads 4
```

The first command trains `models/swap-demo/{frontend,testing}.pt` **one after the other** and then runs the Save job. The second reuses the files, not the loaded networks. Expected: `status: verified_fixture`, two worker PIDs and phase timings. The button model completes `<button id="commit">Save</button>` or `<button id="prev">Back</button>`. The second model sees only `// id=commit` or `// id=prev` plus newline and produces `assert.ok(ui("#commit"));` or the matching `#prev`. The ID is extracted from the first artifact, not supplied as the testing prompt by the caller. The verifier already knows the two correct answers. **Both are training examples.** Neither HTML nor JS is executed, and these paths are names inside JSON, not edits to a repository.

```text
request → rules → frozen plan, acquire one slot
  → spawn frontend → load → complete → validate and serialize handoff → exit and wait
  → check handoff against plan → spawn testing → load → complete → handoff → exit and wait
  → independently check selector, artifacts and hash chain → success or stop → release slot
```

A fresh interpreter per operation costs time but lets the OS tear down the whole working set. `del model` and `gc.collect()` alone don't guarantee that allocators return memory. No prefetch, model pool, hidden states, shared conversation, resident planner or model-to-model calls. The model-free coordinator sends only the fixed job, step index and prior envelope as task context. Each inference worker has a 90 s deadline; timeout kills and waits for the child before releasing the slot. A failed check aborts rather than starting the next step. OS read cache may remain; that's reclaimable, not another live inference engine.

`outputs/swap.active` is an atomic **checkout-local** directory lock across `swap` CLI and service invocations. After a hard kill it intentionally fails closed. Check that no coordinator or `sllm.swap.worker` is alive **before** removing a stale empty lock. Other checkouts, standalone `scratch` commands and unrelated programs do not honor this slot. Stop serving before training; don't run those in parallel. This is not distributed locking.

## 1. What four models cost

All Latitude figures are **planning estimates**, not measurements on your machine. Assume AC power, FP32 CPU training, no paging, one process at a time. `small` = 5,853,184 parameters, `medium` = 15,867,648. For context 256, `small` gets a planning range of **1,000–2,500** training targets/s and `medium` **300–900**. Use the long benchmark below to replace them.

```text
targets = updates × microbatch × accumulation × context
hours   = 1.20 × targets / sustained train targets per second / 3600
FLOPs per target ≈ 6(P − dT) + 12LTd        # dense training incl. tied head + attention
```

That's ~39.44M and ~104.05M FLOPs/target respectively, budgeting roughly 30–100 effective GFLOP/s, **not** theoretical peak SIMD. The 20% allowance is for saves, validation and slowdown, not corpus work or repeated failed runs. Don't add it again to a measured end-to-end rate. At 600/s the small 102.4M run alone takes **56.9 h**. A 24-hour day is three 8-hour nights.

| Sequential work | Training targets | Approx. total FLOPs | Latitude wall time |
|---|---:|---:|---:|
| One frontend pilot, small | 20.48M | 0.81 × 10¹⁵ | **2.7–6.8 h** |
| One independent small run | 102.4M | 4.04 × 10¹⁵ | 13.7–34.1 h |
| Four independent small runs | 409.6M | 16.16 × 10¹⁵ | **54.6–136.5 h** (7–18 nights) |
| Own common small base, then four full branches | 81.92M + 4 × 20.48M | 6.46 × 10¹⁵ | **21.8–54.6 h** (3–7 nights) |
| One medium stretch run | 153.6M | 15.98 × 10¹⁵ | 2.4–7.1 days |
| Four independent medium runs | 614.4M | 63.93 × 10¹⁵ | 9.5–28.4 days (29–86 nights) |
| Cost check only: four medium at ~20 targets/parameter | 4 × 317M | 131.94 × 10¹⁵ | **19.6–58.7 days** (59–177 nights) |

For `N` small specialists trained independently, multiply **13.65–34.13 h** by `N`. For branches, budget **10.92–27.31 h once + 2.73–6.83 h per domain**. A final branch has 102.4M targets along its lineage; it did **not** see 102.4M domain-specific tokens. Using the best checkpoint earlier than the last update can shorten that lineage. These are compute budgets, not data requirements guaranteed to produce skill. Training the pilot, running multiple seeds, architecture searches and retuning cost extra. I'd cap any single serious experiment at a week and avoid the four-medium plan.

### Which independence is worth paying for?

All options below start with **your** random weights. Full checkpoint sizes are for stripped FP32 weights, before small metadata. In every variant, **unload at each step even if the next step uses the same file**. There is no free persistent base in this design.

| Choice for four roles | Compute and storage | Swap and quality tradeoff |
|---|---|---|
| Independent networks, independent tokenizer fits if desired | 409.6M targets; ~89.3 MiB deployed, ~268 MiB for one resumable snapshot each | Four independent experiments, no shared learning or forgetting across domains. Must relearn syntax, names and conventions; scarce SQL/test data likely overfit. Load one whole model per step. Compare in text, not token IDs. |
| **Own common base → four full continued-pretraining checkpoints** | 163.84M targets; **60% less** work. Four deployed copies still ~89.3 MiB; retain the base separately (+22.3 MiB stripped or ~67 MiB resumable). | Same swap as independent, consistent tokenizer, positive transfer possible. Not independently initialized. Branch **each from the same frozen base**, not frontend → backend → DB. Mix in common replay and measure forgetting. Supported here. |
| Rank-8 low-rank updates on own base | Same 163.84M presented targets. Fused QKV + attention output: `6 × 8 × (4d + 2d)` = 73,728 parameters, **0.28 MiB/domain**, ~23.5 MiB total. Idealized ⅔ branch cost → ~5.39 × 10¹⁵ FLOPs, 18–46 h equivalent. Budget full branch time until measured. | Still backpropagates through the network. Small kernels can be slower. Load base + **one** delta as a single effective network, or merge offline and lose the disk saving. No worker-start saving. Limited adaptation; custom scratch code needed. |
| Frozen trunk + separate vocabulary heads | `4096 × 256` = 1,048,576 weights, 4 MiB/head, ~38.3 MiB incl. base. At ~½ branch cost: ~4.85 × 10¹⁵ FLOPs, ~16–41 h equivalent, unmeasured. | Still load the trunk each time. Unties the output projection. May change token preferences, not teach missing internal reasoning. Not implemented. |
| One mixed model with domain tags | E.g. 102.4M total, 13.7–34.1 h, one 22.3 MiB file. Four extra tied tag IDs cost 1,024 parameters if added to V. | Simplest learned baseline, least capacity per domain. Reload the same file per logical step under this rule. Start with consistent literal comments in training and prompts; new control IDs require tokenizer/packer changes and retraining. No automatic domain tags here. |

**Decision rule:** prove the frontend pilot first. Compare a deterministic template, mixed base and **one** branch on the same held-out tasks. If the branch doesn't win, delete that step from the training budget. A 0.28 MiB delta is not worth building an adapter stack just to save ~66 MiB across four roles on a drive with ~237 GB free. If independent weights are non-negotiable, do one fresh specialist at a time with a new seed and no `--init-from`; accept the compute penalty and drop roles that don't win. The repo's pretrained LoRA track is not part of this experiment.

**Outside the laptop budget, not a recommendation.** As a scale check, even a hypothetical 500M-parameter run on 10B targets needs ~8 GB just for ordinary FP32 AdamW state and ~3 × 10¹⁹ FLOPs before attention. That's **9.5–31.7 years** at 100–30 GFLOP/s, or roughly **83–167 accelerator-hours** at an assumed *sustained* 100–50 TFLOP/s (four from zero: 333–667 accelerator-hours), before tuning, data and evaluation. For that scale on a useful schedule you'd need outside accelerator compute and much more cleared data. It still wouldn't guarantee useful agents. **The recommended phases use zero rented GPU hours.**

## 2. Swap cost: measure the worker, not just the SSD

Assume a cold effective sequential read of **250–1,000 MiB/s** until you measure D:. Approximate payload MiB / raw read milliseconds below. FP16 = 2 bytes/weight, INT8 ≈ 1, Q4 ≈ 0.60–0.80, Q5 ≈ 0.72–0.90 with block metadata/mixed tensors. Graph, tokenizer, alignment and unquantized tensors can add more, particularly for tiny GGUFs. Q4/Q5 are **estimates only**, not available exports.

| Model | FP32 | FP16 | INT8 | GGUF Q4 | GGUF Q5 |
|---|---:|---:|---:|---:|---:|
| Toy 1.35M | 5.2 / 5–21 | 2.6 / 3–10 | 1.3 / 1–5 | 0.8–1.0 / 1–4 | 0.9–1.2 / 1–5 |
| Small 5.85M | 22.3 / 22–89 | 11.2 / 11–45 | 5.6 / 6–22 | 3.3–4.5 / 3–18 | 4.0–5.0 / 4–20 |
| Medium 15.87M | 60.5 / 61–242 | 30.3 / 30–121 | 15.1 / 15–61 | 9.1–12.1 / 9–48 | 10.9–13.6 / 11–54 |

File transfer is a lower-level cost, **not** time to first token. Loading `.pt` also constructs modules, copies weights and deserializes a tokenizer. IR needs CPU compilation. Memory mapping shifts some reads to first use. A fresh Python import, Windows file scanning and thread startup can dominate. Never swap a 67 MiB training checkpoint with optimizer if you can export a 22.5 MiB inference checkpoint.

### Measured here, not on the Dell

Linux sandbox, two logical Xeon CPUs, PyTorch 2.6.0 CPU execution, OpenVINO 2026.5.1, NNCF 3.5.0. A **synthetic** small V=4096/T=256 checkpoint, batch one, 192 synthetic input IDs + 64 greedy outputs, no KV cache. Three fresh processes per format, two threads; file cache **not flushed**. Medians in ms per column; peaks are the largest worker RSS seen. Separate medians needn't sum to the median total. `load` includes compilation for IR. `exit` includes output IPC, teardown and wait. The benchmark deliberately has no handoff.

| Deployment incl. sidecars | MiB | Spawn | Imports | Load | Prompt + first | Next 63 | Exit | Total | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Stripped PyTorch FP32 | 22.50 | 24 | **1,217** | 138 | 22 | 1,347 | 314 | **3,090** | 455 |
| OpenVINO FP16 storage | 11.45 | 27 | 141 | 220 | 55 | 2,571 | 46 | **3,075** | 245 |
| OpenVINO INT8 weights | 5.96 | 25 | 135 | 250 | 42 | 1,980 | 59 | **2,558** | 286 |

**INT8 won elapsed time here even though PyTorch decoded faster.** IR used one CPU stream and an `f32` inference precision hint, not a promise of native INT8 arithmetic. The three formats produced the same token hash on that one synthetic prompt. That's a plumbing check, not numerical or task parity. Run the comparison with real data, 2/4/6 threads and ≥100 trials for tails; distinguish first run after boot from warm file cache. No Dell measurement, Windows test or p95 claim is hidden in this table.

On a separate **Back toy** trial with two threads, the two inference steps including handoffs took **3.10 s PyTorch, 1.03 s FP16 IR, 0.97 s INT8 IR**. The producer spent ~0.17–0.35 ms deriving each JSON summary; the coordinator spent ~0.3–0.6 ms per step outside the worker. Peak single-worker RSS was ~402/124/127 MiB respectively. Two independent training workers took roughly 4–5 s each here and peaked around 533 MiB. These are not 64-token code completions.

### Dell planning envelope

For each **small** full step use `spawn + imports + load + prefill/first + 63/r + summary + exit + verification`. These broad ranges are test assumptions, not bounds. Load includes SSD time; don't count it twice.

| Seconds for 192 + 64 | Spawn + imports | Load | Prompt + first | Decode 63 | Typed summary + envelope check | Exit/IPC | Per step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch FP32 | 0.8–3.2 | 0.1–0.6 | 0.02–0.12 | 1.26–4.2 at 15–50/s | 0.001–0.010 | 0.05–0.6 | **~2.2–8.7 s** |
| OpenVINO INT8 trial | 0.13–0.9 | 0.15–0.8 | 0.03–0.18 | 1.58–4.2 at 15–40/s | 0.001–0.010 | 0.03–0.25 | **~1.9–6.3 s** |

Four full steps cost roughly **9–35 s** with PyTorch before type checks, test sandboxes, network or retries. Budget another **1–10 s per validator launch** until timed. `medium` might manage 6–20 generated tokens/s: ~3.2–10.5 s for 63 alone, or roughly 5–16 s/step with switching. Generating 32 extra prose summary tokens would cost another 0.64–2.13 s on `small` and displace output in the context window. **Extract typed facts in code instead.** Compare end-to-end times, not just tokens/s. A native dynamic-shape runtime and a tested KV cache are later optimizations; don't solve startup by keeping a second model alive.

**SSD wear:** 100 four-step jobs/day read at most ~8.8 GiB/day of 22.5 MiB weight files or ~2.3 GiB/day at 5.96 MiB assuming every weight read is cold and once per step. They're mostly **reads**. Even persisting 400 × 4 KiB summaries is ~1.6 MiB/day; the demo uses pipes. Writes come mainly from corpus staging, paging and checkpointing. At 50k steps, saving latest every 500, final once and best at every 500 in the worst case is ~200 × 67 MiB = **13.1 GiB written** per run, not 13 GiB retained. Keep best/latest/final, extend intervals if necessary, and don't disable the OS pagefile. Stop sustained paging. No SSD lifetime estimate without the drive's TBW and actual write counters.

## 3. The task inputer should be a rule planner

Use a small catalog of operations with required fields, templates, an allowed path list, dependencies and **prewritten acceptance checks**. Validate with Python dataclasses or JSON Schema (`additionalProperties: false`), reject cycles and unknown operations, then topologically sort with a fixed tie-breaker. Ask for missing facts instead of guessing. Unknown natural language → show the closest supported recipes for confirmation or stop. No model for planning or summarization.

| Planner | Physical feasibility vs. design |
|---|---|
| Rules/templates | Negligible weights, deterministic and testable. The current planner covers only two labels. Recommended even if every code step eventually uses a model. |
| Tiny scratch classifier | Example 4 × 128, 4 heads, T128, V2048 ≈ 1.07M, ~4.1 MiB FP32. At 2–6k targets/s, 2.048M targets ≈ 7–20 minutes plus collecting thousands of labeled requests. At most predict a recipe ID or abstain, not a JSON DAG. Run it **in its own worker and exit first**. |
| Larger resident planner | Even 15.87M weights (~60.5 MiB) plus a small specialist (~22.3 MiB) would likely physically fit for inference. Budget ~0.4–1 GiB **per** Python ML process until measured. Two runtimes, transient copies and OS pressure matter more than raw weights. **Rejected**: violates one-resident-model even if both fit, and no evidence the larger model can plan. |
| Hybrid later | Optional trained router proposes one recipe; deterministic code owns field extraction, clarification, step order and validation. Only pay an extra cold launch if it improves routing versus rules. Never ask a model to certify the result. |

### Example plan, not implemented by `demo`

Request: **“Build a React login form with backend auth endpoints and tests.”** First agree on a trusted existing auth service, a TypeScript fixture app, a SQLite profile store and a fixed API contract. If those assumptions aren't approved, return `needs_input`. Authentication itself is not delegated to a tiny generator. Templates supply the files and wiring. Each model gets **one bounded hole**, not an entire login application.

```json
{
  "schema": "plan.v2",
  "runId": "login-041",
  "goal": "React login, logout and tests against the agreed service",
  "recipe": "react-login.v1",
  "constraints": {"stack": "React TSX, Fastify, SQLite", "auth": "existing AuthService", "maxNewTokens": 64},
  "steps": [
    {"id":"db", "domain":"database", "needs":[], "path":"db/profile.sql",
     "slot":"lookup display_name by user id", "accept":["sqlite.fixture_rows", "sqlite.missing_id"]},
    {"id":"api", "domain":"backend", "needs":["db"], "path":"api/auth.ts",
     "slot":"register supplied login/logout handlers", "accept":["login.200", "login.401", "logout.204"]},
    {"id":"ui", "domain":"frontend", "needs":["api"], "path":"web/Login.tsx",
     "slot":"submit fields to agreed route", "accept":["tsx.strict", "ui.labels", "ui.success_error"]},
    {"id":"tests", "domain":"testing", "needs":["db","api","ui"], "path":"tests/login.test.tsx",
     "slot":"add assertion for rejected login", "accept":["green_on_reference", "red_on_wrong_status"]}
  ],
  "finish": ["all_step_checks", "untouched_paths", "independent_login_flow", "no_open_questions"],
  "limits": {"attemptsPerStep":2, "totalAttempts":6, "deadlineSeconds":120}
}
```

If no DB change is needed, select a different recipe without `db`; don't spend an extra swap to satisfy a diagram. Running a deterministic template for any of the four tasks is preferable to an inferior model.

## 4. The handoff is the only cross-step channel

**Two representations, one source of truth.** The application owns a versioned JSON envelope. The next model sees a deterministic, token-counted projection of its relevant fields plus its own fixed plan slot and scaffold prefix. It never sees a shared chat, previous model memory, open workspace, arbitrary logs or a free-form rewrite of a rewrite. File paths are identifiers, not instructions to read other steps' files.

The [running fixture](../src/sllm/swap/fixture.py) has a fresh run ID, a canonical SHA-256 plan hash, a previous-envelope hash and one inline artifact. The worker derives facts and status from actual output and serializes them before exiting; the coordinator recomputes the entire expected envelope after exit. The testing worker verifies it again. Unexpected fields, wrong label/ID/selector, missing EOT, inconsistent hashes and envelopes above 4,096 canonical ASCII bytes stop the run. This detects inconsistency and accidental replay; hashes are **not** authentication or proof of correctness.

**Proposed richer envelope after `api`**, shortened digests for illustration. In a real job use full lowercase SHA-256, exact UTF-8 bytes, deterministic serialization and a unique attempt ID. Only the controller can advance an externally checked step to `verified`.

```json
{
  "schema":"handoff.v2", "runId":"login-041", "planHash":"a8d1…", "previousHash":"620b…",
  "step":"api", "attempt":1, "status":"verified",
  "artifacts":[{
    "op":"replace_slot", "path":"api/auth.ts", "slot":"routes",
    "beforeSha256":"21ad…", "afterSha256":"904c…",
    "diff":"@@ routes @@\n+app.post('/api/login', login);\n+app.post('/api/logout', logout);"
  }],
  "facts":{
    "db.lookup":"profile(userId) -> display_name or null",
    "api.login":{"method":"POST", "path":"/api/login", "fields":["email","password"], "ok":"200 {name}", "error":401},
    "api.logout":{"method":"POST", "path":"/api/logout", "ok":204}
  },
  "checks":[{"id":"login.200", "passed":true},{"id":"login.401", "passed":true},{"id":"logout.204", "passed":true}],
  "assumptions":["Handlers supplied by reviewed fixture"], "openQuestions":[],
  "next":{"step":"ui", "requiredFacts":["api.login"], "slot":"submit"}
}
```

* **No drift by compression.** Carry forward still-needed typed facts with stable IDs (including `db.lookup` above), their sources and checked artifact hashes. Extract from ASTs, schema and test results, not a model's self-report. Compare against the original plan and prior accepted envelope. Don't silently replace a route, type, selector or unit. If a downstream task needs an exact span, carry it inline in the handoff. If evidence can't fit the bounded packet, split the task or block. No unmentioned artifact fetch or shared model scratchpad.
* **Window budget:** T=256. Reserve **24** tokens for template/role, **24** for the slot goal, **64** for projected handoff facts and **80** for local code = **192 input**; **64 new incl. stop**. Count the final joined text with the receiving tokenizer. Never assume bytes = tokens or pass tokenizer IDs across different models. Drop optional comments first, then split or ask. No left-truncating required context. The toy uses T=64, a 40-token cap and actual inputs of 11–21 characters.
* **Measured illustration:** one canonical Back `handoff.v1` occupied 481 bytes and **344 tokens** with the synthetic 4,096-entry web BPE. It wouldn't fit even before adding code. The following **proposed** UI prefix, including LF line breaks and no trailing LF, cost **123** with that tokenizer: 10 role + 18 goal + 39 facts + 56 code. A different BPE will give different counts. This is why the next model gets a projection, not raw JSON.

```tsx
// React TSX
// Complete submit handler
// POST /api/login {email,password} -> 200 {name} | 401
async function submit(email: string, password: string) {
  const r = await api.post(
```

* **Finish is a predicate, not a model token.** Stage proposed patches against immutable fixture versions in a disposable tree owned by the verifier. Only allow the approved slot, base hash and relative path. After worker exit, check the artifact, run allowlisted validators, and record evidence. Only `verified` unlocks dependencies. Unknowns → `needs_input`; conflicting evidence, no change on retry, exceeded limits or failed verification → `failed`/`blocked`. Retry at most once with a compact failure code in the envelope; invalidate dependent results when an upstream artifact changes. Never let generated tests replace the independent tests. At the end require all `finish` conditions on the combined tree, no unrelated changes and no open questions. Return a candidate diff for human review or discard the staged tree. The toy instead stops at two exactly verified strings and never writes them out.
* **Measure loss at boundaries.** Track required facts present **and unchanged** divided by required facts at every edge, stale hashes, contradictions and truncations. If four independent steps succeed 80% of the time and each of three handoffs retains everything 98% of the time, even a perfect planner gives only `0.8⁴ × 0.98³ ≈ 39%` end-to-end under an illustrative independence assumption. Measure real chains; correlated errors and retries change the math.

## 5. Phase gates and reproducible commands

Use the PowerShell variables from **Try the proof first**. All paths under `D:\approved` and `D:\cases` below are **your** reviewed inputs, not bundled corpora. Use a fresh versioned output stem per run. Stop on a failed command or quality gate; the examples are not a script to run unattended.

| Phase | Minimum deliverable | Estimated local CPU wall time, excluding installs and human work |
|---|---|---|
| 0 | Two independently initialized models, Save and Back, reaped PIDs, invalid handoffs rejected | Allow 15–90 s for toy train + swap; minutes for tests and calibration |
| 1 | Rights ledger, split, new BPE, frontend pilot, held-out next-span baseline comparison | Minutes to tens of minutes for preparation; 2.7–6.8 h training; minutes for a first score |
| 2 | One recipe with deterministic scaffold, one base and **one** qualified branch at a time | 10.9–27.3 h common + 2.7–6.8 h per branch, or 13.7–34.1 h per independent specialist |
| 3 | Rejected broken chains, per-skill and end-to-end eval, rollback and measured p95 | Tens of minutes to hours per variant; allow days to author the validators and cases |
| 4 | Deployment checkpoint, parity/latency table, one private A2A endpoint | Budget 10–120 s per small export, minutes for three-format trials, repeat Phase 3 before release |

### Phase 0 — drill isolation and calibrate the i5

Run the two `demo` commands above, then:

```powershell
& $py tests\test_scratch.py
& $py tests\test_frontend.py
& $py tests\test_swap.py
foreach ($n in 2,4,6) {
    & $py scripts\bench_scratch_cpu.py --profile small --threads $n --steps 20
}
& $py scripts\bench_scratch_cpu.py --profile small --threads 4 --steps 300 --target-tokens 102400000
& $py scripts\bench_scratch_cpu.py --profile small --threads 4 --decode-only
```

Use the winning thread count, not necessarily 4. Repeat long enough to see ≥10 minutes of sustained load, compare the last 50 updates and check Task Manager for paging. The [benchmark](../scripts/bench_scratch_cpu.py) runs real forward/backward, clipping and AdamW, excluding file I/O. A short Linux Xeon sanity check with two threads gave **3,031 targets/s, 37.9 decode tokens/s, 1,077 MiB peak** for small (20 updates), **1,337, 19.5, 1,232 MiB** for medium (8 updates, microbatch 2). These are not predictions of sustained i5 turbo. No need to have WSL, Iris Xe, IPEX or another model server running.

### Phase 1 — one real frontend experiment

Collect and split as in §6. The `prepare-frontend` command limits extensions to web code. Use `prepare-code` for web plus `.py`, `.pyi` and `.sql`. Check `train_files`/`val_files` and `train_tokens`/`val_tokens` in `meta.json`, plus the actual `vocab_size`; Byte BPE emits fewer than 4,096 entries on tiny samples. Use repeated templates only for Phase 0.

```powershell
& $py -m sllm scratch prepare-frontend --train-dir D:\approved\frontend\train `
    --val-dir D:\approved\frontend\val --out data\scratch\ui-v1 --vocab-size 4096
Get-Content data\scratch\ui-v1\meta.json
& $py -m sllm scratch train --data-dir data\scratch\ui-v1 --out models\ui-pilot.pt `
    --device cpu --threads 4 --profile small --block-size 256 --batch-size 4 --grad-accum 2 `
    --lr 0.0003 --warmup 300 --max-steps 10000 --eval-interval 500 --eval-iters 10 --save-interval 500
& $py -m sllm scratch sample --model models\ui-pilot-best.pt --temperature 0 `
    --max-new-tokens 32 'export function Button('
& $py -m sllm.swap score models\ui-pilot-best.pt D:\cases\ui-dev.jsonl --limit 32 --threads 4
```

The last line needs your development cases (format in Phase 3). A causal base completes source, not chat instructions. Don't switch to the project's general `chat`, `ingest`, top-level `train` or `export-gguf` paths. Compare at least 100 development slots against templates **before** moving on. Loss decreasing on its own is not sufficient.

### Phase 2 — choose one training strategy

**Recommended compromise if the pilot wins:** train a common model from random weights on the balanced, separately reviewed common training tree. This is a **new run**, not a free extension of the frontend pilot. Branch from the same base with one exact vocabulary. Keep the controller rule-based; the toy rule planner is implemented, the login recipe needs writing.

```powershell
& $py -m sllm scratch prepare-code --train-dir D:\approved\common\train `
    --val-dir D:\approved\common\val --out data\scratch\common-v1 --vocab-size 4096
& $py -m sllm scratch train --data-dir data\scratch\common-v1 --out models\common-v1.pt `
    --device cpu --threads 4 --profile small --block-size 256 --batch-size 4 --grad-accum 2 `
    --lr 0.0003 --warmup 1000 --max-steps 40000 --eval-interval 500 --eval-iters 10 --save-interval 500

# Select one reviewed slice. Repeat separately only for roles that need a model.
$domain = 'frontend'
& $py -m sllm scratch prepare-code --train-dir "D:\approved\$domain\train" `
    --val-dir "D:\approved\$domain\val" --out "data\scratch\$domain-v1" `
    --tokenizer data\scratch\common-v1\tokenizer.json
& $py -m sllm scratch train --data-dir "data\scratch\$domain-v1" --out "models\$domain-v1.pt" `
    --init-from models\common-v1-best.pt --device cpu --threads 4 --batch-size 4 --grad-accum 2 `
    --lr 0.0001 --warmup 300 --max-steps 10000 --eval-interval 500 --eval-iters 10 --save-interval 500
```

* `--init-from` reuses the architecture and weights of a trusted **scratch pretrain** checkpoint. It checks the entire tokenizer, not just its size. It starts a new optimizer, step 0, token count 0, LR schedule and validation baseline. Use a different `--out`. The common weights are not kept as a second inference model. Record the chosen base file's hash, corpus manifest, seed and configuration externally. Format checks do not prove provenance; load only your own trusted checkpoints.
* `--resume models\common-v1-latest.pt` instead continues an interrupted run. Repeat the same corpus, batch, seed, LR settings and **total** step target; use a full training checkpoint, not `.infer.pt`. Don't combine `--resume` and `--init-from`. A CPU CLI smoke test on synthetic mixed TSX/Python/SQL data used a 422-entry BPE, ran 3 common updates, then 1 DB update with the identical tokenizer. Base checksums were unchanged. This tested plumbing, not SQL ability.
* **Strict independent alternative:** skip the common run. Run the slice preparation with `--vocab-size 4096` **instead of** `--tokenizer`, and use the Phase 1 train command with its own data and output, `--profile small --seed 101 --lr 0.0003 --warmup 1000 --max-steps 50000`. Use fresh seeds and separate trees for subsequent roles, no checkpoint flags. You may also share your BPE without sharing weights. Don't compare per-token losses across different vocabularies.

### Phase 3 — harden the boundary and run a cheap screen

```powershell
& $py tests\test_swap.py
@'
{"id":"save","prefix":"<!-- Save -->\n<button","expected":" id=\"commit\">Save</button>","baseline":" id=\"commit\">Save</button>"}
{"id":"back","prefix":"<!-- Back -->\n<button","expected":" id=\"prev\">Back</button>","baseline":" id=\"commit\">Save</button>"}
'@ | Set-Content -Encoding utf8 outputs\demo-cases.jsonl
& $py -m sllm.swap score models\swap-demo\frontend.pt outputs\demo-cases.jsonl --limit 40 --threads 4
```

[Tests](../tests/test_swap.py) include two real training workers followed by four sequential inference workers, malformed/oversize/stale/wrong-plan summaries, wrong selectors, slot contention, a simulated timeout, and optional in-process A2A checks. The score smoke test should show **2/2 vs 1/2 by construction**. It demonstrates scoring, not a better model.

For **real** development cases use the same JSONL fields but unseen, independent prefixes with unambiguous next spans. Freeze each `baseline` prediction using **training-only** templates, frequent suffixes or a backoff 5-gram before looking at answers. Only `prefix` is encoded for the model. `score` runs one checkpoint per offline batch, greedy, with a fixed `--limit` (1–64), reports literal `output.startswith(expected)` hits, paired wins/losses, gain in percentage points and a token hash. It neither executes code nor notices trailing junk after a correct span. **Not functional pass@1.** Reject over-budget rows instead of silently truncating. Use batches of ≤500 rows, ≤16,384 characters/row, under the 30-minute worker timeout; split smaller for slow models. Refuse to ship until the independent checks in §8 exist.

### Phase 4 — deploy only after a measured comparison

```powershell
& $py -m pip install -r requirements-swap.txt
& $py -m pip check
& $py -m sllm.swap export models\swap-demo\frontend.pt models\swap-demo\testing.pt --ir --threads 4
& $py -m sllm.swap demo --runtime fp16 --label Back --threads 4
& $py -m sllm.swap demo --runtime int8 --label Save --threads 4
& $py tests\test_swap.py

# For a real pilot checkpoint from Phase 1, independently of the button demo:
& $py -m sllm.swap export models\ui-pilot-best.pt --ir --threads 4
foreach ($suffix in 'infer.pt','fp16.xml','int8.xml') {
    $file = "models\ui-pilot-best.$suffix"
    & $py -m sllm.swap bench $file --threads 4 --repeat 3
    & $py -m sllm.swap score $file D:\cases\ui-dev.jsonl --threads 4 --limit 32
}
```

`export` without `--ir` strips the optimizer into `.infer.pt` with just the scratch dependencies. With [the optional packages](../requirements-swap.txt) it also converts a batch-1, length 1…T last-logit graph to OpenVINO FP16-storage IR. After that worker exits, another reads the IR for NNCF `INT8_SYM` weight compression. Retain **all three** matching `.xml`, `.bin`, `.json` files per IR. Never mix tokenizers or stale exports. Test short, typical and boundary lengths, per-position logits/top-1 changes, stops, Unicode, functional pass rate and actual p95/RSS. The traced Python length guard isn't the runtime contract: enforce lengths before inference. Revert to FP32 if quality or latency regresses.

There is **no working scratch GGUF converter** here. For llama.cpp you'd first need a supported GPT-style graph and tensor layout, fused QKV/position/weight-tying mapping, byte-BPE merges and control IDs, then token/logit parity on unquantized output. Only after that compare Q5_K_M and Q4_K_M where supported. Do not rename a `.pt` or send it through the unrelated Hugging Face/LoRA exporter. Saving ~2 MiB over INT8 won't make a poor completer useful.

## 6. Data you can actually use

Prefer work you own and self-written examples, or code explicitly licensed for this use. The following are **candidates for file-level review**, not a blanket clearance, not preassembled datasets and not a promise of enough volume. Scope down to one stack; Python examples are alternatives to the TypeScript stack, not an instruction to learn everything.

| Slice | Review candidates and useful subsets |
|---|---|
| Frontend | [Preact](https://github.com/preactjs/preact/blob/main/LICENSE), [Radix Primitives](https://github.com/radix-ui/primitives/blob/main/LICENSE), [Bootstrap](https://github.com/twbs/bootstrap/blob/main/LICENSE) (MIT): components, props and source styles, not bundles or third-party icons. |
| Backend | [Fastify](https://github.com/fastify/fastify/blob/main/LICENSE), [Express](https://github.com/expressjs/express/blob/master/LICENSE) (MIT), [Flask](https://github.com/pallets/flask/blob/main/LICENSE.txt) (BSD-3-Clause): route examples, validators and tested handlers. |
| Database | Your known-good queries, schema and result fixtures; [Knex](https://github.com/knex/knex/blob/master/LICENSE), [SQLAlchemy](https://github.com/sqlalchemy/sqlalchemy/blob/main/LICENSE) (MIT). [PostgreSQL](https://github.com/postgres/postgres/blob/master/COPYRIGHT) has its own notice. Review it directly; don't mix PostgreSQL dialect into SQLite tasks indiscriminately. |
| Testing | Your passing and intentionally failing fixtures, [Vitest](https://github.com/vitest-dev/vitest/blob/main/LICENSE), [React Testing Library](https://github.com/testing-library/react-testing-library/blob/main/LICENSE), [pytest](https://github.com/pytest-dev/pytest/blob/main/LICENSE) (MIT): assertions, setup, user events. Avoid copied snapshots and vendored tests. |

1. Pin repository revisions. Keep a separate permission ledger: origin, repository/fork family, revision, relative file, raw digest, license/exception, permission basis, notice path and split. Retain attribution/NOTICE and check training, outputs and redistribution obligations. Exclude ambiguous rights, client code without approval, personal data, credentials, generated output and third-party assets. Public visibility isn't permission. Review outputs for reproduction.
2. **Split globally across all roles before BPE or branches** (e.g. 90/5/5 by family, not random lines). Group forks, versions and template variants. Suggested external near-dedupe: five-token shingles, 64-value MinHash signatures, SQLite-backed candidate buckets, exact Jaccard ≥0.85 check. Put the entire cluster in one split, including tests and implementation. Hold sealed tests outside both CLI input trees. The code only does exact per-preparation dedupe; it cannot detect leakage across preparations or automatically clear licenses.
3. **Budget unique code separately from sampled targets.** Seek 10–30M cleaned BPE tokens for one frontend pilot. For a later common model try 40–80M distinct training tokens at roughly 35% frontend, 30% backend/shared TS helpers, 15% DB, 20% tests. For each branch aim for 10–20M relevant distinct tokens where possible; stage ~80% specialist and 20% replay from the **training** side of common by actual token count. At 20.48M sampled targets that's ~16.4M specialist + 4.1M replay. There is no automatic mixture sampler here. Some overlap with common training is intended; log it. If you have only 500k SQL tokens, a 16M budget is ~32 effective passes. Reduce the budget or use a query template, not synthetic volume as a substitute for diversity.
4. **Bound memory.** Stage audited train and validation trees on D:. For larger sources stream file-by-file to ~32 MiB source shards/folders. No giant Python list. The prep code filters common dependencies, invalid UTF-8, binary/minified files, files over 128 KiB and lines over 2,048 characters. BOM removal and LF normalization precede SHA-256 dedupe in temporary SQLite, validation first. Fit byte BPE on ≤4 MiB of training documents in digest order or load the frozen local `tokenizer.json`. Check sample representativeness; all 256 bytes are seeded. Inspect round trips for whitespace, Unicode and identifiers. The tokenizer learns no information from held-out files.
5. One document at a time → token IDs + EOT → `uint16` train/val bins. `manifest.jsonl` stores path, normalized SHA, split, token offset and length. `meta.json` gives counts; use `train_bytes/train_tokens` rather than guessing. `np.memmap` reads random windows with replacement. 100M IDs = **200 MB**; at 2–4 source bytes/ID that's 200–400 MB of original text. Reserve several GB for staging and snapshots. One bin per split is sufficient; if independently packing shards, freeze BPE, dedupe globally and concatenate aligned ID streams per split with corrected offsets. The trainer does **not** accept a directory of unrelated token maps.

## 7. Model and memory budget

Use the [existing decoder](../src/sllm/scratch/model.py), not four unrelated architectures. A common shape makes time and quality comparisons interpretable. Each row below describes one network at a time.

| Role | Layers / width / heads / context / vocab | Training and scope |
|---|---|---|
| Toy frontend and toy testing | 3 / 192 / 3 / 64 / 28 or 26 chars | 1,352,640 / 1,352,256 parameters. Seeds 17/23, dropout 0, two padded examples, shifted targets, 60 AdamW steps at 0.001. |
| Frontend | 6 / 256 / 4 / 256 / 4,096 BPE | **5.85M**, 1–2.5k targets/s estimated. HTML or TSX attribute/prop completion, not page design. |
| Backend | Same small shape | Typed route registration/response mapping in one framework, not auth logic. |
| Database | Same small shape **only if it beats templates** | Single-dialect query fragment for a supplied schema, not arbitrary migrations. |
| Testing | Same small shape | One assertion using exact prior symbols, not a test strategy or correctness oracle. |
| Optional stretch for one proven role | 8 / 384 / 6 / 256 / 4,096 | 15.87M, ~300–900 targets/s estimated. Benchmark `--profile medium --batch-size 2` first. |

* Causal decoder, **full MHA** (64-wide heads), fused QKV, PyTorch scaled-dot-product attention, learned absolute positions, pre-LayerNorm and final LayerNorm, residuals, 4× tanh-approximate GELU MLP, tied embedding/output weights. Straightforward dense CPU kernels. No RoPE, GQA, sliding window or MoE machinery. At T256 a hypothetical full FP32 batch-one KV cache is `8LTd` bytes = **3 MiB** small or **6 MiB** medium. GQA savings there are tiny. Both current decoders recompute the prefix; adding a correct cache is more meaningful than shrinking an absent cache.
* With biases `P=L(12d²+13d)+d(V+T+2)`. FP32 AdamW training state is about `16P` bytes (weights, grads, two moments): **89.3 MiB** small, **242.1 MiB** medium. Resumable files are about `12P`. That's not process peak. Small microbatch 4 logits alone are **16 MiB**, potential attention scores **4 MiB/layer**, plus backward activations, temporary copies, Python, native libraries and mapped files.
* Use dropout 0.1, FP32 AdamW β=(0.9,0.95), decay 0.1, clip 1, linear warmup then cosine to 10%. Microbatch 4 × accumulation 2 × 256 = **2,048 targets/update**. Under pressure use 2 × 4 or 1 × 8. Use 2 × 4 for medium. Start budgeting 1–2 GiB for the training process; target <2.5 GiB, **stop near 3 GiB or on sustained paging**. Leave headroom within the 3.5–4 GB for the OS and native libraries. Don't run validators, training and service together. Use ordinary PyTorch CPU kernels/oneDNN where dispatched. Tiger Lake SIMD capability isn't sustained throughput, and the shared-memory Iris Xe is not extra RAM.

## 8. What counts as useful

The repository's top-level `eval` evaluates retrieval, not code correctness. Keep development cases separate from a sealed family-level test set. Use the same prompts and constraints for templates, a training-only backoff baseline, the common checkpoint and every branch/format. Avoid a weak baseline that just makes the model look good. Record checkpoint/manifest hashes, seeds, failures, timeouts, abstentions, latency and peak combined working set. Save raw outputs privately only when authorized.

| Test | CPU-only independent oracle |
|---|---|
| Frontend | Reassemble the file. `html-validate` plus `parse5` DOM/label checks, `css-tree` parser and property/value matches. `tsc --strict --noEmit` in pinned React fixtures. React Testing Library + Vitest + jsdom for label association, submit, error and success behavior. A forgiving parse alone isn't validity. |
| Backend | Fixed mock service, Fastify `inject()` or Flask test client: exact route, method, schema, status, malformed input and expected application behavior. No real accounts or production services. |
| DB | Isolated disposable SQLite fixtures: compare actual result rows and ordering against a reference across empty, duplicate, NULL and boundary cases. Require unchanged schema/data on read-only tasks. A parse is insufficient. |
| Testing | Candidate must pass on a known-good implementation **and** fail on a preselected behavior change. Measure fraction of independent changes detected and false failures on correct implementations. Never grade code solely with its own generated tests. |
| Planner | ≥100 labeled requests incl. ambiguous, unsupported and missing-field inputs. Exact recipe/domain/order, dependency validity, acceptance coverage, correct abstention, avoidable swaps and unnecessary retries. |
| Handoffs | Compare expected vs extracted vs projected vs used facts at every edge. Inject missing fields, stale run IDs, conflicting routes, wrong paths and over-budget evidence. Require **100% preservation of mandatory facts or explicit block**. Score first-pass transfer as well so blocking everything can't win. |
| Whole task | Run sealed requests from prompt to combined-tree checks. Count only satisfied original goals, no unintended writes and no human repair as success. Also record first-try rate, cap hits, wrong `done`, repair count, p50/p95 cold and warm-file-cache latency, peak RSS and number of live workers. |

Do generation first, wait for unload, then validate serially. Use a separate locked Node/TypeScript workspace and Python `sqlite3`/`pytest` where appropriate. Run generated programs and tests only in a disposable isolation boundary with no secrets, network or writable host checkout, strict time/memory limits and fixed dependencies. Never install packages requested by a model. If that isolation doesn't fit, do static checks only and mark behavioral results **unverified**.

**Metrics.** Report greedy pass@1 over all cases, then separately `any-of-3` with independent fixed seeds, e.g. temperature 0.6, top-p 0.95. With `n ≥ k` random samples, `c` passing, estimate `pass@k = 1 − C(n−c,k)/C(n,k)` per case, average over cases. Do not silently select a passing candidate and report it as greedy. Use fixed-window validation loss or bits per UTF-8 byte on identical text across vocabularies. At 15–50 generated tokens/s, 100 × 64 tokens costs ~2–7 min **warm**, three candidates ~6–21 min plus checks. A 100-job four-step PyTorch swap trial alone is roughly 15–58 min before validators.

**Proposed private shipping gates, not observed scores:**

* Each advertised skill: ≥100 fresh cases, ≥95% syntactically valid returned candidates, ≥80% coverage, ≥60% complete greedy functional success **over all cases**, ≥10 percentage points better than the strongest baseline. Count refusals on supported cases as misses. Inspect paired wins and uncertainty; increase sample size for close results.
* Planner: ≥95% exact supported recipe/order, no invalid dependency graph accepted, unsupported or ambiguous cases clarified instead of executed. Every damaged handoff rejected, ≥99% clean required-fact transfer on valid cases, zero silent critical-field substitutions. Pass at least 100 sequential swap/timeout/busy trials with no overlap, stranded live model or growing coordinator memory.
* Pipeline: ≥100 sealed in-scope jobs, ≥70% end-to-end verified goals without manual repair and ≥10 points over the template pipeline. **Zero false completion claims**, out-of-scope writes, unsafe executions or known data exposures. Component thresholds alone don't imply pipeline success. If the template already solves nearly everything, keep it.
* Target warm p95 ≤5 s for 64 output tokens, fresh-step p95 ≤8 s and four-step p95 ≤45 s **including the advertised checks**, combined service + worker peak <2 GiB. Quantization must not cost >2 points of functional success or introduce a new critical failure. Recheck the A2A client contract and overload behavior. **Until then advertise only the fixture, privately.**

## 9. A2A: expose the pipeline, not four servers

Use **one** Agent Card, one Uvicorn worker, a model-free controller and one checkout-wide slot. Four independent services make overlapping loads and fragmented verification easy. If callers later need single roles, add skills on the **same** controller, with the same limits. Don't let requests supply paths, executables or weight locations. One synchronous JSON reply is best for this fixture; never stream an unverified partial patch. For longer work add durable A2A `Task` state, idempotency, cancellation and optional step-level events before claiming those capabilities. A completed task would carry reviewed artifacts; blocked requests should ask for input, not report success.

The [A2A 1.0 HTTP+JSON binding](https://github.com/a2aproject/A2A/blob/v1.0.1/docs/specification.md) is the wire protocol. `a2a-sdk[http-server]==1.4.1`, Starlette 1.10.0 and Uvicorn 0.56.0 are package versions. The [fixture server](../src/sllm/swap/server.py) exposes discovery and synchronous `SendMessage` only. No auth, TLS, persistence, streaming, push, arbitrary code execution or project access. **For your local Windows shell, explicitly bind loopback** as below; `--url` advertises the base URL, it doesn't restrict network binding. Do not expose this demo on a LAN or public host.

```powershell
# After Phase 0 and optional dependencies. Use --runtime torch if you skipped IR export.
& $py -m sllm.swap serve --host 127.0.0.1 --port 8000 --url http://127.0.0.1:8000 --runtime int8 --threads 4
```

From another PowerShell window on that laptop:

```powershell
$base = 'http://127.0.0.1:8000'
$headers = @{'A2A-Version'='1.0'}
Invoke-RestMethod "$base/.well-known/agent-card.json" -Headers $headers
$body = @{message=@{messageId=[guid]::NewGuid().ToString(); role='ROLE_USER'; parts=@(
    @{mediaType='application/json'; data=@{op='fixture.button-test'; label='Back'}}
)}} | ConvertTo-Json -Depth 8 -Compress
Invoke-RestMethod "$base/message:send" -Method Post -Headers $headers `
    -ContentType 'application/a2a+json' -Body $body | ConvertTo-Json -Depth 16
```

`GET /.well-known/agent-card.json` advertises `supportedInterfaces` with `protocolBinding: HTTP+JSON`, `protocolVersion: "1.0"`, service URL, JSON modes and one skill. `POST /message:send` with `A2A-Version: 1.0`, `Content-Type: application/a2a+json` uses the A2A envelope; **your** schema is inside `Part.data`. Example request and successful in-process response. IDs, plan and chain digests vary per run; the verifier recomputes them from the job. The artifact digests below are the real SHA-256 values of those texts:

```json
{"message":{"messageId":"req-back-01","role":"ROLE_USER","parts":[{"mediaType":"application/json","data":{"op":"fixture.button-test","label":"Back"}}]},"configuration":{"acceptedOutputModes":["application/json"]}}
```

```json
{
  "message": {
    "messageId":"9d5cd5ba-62a6-4624-a982-917d443cacce", "contextId":"f28e331a-ebe6-4624-a982-917d443cacce", "role":"ROLE_AGENT",
    "parts":[{"mediaType":"application/json", "data":{
      "status":"verified_fixture",
      "handoffs":[
        {"schema":"handoff.v1", "step":"ui", "status":"verified_fixture", "next":"test",
         "planHash":"f7e3fd5e21ff450cfd68753fc5230236e1e3fe10f8c2ceb3417d696d6ff8afb6", "previousHash":null,
         "artifacts":[{"path":"Button.html", "op":"create", "text":"<button id=\"prev\">Back</button>", "sha256":"0682ccca06778d0b7ee5f9167bee74625e77f0025cae9ec2fee3187ac13f1a41"}],
         "facts":{"buttonId":"prev"}, "checks":["button label and stable id"], "assumptions":["fixture only; no code executed"], "openQuestions":[]},
        {"schema":"handoff.v1", "step":"test", "status":"verified_fixture", "next":null,
         "planHash":"f7e3fd5e21ff450cfd68753fc5230236e1e3fe10f8c2ceb3417d696d6ff8afb6", "previousHash":"f032a00995a69241304513327c012a621c779e15578f2aa0bcd3882d2e6c40ea",
         "artifacts":[{"path":"Button.test.js", "op":"create", "text":"assert.ok(ui(\"#prev\"));", "sha256":"929eb08f48c0aece61f7058b86cafbbfb060ca98057d3283df0ad70e23e0213c"}],
         "facts":{"buttonId":"prev"}, "checks":["selector matches generated id"], "assumptions":["fixture only; no code executed"], "openQuestions":[]}
      ]
    }}]
  }
}
```

One user data part only, `op=fixture.button-test`, label `Save` or `Back`, 8 KiB HTTP body cap. Other payloads are rejected. An occupied slot yields application data `{"status":"busy","retryable":true}`; worker failures return `failed` without leaking local stderr. There is no waiting model queue. In-process HTTPX/ASGI testing on Linux returned HTTP 200 for both valid labels and 400 for an invalid payload. The test coordinator peaked around **54 MiB** without importing PyTorch, OpenVINO or NNCF. This is **not** a network deployment or full conformance test. For remote use first add authenticated TLS, admission control, request IDs, deadlines, cancellation handling and isolated validators. Avoid logging source or secrets.

**No tool tokens required.** A2A is handled by code outside the model. The tokenizer reserves EOT and three FIM markers; only EOT is inserted now. Literal marker text in code is not a tool instruction. Don't advertise infill, review, file operations or tool calls merely by reserving IDs. If later justified, train explicit call/result examples on your own corpus, constrain decoding and validate the schema against an allowlist outside the model. Keep the same 192 + 64 budget and no implicit message history. A future `coding.pipeline` operation should accept an approved recipe, typed fields and bounded snippets, never an arbitrary command; return verified patches/checks, `needs_input` or an honest failure.

## If I were you, here's exactly what I'd do first this week

On day one I'd run `demo --train`, `demo --label Back` and the 2/4/6-thread benchmark on AC, then record sustained tokens/s, peak RAM and actual cold-start cost. On days two and three I'd pick **one** TSX prop or form-control completion, freeze 100 development cases plus a separate sealed set, build the best snippet baseline I can and audit my own code. If I have enough distinct permitted data, I'd fit the 4,096-entry BPE and give the 5.85M frontend pilot **one night** for 10,000 updates. On days five to seven I'd compare the same prefixes and independent functional checks. If the data isn't ready or the pilot doesn't clearly beat templates, I'd keep the deterministic scaffold and improve the cases or data. I would not spend this week training three more models, a neural planner or exposing a public endpoint.
