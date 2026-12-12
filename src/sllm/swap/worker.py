"""Single-use CPU subprocess. Stdout is reserved for one JSON result."""

from __future__ import annotations

import json
import sys
from contextlib import redirect_stdout
from pathlib import Path
from time import perf_counter_ns

from sllm.scratch.resources import peak_mib
from sllm.scratch.tokenizer import CharTokenizer, tokenizer_from_dict
from sllm.swap.fixture import canonical, digest, examples, handoff, prompt
from sllm.swap.scoring import score_prefixes


def _train(path: Path, domain: str, threads: int) -> dict:
    """Overfit two known examples from random weights. Not a quality evaluation."""
    import torch
    from torch.nn.utils.rnn import pad_sequence

    from sllm.scratch.model import GPT, GPTConfig, save_checkpoint

    torch.set_num_threads(threads)
    torch.manual_seed({"frontend": 17, "testing": 23}[domain])
    pairs = examples(domain)
    tok = CharTokenizer("".join(x + y for x, y in pairs))
    rows = [tok.encode(x + y, add_eot=True) for x, y in pairs]
    x = pad_sequence(
        [torch.tensor(r[:-1]) for r in rows], batch_first=True, padding_value=tok.eot_id
    )
    y = pad_sequence([torch.tensor(r[1:]) for r in rows], batch_first=True, padding_value=-100)
    model = GPT(
        GPTConfig(tok.vocab_size, block_size=64, n_layer=3, n_head=3, n_embd=192, dropout=0)
    )
    optimizer = model.configure_optimizers(learning_rate=0.001)
    for _ in range(60):
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    save_checkpoint(path, model, tok, step=60, stage=f"fixture-{domain}")
    return {"domain": domain, "params": model.num_parameters(), "loss": loss.item()}


def _export(path: Path, threads: int, ir: bool) -> dict:
    import torch

    from sllm.scratch.model import load_checkpoint, save_checkpoint

    torch.set_num_threads(threads)
    model, tok, payload = load_checkpoint(path, device="cpu")
    out = path.with_suffix(".infer.pt")
    save_checkpoint(out, model, tok, payload["step"], payload["val_loss"], payload["stage"])
    del payload
    files = [out]
    if ir:
        import openvino as ov

        class LastLogits(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model = model

            def forward(self, ids):
                return self.model(ids)[0][:, -1, :]

        context = model.config.block_size
        with torch.no_grad():
            graph = ov.convert_model(
                LastLogits().eval(),
                example_input=torch.zeros((1, min(8, context)), dtype=torch.long),
                input=[ov.PartialShape([1, ov.Dimension(1, context)])],
            )
            xml = path.with_suffix(".fp16.xml")
            ov.save_model(graph, xml, compress_to_fp16=True)
        xml.with_suffix(".json").write_text(
            canonical({"context": context, "tokenizer": tok.to_dict()}), encoding="utf-8"
        )
        files.extend([xml, xml.with_suffix(".bin"), xml.with_suffix(".json")])
    return {"bytes": {f.name: f.stat().st_size for f in files}}


def _compress(path: Path) -> dict:
    import shutil

    import nncf
    import openvino as ov

    src = path.with_suffix(".fp16.xml")
    xml = path.with_suffix(".int8.xml")
    graph = ov.Core().read_model(src)
    graph = nncf.compress_weights(graph, mode=nncf.CompressWeightsMode.INT8_SYM)
    ov.save_model(graph, xml, compress_to_fp16=False)
    shutil.copyfile(src.with_suffix(".json"), xml.with_suffix(".json"))
    files = [xml, xml.with_suffix(".bin"), xml.with_suffix(".json")]
    return {"bytes": {f.name: f.stat().st_size for f in files}}


def _load_pt(path: Path, threads: int):
    import torch

    from sllm.scratch.model import generate, load_checkpoint

    torch.set_num_threads(threads)
    ready = perf_counter_ns()
    model, tok, payload = load_checkpoint(path, device="cpu")
    del payload

    def stream(ids, limit):
        with torch.inference_mode():
            yield from generate(model, torch.tensor([ids]), limit, temperature=0)

    return ready, tok, model.config.block_size, stream


def _load_ir(path: Path, threads: int):
    import numpy as np
    import openvino as ov

    ready = perf_counter_ns()
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    tok = tokenizer_from_dict(meta["tokenizer"])
    model = ov.Core().compile_model(
        path,
        "CPU",
        {
            "INFERENCE_NUM_THREADS": threads,
            "NUM_STREAMS": 1,
            "INFERENCE_PRECISION_HINT": "f32",
        },
    )

    def stream(ids, limit):
        tokens = list(ids)
        for _ in range(limit):
            logits = model(np.asarray([tokens], dtype=np.int64))[0]
            token = int(logits[0].argmax())
            yield token
            tokens.append(token)

    return ready, tok, meta["context"], stream


def _infer(path: Path, request: dict, start: int) -> dict:
    bench = request["op"] == "bench"
    load = _load_ir if path.suffix == ".xml" else _load_pt
    ready, tok, context, stream = load(path, request["threads"])
    loaded = perf_counter_ns()
    if request["op"] == "score":
        return score_prefixes(Path(request["cases"]), tok, context, stream, request["limit"])
    if bench:
        # Synthetic, deterministic, fixed-length work regardless of sampled EOT.
        limit = min(64, context // 4)
        ids = [i % tok.vocab_size for i in range(min(context, 256) - limit)]
    else:
        limit = request["limit"]
        job, index, previous = request["job"], request["index"], request["previous"]
        prefix = prompt(job, index, previous)
        ids = tok.encode(prefix)
        if tok.decode(ids) != prefix:
            raise ValueError("Prefix cannot round-trip with this tokenizer")
    if not ids or not 1 <= limit <= 64 or len(ids) + limit > context:
        raise ValueError("Request exceeds the model context or token budget")
    tokens = stream(ids, limit)
    output = [next(tokens)]
    first = perf_counter_ns()
    while len(output) < limit and (bench or output[-1] != tok.eot_id):
        output.append(next(tokens))
    end = perf_counter_ns()
    result = {
        "inputTokens": len(ids),
        "generatedTokens": len(output),
        "ms": {
            "imports": (ready - start) / 1e6,
            "load": (loaded - ready) / 1e6,
            "prompt_first": (first - loaded) / 1e6,
            "decode_rest": (end - first) / 1e6,
        },
    }
    if bench:
        result["tokenHash"] = digest(json.dumps(output))
    else:
        if output[-1] != tok.eot_id:
            raise ValueError("Incomplete fixture: hit the output limit without EOT")
        text = tok.decode(output[:-1])
        if tok.encode(text) != output[:-1]:
            raise ValueError("Unexpected control or unknown token in fixture output")
        if index == 0:
            text = "<button" + text  # Restore the partial tag supplied in the prompt.
        result["handoff"] = handoff(job, index, text, previous)
        result["ms"]["summary"] = (perf_counter_ns() - end) / 1e6
    return result


def main() -> None:
    start = perf_counter_ns()
    request = json.load(sys.stdin)
    path = Path(request["model"])
    threads = request["threads"]
    with redirect_stdout(sys.stderr):
        op = request["op"]
        if op == "train":
            result = _train(path, request["domain"], threads)
        elif op == "export":
            result = _export(path, threads, request["ir"])
        elif op == "compress":
            result = _compress(path)
        elif op in ("infer", "bench", "score"):
            result = _infer(path, request, start)
        else:
            raise ValueError("Unknown worker operation")
        result["peakMiB"] = round(peak_mib(), 1)
        result["start_ns"] = start
        result["finish_ns"] = perf_counter_ns()
    print(canonical(result), flush=True)


if __name__ == "__main__":
    main()
