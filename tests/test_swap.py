"""Run with python tests/test_swap.py. No corpus, weights or network required."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sllm.scratch.tokenizer import CharTokenizer
from sllm.swap import pipeline
from sllm.swap.fixture import canonical, digest, handoff, plan, prompt, verify_handoff
from sllm.swap.scoring import score_prefixes


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.job = plan("Save")
        self.ui = handoff(self.job, 0, '<button id="commit">Save</button>', None)

    def test_plan_and_selector(self):
        self.assertEqual([s["domain"] for s in self.job["steps"]], ["frontend", "testing"])
        self.assertEqual(prompt(self.job, 1, self.ui), "// id=commit\n")
        with self.assertRaises(ValueError):
            plan("Arbitrary instruction")
        with self.assertRaises(ValueError):
            handoff(self.job, 1, 'assert.ok(ui("#prev"));', self.ui)

    def test_no_drift_or_cross_plan_replay(self):
        for key, value in (
            ("status", "done"),
            ("step", "new"),
            ("facts", {"buttonId": "other"}),
            ("checks", []),
            ("openQuestions", ["what?"]),
            ("previousHash", "changed"),
            ("next", "backend"),
            ("unexpected", True),
            ("artifacts", []),
            ("text", "X" * 4097),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                prompt(self.job, 1, {**self.ui, key: value})
        for label in ("Back", "Save"):  # Even the same goal must use this run's envelope.
            with self.assertRaises(ValueError):
                prompt(plan(label), 1, self.ui)
        with self.assertRaises(ValueError):
            prompt(self.job, 1, None)
        self.ui["artifacts"][0]["path"] = "unapproved.tsx"
        with self.assertRaises(ValueError):
            prompt(self.job, 1, self.ui)

    def test_failure_short_circuits_and_releases_slot(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(pipeline, "SLOT", Path(tmp) / "lock"),
        ):
            with pipeline.single_slot(), self.assertRaises(pipeline.Busy):
                pipeline.run("Back")
            with patch.object(pipeline, "_worker", return_value={"handoff": {}}) as worker:
                with self.assertRaises(ValueError):
                    pipeline.run("Save")
                self.assertEqual(worker.call_count, 1)
            self.assertFalse(pipeline.SLOT.exists())

    def test_timeout_reaps_child(self):
        with patch.object(subprocess, "Popen") as popen:
            child = popen.return_value.__enter__.return_value
            child.communicate.side_effect = subprocess.TimeoutExpired("worker", 1)
            child.poll.return_value = None
            with self.assertRaises(subprocess.TimeoutExpired):
                pipeline._worker("bench", Path("unused"), threads=1, timeout=1)
            child.kill.assert_called_once()
            child.wait.assert_called_once()


class ScoreTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.file = Path(directory.name) / "cases.jsonl"
        self.tok = CharTokenizer("abcdef")
        self.row = {"id": "one", "prefix": "ab", "expected": "c", "baseline": "a"}

    def test_paired_greedy_hits_ignore_text_after_expected_span(self):
        other = {**self.row, "id": "two", "prefix": "b", "expected": "a"}
        self.file.write_text(canonical(self.row) + "\n" + canonical(other))
        prompts = []

        def stream(ids, limit):
            prompts.append((self.tok.decode(ids), limit))
            yield from self.tok.encode("cd", add_eot=True)

        result = score_prefixes(self.file, self.tok, 8, stream, 3)
        self.assertEqual(prompts, [("ab", 3), ("b", 3)])
        self.assertEqual(result["wins"], ["one"])
        self.assertEqual(result["losses"], ["two"])
        self.assertEqual(result["gainPercentagePoints"], 0)

    def test_invalid_or_truncated_cases_fail_the_batch(self):
        for changed in (
            {"expected": ""},
            {"prefix": "a" * 6},
            {"expected": "abcd"},
            {"extra": True},
        ):
            self.file.write_text(canonical({**self.row, **changed}))
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                score_prefixes(self.file, self.tok, 8, lambda ids, n: iter([]), 3)


class SwapIntegration(unittest.TestCase):
    def test_run_two_real_specialists(self):
        spawned = []
        start_process = subprocess.Popen

        def start(*args, **kwargs):
            self.assertTrue(all(child.returncode is not None for child in spawned))
            child = start_process(*args, **kwargs)
            spawned.append(child)
            return child

        with tempfile.TemporaryDirectory() as tmp, patch.object(subprocess, "Popen", start):
            for label, key in (("Save", "commit"), ("Back", "prev")):
                report = pipeline.run(label, Path(tmp), threads=2, train=label == "Save")
                self.assertEqual(report["status"], "verified_fixture")
                first, last = report["steps"]
                for step in (first, last):
                    self.assertNotEqual(step["pid"], os.getpid())
                    self.assertGreater(step["ms"]["load"], 0)
                    self.assertLessEqual(step["inputTokens"] + step["generatedTokens"], 64)
                ui, test = first["handoff"], last["handoff"]
                self.assertEqual(verify_handoff(report["plan"], 1, test, ui), key)
                self.assertEqual(test["previousHash"], digest(canonical(ui)))
                self.assertIn(f'"#{key}"', test["artifacts"][0]["text"])
            self.assertEqual(len(spawned), 6)  # Two training and four inference processes.
            self.assertTrue(all(child.returncode == 0 for child in spawned))


@unittest.skipUnless(
    importlib.util.find_spec("a2a"), "Optional requirements-swap.txt not installed"
)
class A2AFixtureTests(unittest.IsolatedAsyncioTestCase):
    async def test_agent_card_and_request(self):
        import httpx

        from sllm.swap import server

        base = "https://fixture.example"
        app = server.create_app(base, Path("unused"), 2, "torch")
        transport = httpx.ASGITransport(app=app)
        headers = {"A2A-Version": "1.0", "Content-Type": "application/a2a+json"}
        message = {
            "messageId": "case-1",
            "role": "ROLE_USER",
            "parts": [
                {
                    "mediaType": "application/json",
                    "data": {"op": "fixture.button-test", "label": "Back"},
                }
            ],
        }
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(transport=transport, base_url=base) as client,
        ):
            card = (await client.get("/.well-known/agent-card.json")).json()
            self.assertEqual(card["supportedInterfaces"][0]["protocolBinding"], "HTTP+JSON")
            self.assertEqual([s["id"] for s in card["skills"]], ["fixture.button-test"])
            with patch.object(server, "run", side_effect=pipeline.Busy) as execute:
                response = await client.post(
                    "/message:send", json={"message": message}, headers=headers
                )
                self.assertEqual(response.json()["message"]["parts"][0]["data"]["status"], "busy")
                execute.assert_called_once_with("Back", Path("unused"), 2, "torch")
                message["parts"][0]["data"]["model"] = "unapproved"
                message["messageId"] = "case-2"
                response = await client.post(
                    "/message:send", json={"message": message}, headers=headers
                )
                self.assertEqual(response.status_code, 400)
                self.assertEqual(execute.call_count, 1)


if __name__ == "__main__":
    unittest.main()
