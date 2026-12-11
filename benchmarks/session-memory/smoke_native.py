"""Opt-in, synthetic native smoke. The first invocation can fetch the local model."""

import json
import os
import tempfile
import unittest
from unittest.mock import patch

from bench import ARTIFACTS, HERE
from session_client import ZgClient


class NativeTest(unittest.TestCase):
    def test_locomo_returns_twenty_full_blocks_over_24_kib(self):
        binary = os.environ.get("ZG_BIN", str(HERE.parents[1] / "rust/target/release/zg"))
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
            os.environ, ZG_SESSION_DIR=tmp, ZG_BIN=binary, ZG_BENCH_HOME=str(ARTIFACTS / "zg-home")
        ):
            client = ZgClient()
            # Each complete utterance fits its own block and no two fit together.
            turns = [dict(name="Ann", content=f"Stop {i}: " + "We saw a green bicycle. " * 58)
                     for i in range(21)]
            client.add(turns, "u", session_key="session_1")
            context = client.search("Where was the green bicycle?", "u", 20)
            trace = json.loads((client.root / "retrieval.jsonl").read_text())
            candidates = sorted(trace["search"]["candidates"], key=lambda c: c["packing_rank"])
            hits = trace["delivery"]["hits"]
            self.assertEqual(len(candidates), 21)
            self.assertEqual([h["evidence"] for h in hits], [c["evidence"] for c in candidates[:20]])
            lines = context.splitlines()
            self.assertGreater(len(context.encode()), 24_576)
            self.assertEqual(len(set(lines)), 20)
            self.assertLessEqual(set(lines), {"Ann: " + turn["content"] for turn in turns})

    def test_hybrid_fetch_and_cleanup(self):
        binary = os.environ.get("ZG_BIN", str(HERE.parents[1] / "rust/target/release/zg"))
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
            os.environ, ZG_SESSION_DIR=tmp, ZG_BIN=binary, ZG_BENCH_HOME=str(ARTIFACTS / "zg-home")
        ):
            client = ZgClient()
            text = "My refrigerator has a green sticker.\n" + (
                "More words about the sticker on my refrigerator.\n" * 200
            ) + "tail-marker"
            client.add([{"role": "user", "content": text},
                        {"role": "user", "content": "My sister adopted a puppy named Orion."}],
                       "u", session_key="u_lme_exper_session_1")
            first = client.search("Which sticker is on my refrigerator?", "u", 20)
            second = client.search("Orion puppy", "u", 20)
            self.assertIn(text, first)
            self.assertEqual(first.count("tail-marker"), 1)
            self.assertIn("Orion", second)
            trace = (client.root / "retrieval.jsonl").read_text().splitlines()
            cold, warm = map(json.loads, trace)
            self.assertGreater(cold["build_s"], 0)
            self.assertEqual(warm["build_s"], 0)
            client.delete("u")
            self.assertFalse(client._store("u").exists())

    def test_locomo_session_snapshot(self):
        binary = os.environ.get("ZG_BIN", str(HERE.parents[1] / "rust/target/release/zg"))
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
            os.environ, ZG_SESSION_DIR=tmp, ZG_BIN=binary, ZG_BENCH_HOME=str(ARTIFACTS / "zg-home")
        ):
            client = ZgClient()
            turns = [dict(name="Ann", content="Ann: Which color is your bicycle?"),
                     dict(name="Bo", content="Bo: Silver. [image: bike near a tree]")]
            # The dataset normally passes a role too. Named turns need only their names.
            client.add(turns, "u", session_key="session_1")
            client.add(turns, "u", session_key="session_1")
            client.add([*turns, dict(name="Bo", content="Bo: It cost thirty dollars.")],
                       "u", session_key="session_1")
            ctx = ZgClient().search("bicycle", "u", 20)
            self.assertIn("Ann: Which color is your bicycle?\nBo: Silver. [image: bike near a tree]\nBo: It cost thirty dollars.", ctx)
            self.assertEqual(ctx.count("Which color"), 1)
            writes = [json.loads(line)["receipt"] for line in
                      (client.root / "ingestion.jsonl").read_text().splitlines()]
            self.assertEqual(writes[0]["snapshot"], writes[1]["snapshot"])
            self.assertGreater(writes[2]["snapshot"], writes[1]["snapshot"])
            trace = json.loads((client.root / "retrieval.jsonl").read_text())
            self.assertEqual(len(trace["delivery"]["hits"]), 1)
            self.assertEqual(trace["search"]["snapshot"], writes[2]["snapshot"])
