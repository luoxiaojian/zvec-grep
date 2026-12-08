"""Opt-in, synthetic native smoke. The first invocation can fetch the local model."""

import json
import os
import tempfile
import unittest
from unittest.mock import patch

from bench import ARTIFACTS, HERE
from session_client import ZgClient


class NativeTest(unittest.TestCase):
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
                       "u", session_key="session_1")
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
