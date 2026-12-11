"""Offline contract checks. No dataset, real zg process, service, or model."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from argparse import Namespace
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import Mock, patch

import bench
from session_client import RecentClient, ZgClient, parse_hits

FIRST = "s000001-m000000.txt"
SECOND = "s000001-m000001.txt"
MESSAGES = [
    {"role": "user", "content": "first\n完整原文", "has_answer": "never index"},
    {"role": "assistant", "content": "second"},
]


def index_result(count):
    stats = dict(files_scanned=count, files_failed=0, files_pending=0,
                 skipped_counts=dict(binary=0, empty=0, too_large=0, unsupported=0))
    return subprocess.CompletedProcess([], 0, "", "Index diagnostics: " + json.dumps(stats))


def search_result(*names):
    output = "\n".join(f"#{i} {name}:1-2\n  1: preview…" for i, name in enumerate(names, 1))
    return subprocess.CompletedProcess([], 0, output or "No matches.\n", "")


class LocalTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        env = patch.dict(os.environ, ZG_SESSION_DIR=tmp.name, ZG_BIN="/mock/zg",
                         ZG_BENCH_HOME=str(self.root / "home"), ANSWER_API_KEY="hidden")
        env.start()
        self.addCleanup(env.stop)

    def test_recent_order_and_isolation_across_clients(self):
        client = RecentClient()
        client.add(MESSAGES, "../alice", session_key="session_1")
        client.add(MESSAGES, "../alice", session_key="session_1")  # retry
        client.add([{"role": "user", "content": "third"}], "../alice", session_key="session_10")
        client.add(MESSAGES, "bob", session_key="session_1")
        self.assertEqual(RecentClient().search("first", "../alice", 2),
                         "assistant: second\nuser: third")
        client.delete("../alice")
        client.delete("../alice")
        with self.assertRaises(RuntimeError):
            client.search("deleted", "../alice", 1)
        self.assertEqual(client.search("anything", "bob", 2),
                         "user: first\n完整原文\nassistant: second")

    @patch("session_client.subprocess.run")
    def test_native_order_fetch_dedup_and_lazy_index(self, run):
        client = ZgClient()
        client.add(MESSAGES, "u", session_key="u_lme_exper_session_1")
        run.side_effect = [index_result(2), search_result(SECOND, SECOND, FIRST),
                           search_result(), index_result(3), search_result(FIRST)]
        self.assertEqual(client.search("--index", "u", 3),
                         "assistant: second\nuser: first\n完整原文")
        self.assertEqual(ZgClient().search("empty", "u", 1), "")
        client.add(MESSAGES[:1], "u", session_key="session_2")
        client.search("first", "u", 1)
        self.assertEqual(run.call_count, 5)
        build, search = run.call_args_list[:2]
        self.assertIn("--index", build.args[0])
        self.assertIn(bench.EMBEDDING, build.args[0])
        self.assertIn("--hybrid=--index", search.args[0])
        self.assertNotIn("ANSWER_API_KEY", search.kwargs["env"])
        self.assertTrue(all(p.suffix == ".txt" for p in search.kwargs["cwd"].iterdir()))
        trace = json.loads((self.root / "retrieval.jsonl").read_text().splitlines()[0])
        self.assertEqual(trace["native_hits"], [SECOND, SECOND, FIRST])
        self.assertEqual(trace["selected"], [SECOND, FIRST])

    def test_unexpected_output_fails_closed(self):
        for text in ("", "No searchable files.", "#1 ../secret:1-2", "#2 " + FIRST + ":1-1",
                     "#1 " + FIRST + ":9-2", "warning\nNo matches."):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_hits(text, 1)
        self.assertEqual(parse_hits(f"#1 {FIRST}:1-2\n  2: #2 ../secret:1-1\n", 1), [FIRST])

    @patch("session_client.subprocess.run")
    def test_failed_or_incomplete_index_never_becomes_a_miss(self, run):
        client = ZgClient()
        client.add(MESSAGES, "u", session_key="u_lme_exper_session_1")
        skipped = index_result(2)
        skipped.stderr = skipped.stderr.replace('"binary": 0', '"binary": 1')
        pending = index_result(2)
        pending.stderr = pending.stderr.replace('"files_pending": 0', '"files_pending": 1')
        run.side_effect = [index_result(1), skipped, pending, subprocess.CompletedProcess([], 1, "", "failed")]
        for _ in range(4):
            with self.assertRaises(RuntimeError):
                client.search("test", "u", 5)

    def test_runner_phase_guards(self):
        for suite in bench.DATA:
            cmd = bench.command("retrieve", suite, "zg", "v1", "fake.env")
            self.assertEqual(cmd[-2:], ["--to-step", "2"])
            self.assertEqual("--streaming" in cmd, suite == "lme")
            paid = bench.command("answer", suite, "zg", "v1", "fake.env")
            self.assertEqual(paid[-4:], ["--from-step", "3", "--to-step", "6"])

    def test_runner_checks_inputs_and_reuses_retrieval(self):
        env = self.root / ".env"
        env.write_text("")
        args = Namespace(suite="lme", backend="recent", version="mock", phase="retrieve", env=env)
        data = self.root / bench.DATA["lme"]
        data.parent.mkdir(parents=True)
        data.write_text("[]")
        with patch.object(bench, "OMNI", self.root), patch.object(bench, "check_harness"), \
                patch("bench.subprocess.run") as invoke:
            bench.run(args)
            self.assertEqual(invoke.call_args.args[0][-2:], ["--to-step", "2"])
            with self.assertRaises(SystemExit):
                bench.run(args)
            args.phase = "answer"
            with self.assertRaisesRegex(SystemExit, "ANSWER_API_KEY"):
                bench.run(args)
            env.write_text("\n".join(f"{stage}_{key}=MOCK_{key}" for stage in ("ANSWER", "EVAL")
                                     for key in ("MODEL", "BASE_URL", "API_KEY")))
            with self.assertRaisesRegex(SystemExit, "retrieval first"):
                bench.run(args)
            out = self.root / "results/lme/recent-mock"
            (out / ".step_2_done").touch()
            data.write_text("[{}]")
            with self.assertRaisesRegex(SystemExit, "inputs changed"):
                bench.run(args)
            data.write_text("[]")
            bench.run(args)
            self.assertEqual(invoke.call_count, 2)
            self.assertTrue((out / ".answer_complete").exists())
            self.assertNotIn("MOCK_API_KEY", (out / "answer.json").read_text())
            self.assertIn("MOCK_MODEL", (out / "answer.json").read_text())

    def test_replay_requires_no_key_and_rejects_changes_before_answer(self):
        data = self.root / bench.DATA["lme"]
        data.parent.mkdir(parents=True)
        data.write_text("[]")
        out = self.root / "results/lme/cachly-mock"
        env = self.root / ".env"
        env.write_text("\n".join(f"{stage}_{key}=mock" for stage in ("ANSWER", "EVAL")
                                 for key in ("MODEL", "BASE_URL", "API_KEY")))
        args = Namespace(suite="lme", backend="cachly", version="mock", phase="answer", env=env)
        with (patch.object(bench, "OMNI", self.root), patch.object(bench, "check_harness"),
              patch("bench.prepare_archive"), patch("bench.validate_archive", return_value=b"{}"),
              patch("bench.subprocess.run") as invoke):
            bench.replay("lme")
            self.assertFalse(out.exists())
            bench.replay("lme", "mock")
            self.assertTrue((out / ".step_2_done").exists())
            with self.assertRaisesRegex(SystemExit, "already exist"):
                bench.replay("lme", "mock")
            search = out / "cachly_lme_search_results.json"
            search.write_text("tampered")
            with self.assertRaisesRegex(SystemExit, "Replay data changed"):
                bench.run(args)
            invoke.assert_not_called()
            search.write_bytes(b"{}")
            invoke.side_effect = subprocess.CalledProcessError(1, "mock")
            with self.assertRaises(subprocess.CalledProcessError):
                bench.run(args)
            self.assertFalse((out / ".answer_complete").exists())
            self.assertEqual(invoke.call_args.args[0][-4:], ["--from-step", "3", "--to-step", "6"])
            with self.assertRaisesRegex(SystemExit, "already attempted"):
                bench.run(args)

    def test_compare_requires_matching_models_and_full_coverage(self):
        for backend in ("recent", "zg", "cachly"):
            out = self.root / "results/locomo" / f"{backend}-mock"
            out.mkdir(parents=True)
            (out / ".answer_complete").touch()
            config = {k: "same" for k in bench.PROTOCOL}
            config.update(answer_model="a", judge_model="b",
                          retrieval="replay" if backend == "cachly" else "live")
            (out / "answer.json").write_text(json.dumps(config))
            usage = dict(modules={"ANSWER": dict(call_count=1540, prompt_tokens=15400)})
            (out / "token_usage_answer.json").write_text(json.dumps(usage))
            grades = dict(category_scores={"1": {"total": 1540}},
                          metrics={"llm_judge_score": 0.50, "context_tokens": 70})
            path = out / f"{backend}_locomo_grades.json"
            path.write_text(json.dumps(grades))
        with patch.object(bench, "OMNI", self.root), patch("builtins.print") as emit:
            bench.compare("locomo", "mock", True)
            self.assertIn("cachly-replay\t1540\t50.00%\t70.0\t10.0", emit.call_args.args[0])
            grades["category_scores"]["1"]["total"] = 1539
            path.write_text(json.dumps(grades))
            with self.assertRaisesRegex(SystemExit, "Incomplete coverage"):
                bench.compare("locomo", "mock", True)
            config["judge_model"] = "different"
            (out / "answer.json").write_text(json.dumps(config))
            with self.assertRaisesRegex(SystemExit, "Incompatible"):
                bench.compare("locomo", "mock", True)


class HarnessTest(unittest.TestCase):
    """Exercise the actual pinned ingestion, lookup, and memory-client entry points."""

    @classmethod
    def setUpClass(cls):
        bench.check_harness()
        sys.path.insert(0, str(bench.OMNI / "scripts"))
        from client_factory import create_client
        cls.client = staticmethod(create_client)

    def test_shell_routes_only_expected_steps_and_omits_secrets(self):
        # Copy just the shell drivers. Their Python targets do not exist here.
        for suite in bench.DATA:
            with self.subTest(suite=suite), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / "scripts").mkdir()
                for script in ("_experiment_utils.sh", f"run_{suite}_eval.sh"):
                    shutil.copy(bench.OMNI / "scripts" / script, root / "scripts")
                (root / "python").write_text('#!/bin/sh\necho "$1" >> calls\n')
                (root / "python").chmod(0o700)
                env_file = root / ".env"
                env_file.write_text("ANSWER_MODEL=mock\nANSWER_API_KEY = secret\nCACHLY_AML_KEY=secret\n")
                env = dict(os.environ, PATH=f"{root}:{os.environ['PATH']}")
                for phase in ("retrieve", "answer"):
                    cmd = bench.command(phase, suite, "zg", "mock", env_file)
                    subprocess.run(cmd, cwd=root, env=env, check=True, capture_output=True)
                    calls = (root / "calls").read_text().splitlines()
                    if phase == "retrieve":
                        self.assertEqual(len(calls), 1 if suite == "lme" else 2)
                        self.assertFalse(any("responses" in c or "_eval" in c for c in calls))
                    else:
                        self.assertTrue(calls[-4].endswith("_responses.py"))
                        self.assertTrue(calls[-1].endswith("_report.py"))
                    snapshot = root / f"results/{suite}/zg-mock/snapshot_eval.env"
                    self.assertEqual(snapshot.read_text(), "ANSWER_MODEL=mock\n")

    def test_dispatch_with_synthetic_records(self):
        from locomo.locomo_ingestion import ingest_session as add_pair
        from locomo.locomo_search import search_query
        from longmemeval.lme_ingestion import ingest_session as add_lme
        from utils.search_helpers import dispatch_search

        metadata = dict(conv_idx=0, session_date="1:56 pm on 8 May, 2023",
                        session_key="session_1", speaker_a="Ann", speaker_b="Bo",
                        speaker_a_user_id="a", speaker_b_user_id="b")
        pair = [dict(speaker="Ann", text="hi"), dict(speaker="Bo", text="see", blip_caption="cat")]
        for backend in ("recent", "zg"):
            with self.subTest(backend=backend), tempfile.TemporaryDirectory() as tmp, \
                    patch.dict(os.environ, ZG_SESSION_DIR=tmp), \
                    patch("client_factory.session_client.ZgClient._run") as native, \
                    patch("client_factory.session_client.ZgClient._history") as history:
                native.side_effect = [index_result(2), search_result(FIRST, SECOND)]
                body = "[2023-05-08T13:56:00+00:00] Ann: hi\nBo: see [image: cat]"
                evidence = {"event_id":"block-0"}
                history.side_effect = [{"snapshot":1, "blocks":[]},
                                       {"snapshot":1, "hits":[{"evidence":evidence}]},
                                       {"context":body}]
                writer = self.client(backend)
                add_pair(writer, pair, backend, metadata)
                ctx, _, _, raw = search_query(self.client(backend), "which pet?", metadata, backend)
                self.assertIn("Bo: see [image: cat]", raw)
                self.assertEqual(raw.count("Ann: hi"), 1)
                self.assertIn("2023-05-08T13:56:00+00:00", ctx)
                when = datetime(2024, 1, 1, tzinfo=timezone.utc)
                add_lme(MESSAGES, when, "lme", "u_lme_exper_session_1", backend, writer)
                _, _, _, raw = dispatch_search(backend, self.client(backend), "what?", "lme", 20)
                self.assertIn("2024-01-01T00:00:00+00:00", raw)
                self.assertIn("完整原文", raw)
                self.assertNotIn("never index", raw)
                self.assertNotIn("cat", raw)
                self.assertEqual(native.call_count, 2 if backend == "zg" else 0)
                if backend == "zg":
                    write, search, delivery = [call.args for call in history.call_args_list]
                    self.assertEqual([write[1], search[1], delivery[1]], ["apply-session", "search", "context"])
                    self.assertEqual(write[2]["turns"], [
                        dict(id="s000001-m000000", speaker="Ann", text="hi"),
                        dict(id="s000001-m000001", speaker="Bo", text="see", caption="cat")])
                    self.assertEqual(write[2]["session_instance"], "s000001")
                    self.assertEqual(write[2]["recorded_time"]["normalized_unix_ms"], 1683554160000)
                    self.assertEqual(delivery[2]["snapshot"], 1)
                    self.assertEqual(delivery[2]["seeds"], [evidence])
                else:
                    history.assert_not_called()

    @patch.dict(os.environ, CACHLY_AML_URL="https://invalid.example", CACHLY_AML_KEY="fake")
    def test_cachly_uses_original_client_with_mock_transport(self):
        from utils.search_helpers import dispatch_search

        client = self.client("cachly")
        response = Mock()
        with patch.object(client, "_post", return_value=response) as post:
            response.json.return_value = {"data": [{"content": "evidence"}]}
            self.assertEqual(dispatch_search("cachly", client, "q", "u", 20)[3], "evidence")
            post.assert_called_once_with("/v1/memory/search",
                                         json={"query": "q", "user_id": "u", "top_k": 20},
                                         timeout=120)


if __name__ == "__main__":
    unittest.main()
