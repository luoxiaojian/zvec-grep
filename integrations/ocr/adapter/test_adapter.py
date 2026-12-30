"""Offline tests with synthetic inputs. No network, models or installed ZG required."""
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

if __package__:
    from . import components, gateway, run
    from .compose import compose
else:
    import components
    import gateway
    import run
    from compose import compose


class AlignmentTest(unittest.TestCase):
    def search(self, replies, **options):
        args = dict(query="  Hello  ", regex=False, case_sensitive=False, file_patterns=[], max_matches=100)
        args.update(options)
        self.calls = []

        def dispatch(op, **params):
            self.calls.append((op, params))
            expected, response = replies.pop(0)
            self.assertEqual(expected, op)
            return response

        result = compose(dispatch, args)
        self.assertFalse(replies)
        return result

    def test_rank_and_inline_scope(self):
        files = {path: [priority, exact, [[1, "X"], [2, "Y"]]] for path, priority, exact in [
            ("t", 1, True), ("a", 0, False), ("b", 0, True), ("a.rs", 0, False),
            ("a/z.rs", 0, False), ("d", 0, False), ("c", 0, True)]}
        text = self.search([
            ("rg", dict(files=files, symbol="Hello")),
            ("find_definition", dict(callable=True, header="DEF\n", boost=["d"])),
            ("incoming", dict(header="IN\n", boost=["c", "t"])),
            ("enclosing", dict(labels=[["c", 1, "f"], ["c", 2, "f"]]))])
        self.assertEqual(self.calls[0][1]["query"], "Hello")
        self.assertEqual(self.calls[0][1]["limit"], 600)
        self.assertTrue(text.startswith("DEF\nIN\n\nSearch results for 'Hello'"))
        self.assertEqual([s[6:] for s in text.splitlines() if s.startswith("File: ")],
                         ["c", "d", "b", "a", "a/z.rs", "a.rs", "t"])
        self.assertEqual(text.count("[in f]"), 1)

    def test_regex_and_scope_budget(self):
        files = {f"file{i:02}": [0, False, [[1, "X"]]] for i in range(40)}
        text = self.search([("rg", dict(files=files, symbol=None)), ("enclosing", {})], regex=True)
        self.assertEqual(len(self.calls[-1][1]["rows"]), 30)
        self.assertEqual(text.count("File: "), 40)

    def test_path_negative_and_rescue(self):
        zero = dict(files={}, symbol="Hello", missing=False)
        text = self.search([("rg", zero), ("find_definition", dict(suggestions=["hidden"]))],
                           file_patterns=["src/real.rs"])
        self.assertTrue(text.startswith("No matches found"))
        text = self.search([("rg", dict(zero, missing=True)), ("find_definition", {}),
                            ("find_definition", dict(header="notice and definition"))],
                           file_patterns=["typo.rs"])
        self.assertTrue(self.calls[-1][1]["wide"])
        self.assertEqual(text, "notice and definition")
        text = self.search([("rg", dict(zero, missing=True)), ("find_definition", {}),
                            ("find_definition", {}), ("rg", dict(files={"src": [0, True, [[1, "a"]]]})),
                            ("enclosing", {})], file_patterns=["typo.rs"])
        self.assertIn("top workspace matches", text)
        self.assertEqual(self.calls[-2][1]["limit"], 80)
        self.assertEqual(self.calls[-2][1]["file_patterns"], [])

    def test_utf8_budget_and_per_file_cap(self):
        rows = [[n + 1, "中" * 260] for n in range(80)]
        text = self.search([("rg", dict(files={"a": [0, True, rows]}, symbol=None)), ("enclosing", {})])
        self.assertIn("[Showing 17 of 80+", text)
        files = {str(i): [0, True, [[n + 1, "A"] for n in range(20)]] for i in range(11)}
        text = self.search([("rg", dict(files=files, symbol=None)), ("enclosing", {})], max_matches=13)
        self.assertEqual([len(row[1]) for row in self.calls[-1][1]["rows"]], [12, 1])
        self.assertIn("[Showing 13 of 220+", text)

    def test_suggest_only_in_unscoped_search(self):
        zero = dict(files={}, symbol="Hello", missing=False)
        result = self.search([("rg", zero), ("find_definition", dict(suggestions=["  Foo  X:1\n"]))])
        self.assertEqual(result, "No exact text matches.\n[Closest indexed symbol definitions]:\n  Foo  X:1\n")


class AdapterTest(unittest.TestCase):
    def setUp(self):
        self.args = dict(query="runAction", file_patterns=[], case_sensitive=False,
                         regex=False, max_matches=100)
        self.search = components.Search(dict(root=Path.cwd(), home=Path.cwd(),
                                             worker="unused", worker_sha256="components"))
        self.addCleanup(self.search.close)
        self.rg = dict(files={"src/a.ts": [0, True, [[3, "    foo.runAction();"]]]},
                       symbol="runAction", missing=False)

    def test_receipt_and_trace(self):
        header = "[Indexed Definition]\n  runAction  src/a.ts:1\n"
        edge = "[Resolved Production Callers (call graph)]\n  Component  src/a.ts:3\n"
        replies = [self.rg, dict(header=header, callable=True),
                   dict(header=edge, kinds=["Contains"]),
                   dict(labels=[["src/a.ts", 3, "Component"]])]
        with patch.object(self.search, "_rpc", side_effect=replies):
            text = self.search("1", self.args)
        self.assertEqual(text, header+edge+"\nSearch results for 'runAction' (case-insensitive):\n"
                         "\nFile: src/a.ts\n[in Component]\n3|    foo.runAction();\n")
        stream = io.StringIO()
        log = components.ComponentLog(stream, {"new": self.search})
        log.write(json.dumps(dict(call_id="1", side="new")))
        row = json.loads(stream.getvalue())
        self.assertEqual(row["arm"], "combo_aligned")
        self.assertEqual(row["variant"], "r21")
        self.assertEqual(row["worker_sha256"], "components")
        self.assertEqual(row["commands"], ["rg", "find_definition", "incoming", "enclosing"])
        self.assertEqual(row["edge_kinds"], ["Contains"])
        self.assertEqual(row["raw_sha256"], hashlib.sha256(text.encode()).hexdigest())
        self.assertEqual(row["optional_chars"], 0)
        self.assertEqual(row["shown_edge_kinds"], [])

    def test_primary_failure(self):
        with patch.object(self.search, "_rpc", return_value=None):
            with self.assertRaisesRegex(gateway.Failure, "Local zg failed to execute") as err:
                self.search("2", self.args)
        self.assertEqual(err.exception.status, 502)
        self.assertTrue(self.search.last["exact_error"])

    def test_optional_failure(self):
        with patch.object(self.search, "_rpc", side_effect=[
                self.rg, dict(callable=True, header="DEF\n"), None, {}]):
            text = self.search("3", self.args)
        self.assertTrue(text.startswith("DEF\n\nSearch results"))
        self.assertTrue(self.search.last["graph_error"])
        self.assertFalse(self.search.last["exact_error"])
        self.assertEqual(self.search.last["failed"], ["incoming"])

    def test_timeout(self):
        with patch.object(self.search, "_rpc", side_effect=TimeoutError):
            with self.assertRaises(gateway.Failure) as err:
                self.search("4", self.args)
        self.assertEqual(err.exception.status, 504)

    def test_bounds_and_side(self):
        desc = dict(head="a"*40, merge_base="b"*40)
        args = dict(self.args, side="old", revision=desc["merge_base"])
        self.assertEqual(gateway._arguments(args, desc), ("old", self.args))
        for change in (dict(revision=desc["head"]), dict(backend="v3"), dict(max_matches=121),
                       dict(file_patterns=[":!../external"]), dict(file_patterns=["/abs"]),
                       dict(file_patterns=["src\\..\\escape"]), dict(regex=1)):
            with self.subTest(change=change):
                with self.assertRaises(gateway.Failure) as err:
                    gateway._arguments({**args, **change}, desc)
                self.assertEqual(err.exception.status, 400)

    def test_digests(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as scratch:
            manifest = Path(scratch) / "build.json"
            exe = Path(sys.executable).resolve()
            sha = run.digest(exe)
            manifest.write_text(json.dumps(dict(original=sha, worker="wrong", libraries={})))
            self.assertEqual(run.binaries("v3", exe, None, manifest)["zg_sha256"], sha)
            with self.assertRaisesRegex(ValueError, "Unexpected worker"):
                run.binaries("aligned", exe, exe, manifest)

    def test_snapshot_lock(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as scratch:
            pair = Path(scratch)
            for name in ("source", "store", "home"):
                (pair/"new"/name).mkdir(parents=True)
            root, home, store = [pair/"new"/k for k in ("source", "home", "store")]
            (home/".zvec-grep").mkdir()
            (home/".zvec-grep/config.json").write_text(json.dumps(
                dict(workspaceStorage={str(root):str(store)})))
            meta = dict(sourceRoot=dict(recordedPath=str(root)), index=dict(
                state="enabled", descriptor=dict(fts=dict(lang="standard"), graph=True)))
            (store/"manifest.json").write_text(json.dumps(meta))
            (store/"index/graph").mkdir(parents=True)
            (store/"index/graph/graph.sqlite").touch()
            schema = store/"index/schema.json"
            schema.write_text(json.dumps(dict(fts_only=True, fts=dict(lang="standard"))))
            commit = "a"*40
            output = f"{root}\n{commit}\n".encode()
            with patch.object(run.subprocess, "check_output", side_effect=[output, b""]):
                self.assertEqual(run.snapshot(pair, "new", commit)["root"], root)
            with patch.object(run.subprocess, "check_output", return_value=output):
                with self.assertRaisesRegex(ValueError, "Wrong or dirty"):
                    run.snapshot(pair, "new", "b"*40)
            schema.write_text('{"fts_only":false}')
            with patch.object(run.subprocess, "check_output", side_effect=[output, b""]):
                with self.assertRaisesRegex(ValueError, "Wrong ZG index"):
                    run.snapshot(pair, "new", commit)


if __name__ == "__main__":
    unittest.main()
