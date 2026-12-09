"""Offline checks of the native-history step-2 import and pinned reader."""
import contextlib
import gzip
import io
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import bench
import history_import as bridge


def search(scope, qid, query, body="returned evidence", reserve=0):
    hits = []
    if body:
        hits.append(dict(text=body,role="user",evidence=dict(scope=scope,branch="main",snapshot=1,event_id="e",revision=1,
                                                 part_id="text",byte_start=0,byte_end=len(body.encode()))))
    body = "user: " + body if body else ""
    return dict(scope=scope,question_id=qid,query=query,reserve=reserve,elapsed=.002,
                tool_output=dict(context=body,hits=hits,returned_bytes=len(body.encode()),snapshot=1))


class HistoryImportTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.run = self.root / "run"
        self.run.mkdir()
        self.omni = self.root / "omni"
        self.omni.mkdir()
        if not (bench.OMNI / "scripts").exists():
            self.skipTest("run bench.py prepare for pinned Omni writers")
        (self.omni / "scripts").symlink_to(bench.OMNI/"scripts", target_is_directory=True)
        self.data = [dict(question_id="one",question="What?",question_type="x",question_date="date",
                          answer="SECRET_GOLD",haystack_session_ids=["answer_s"],answer_session_ids=["answer_s"],
                          haystack_sessions=[[dict(role="user",content="source",has_answer=True)]])]
        (self.omni/"lme.json").write_text(json.dumps(self.data))
        self.hashes = {"lme":bench.digest(self.omni/"lme.json")}
        self.patch = patch.object(bridge,"DATA_SHA256",self.hashes)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        self.harness = SimpleNamespace(OMNI=self.omni,DATA={"lme":"lme.json"},EXPECTED={"lme":1},REVISION="r",
                                       check_harness=lambda:None,protocol=lambda _:dict(omni="r"),digest=bench.digest)
        self.args = SimpleNamespace(suite="lme",version="v",run=self.run,delivery="search",context_run=None,reserve=0)
        self.records = [search("lme-0","one","What?",reserve=v) for v in (0,10)]
        self.freeze(self.records)

    def freeze(self, rows, full=True):
        trace = self.run/"retrieval.jsonl.gz"
        with gzip.open(trace,"wt") as f:
            for r in rows:
                f.write(json.dumps(r)+"\n")
        m = dict(kind="live native retrieval only",all=full,omni_commit="r",inputs=self.hashes,limit=20,
                 reserves=[0,10],candidate_limit=20,budget_utf8_bytes=24576,binary_sha256="binary",model="model",
                 output_sha256={trace.name:bench.digest(trace)})
        (self.run/"manifest.json").write_text(json.dumps(m))

    def import_data(self):
        with contextlib.redirect_stdout(io.StringIO()):
            bridge.import_run(self.args,self.harness)
        return self.omni/"results/lme/zg-history-v"

    def test_lme_contract_no_gold_in_context_immutable_destination(self):
        out = self.import_data()
        result = json.loads((out/"zg-history_lme_search_results.json").read_bytes())
        one = result["lme_exper_user_v_0"][0]
        self.assertEqual(one["search_context"], "Conversation memories:\n\nuser: returned evidence")
        self.assertEqual(one["golden_answer"],"SECRET_GOLD")
        self.assertEqual(one["status"],"success")
        self.assertNotIn("reflect_answer",one)
        self.assertTrue((out/".step_2_done").exists())
        with self.assertRaisesRegex(ValueError,"already exist"):
            self.import_data()

    def test_partial_hash_and_identity_fail_before_publication(self):
        for rows,full in [(self.records,False),([],True),(self.records*2,True),
                          ([dict(self.records[0],question_id="changed")],True)]:
            self.freeze(rows,full)
            with self.subTest(full=full,count=len(rows)), self.assertRaises(ValueError):
                self.import_data()
        self.freeze(self.records)
        with (self.run/"retrieval.jsonl.gz").open("ab") as f:
            f.write(b"bad")
        with self.assertRaisesRegex(ValueError,"changed"):
            self.import_data()
        self.assertFalse((self.omni/"results").exists())

    def test_forged_context_with_valid_byte_count_is_rejected(self):
        found = self.records[0]
        body = found["tool_output"]["context"].replace("evidence","XXXXXXXX")
        found["tool_output"]["context"] = body
        self.freeze([found])
        with self.assertRaisesRegex(ValueError,"source-evidence"):
            self.import_data()

    def test_context_seed_identity_and_selection(self):
        context_dir = self.root/"context"
        context_dir.mkdir()
        context_file = context_dir/"receipts.jsonl.gz"
        found = self.records[0]
        seed = found["tool_output"]["hits"][0]["evidence"]
        row = dict(id="lme:0",scope="lme-0",reserve=0,query="What?",exit_code=0,elapsed_s=.003,
                   request=dict(scope="lme-0",branch="main",snapshot=1,seeds=[seed],max_bytes=24576),
                   response=search("lme-0","one","What?","expanded text")["tool_output"])
        self.args.delivery, self.args.context_run = "context",context_dir
        def store():
            with gzip.open(context_file,"wt") as f:
                f.write(json.dumps(row)+"\n")
            m = dict(search_manifest=bench.digest(self.run/"manifest.json"),binary_sha256="other",
                     output_sha256={context_file.name:bench.digest(context_file)})
            (context_dir/"manifest.json").write_text(json.dumps(m))
        row["request"]["seeds"] = []
        store()
        with self.assertRaisesRegex(ValueError,"seeds"):
            self.import_data()
        row["request"]["seeds"] = [seed]
        store()
        out = self.import_data()
        record = json.loads((out/"zg-history_lme_search_results.json").read_bytes())["lme_exper_user_v_0"][0]
        self.assertTrue(record["search_context"].endswith("expanded text"))
        self.assertEqual(record["search_duration_ms"],5)

    def test_locomo_duplicate_occurrences_and_empty_status(self):
        import sys
        scripts = str((self.omni / "scripts").resolve())
        sys.path.insert(0,scripts)
        self.addCleanup(sys.path.remove,scripts)
        data = [dict(conversation=dict(speaker_a="A",speaker_b="B"),
                     qa=[dict(question="repeat",category=1),dict(question="skip",category=5),
                         dict(question="repeat",category=4)])]
        recs = [search("locomo-0","0","repeat"),search("locomo-0","2","repeat","")]
        groups = bridge.make_payload("locomo","v",data,recs,None,2)
        from locomo.locomo_common import expected_answer_pairs
        matched,skipped,failed,_ = expected_answer_pairs(data[0]["qa"],groups["locomo_exp_user_0"])
        self.assertEqual((len(matched),len(skipped),len(failed)),(2,0,0))
        self.assertEqual([r["status"] for _,r in matched],["success","success_empty"])
        with self.assertRaisesRegex(ValueError,"identity"):
            bridge.make_payload("locomo","v",data,list(reversed(recs)),None,2)

    def test_private_answer_view_does_not_modify_shared_scripts(self):
        before=bench.digest(self.omni/"scripts/client_factory/__init__.py")
        with bridge.answer_harness(self.omni) as view:
            self.assertIn(bridge.BACKEND,(view/"scripts/client_factory/__init__.py").read_text())
            for stage in ("locomo/locomo_responses.py","longmemeval/lme_eval.py"):
                self.assertEqual(bench.digest(view/"scripts"/stage),bench.digest(self.omni/"scripts"/stage))
        self.assertEqual(before,bench.digest(self.omni/"scripts/client_factory/__init__.py"))


if __name__ == "__main__":
    unittest.main()
