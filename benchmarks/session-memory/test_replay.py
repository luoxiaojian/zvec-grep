"""Synthetic released records only. No API, dataset or network required."""

import hashlib
import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cachly_replay as replay


class ReplayTest(unittest.TestCase):
    def test_verified_download_and_import_only_search_results(self):
        data = [{"qa": [{"question": "Q", "category": 1}, {"category": 5}]}]
        record = dict(query="Q", status="success", context="A message", duration_ms=42)
        expected = {"locomo_exp_user_0": [record]}
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            source = cache / "dataset.json"
            source.write_text(json.dumps(data))
            buf = io.BytesIO()
            with tarfile.open(fileobj=buf, mode="w:gz") as tar:
                for name, obj in [("search_results", expected), ("responses", ["old answer"])]:
                    raw = json.dumps(obj).encode()
                    member = tarfile.TarInfo(f"release/results/cachly_locomo_{name}.json")
                    member.size = len(raw)
                    tar.addfile(member, io.BytesIO(raw))

            url = "https://example.invalid/release.tar.gz"
            digest = hashlib.sha256(buf.getvalue()).hexdigest()
            source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
            with (patch.dict(replay.RELEASES, locomo=(url, digest)),
                  patch.dict(replay.DATA_SHA256, locomo=source_hash),
                  patch("urllib.request.urlopen", return_value=io.BytesIO(buf.getvalue())) as get):
                path = replay.prepare_archive("locomo", cache)
                self.assertEqual(path, replay.prepare_archive("locomo", cache))
                get.assert_called_once()
                result = replay.validate_archive("locomo", path, source)
                self.assertEqual(json.loads(result), expected)
                self.assertFalse((cache / "release").exists())
                source.write_text("[]")
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    replay.validate_archive("locomo", path, source)
                path.write_bytes(b"tampered")
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    replay.prepare_archive("locomo", cache)

    def test_bad_download_is_not_cached(self):
        with (tempfile.TemporaryDirectory() as tmp,
              patch("urllib.request.urlopen", return_value=io.BytesIO(b"bad release"))):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                replay.prepare_archive("lme", Path(tmp))
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_lme_matches_group_index_and_metadata_not_order(self):
        data = [dict(question=q, question_date="D", question_type="T", answer="A") for q in "XY"]
        groups = {f"lme_exper_user_r_{i}": [dict(
            question=data[i]["question"], date="D", category="T", golden_answer="A",
            search_context="record", status="success")] for i in (1, 0)}
        replay._check_groups("lme", groups, data)
        record = groups["lme_exper_user_r_1"][0]
        for key, val in [("date", "wrong"), ("golden_answer", "wrong"), ("question", "X"),
                         ("status", "failed"), ("reflect_answer", "old"), ("search_context", " ")]:
            with self.subTest(key=key), patch.dict(record, {key: val}), self.assertRaises(ValueError):
                replay._check_groups("lme", groups, data)

    def test_locomo_requires_every_occurrence_within_each_group(self):
        data = [{"qa": [{"question": q, "category": 2} for q in "XYX"]}]
        records = [dict(query=q, status="success", context="fact") for q in "XXY"]
        groups = {"locomo_exp_user_0": records}
        replay._check_groups("locomo", groups, data)
        records[0]["query"] = "Y"
        with self.assertRaisesRegex(ValueError, "coverage"):
            replay._check_groups("locomo", groups, data)


if __name__ == "__main__":
    unittest.main()
