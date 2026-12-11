"""Regression checks for attribution of delivered session blocks to LoCoMo dialogue turns."""
import unittest

from history_import import native_text
from history_probe import read_write_batch, session_inputs, visible_events


class SessionEvidenceTest(unittest.TestCase):
    def test_transcript_already_contains_its_speakers(self):
        hit = dict(role="session", session_block=True, recorded_time=dict(literal="Monday"), text="A: Hi\nB: Hello",
                   evidence=dict(event_id="session-block-v1:" + "a" * 64))
        self.assertEqual(native_text(hit), "[Monday] A: Hi\nB: Hello")
        del hit["session_block"]  # A preexisting raw event may use the same role and ID.
        self.assertEqual(native_text(hit), "[Monday] session: A: Hi\nB: Hello")
        hit["actor"] = ""
        self.assertEqual(native_text(hit), "[Monday] A: Hi\nB: Hello")

    def test_one_session_per_request_and_no_evaluation_hints(self):
        row = {"conversation": {
            "session_2": [{"dia_id": "D2:1", "speaker": "A", "text": "See?",
                           "blip_caption": "a photo", "query": "hidden", "img_url": ["unused"]}],
            "session_2_date_time": "later",
            "session_1": [{"dia_id": "D1:1", "speaker": "B", "text": "Hi"}],
            "session_1_date_time": "earlier",
        }}
        requests = list(session_inputs("locomo", row, "chat"))
        self.assertEqual([r["session_instance"] for r in requests], ["s000001", "s000002"])
        self.assertEqual(requests[1]["turns"], [
            {"id": "s000002-m000000", "speaker": "A", "text": "See?", "caption": "a photo"}])
        self.assertEqual(requests[1]["recorded_time"]["literal"], "later")

    def test_only_delivered_utf8_bytes_count_towards_original_message(self):
        # A single source message crosses two blocks. Metadata, labels and speaker
        # prefixes cannot supply any missing source bytes.
        source = {"scope": "chat", "session_instance": "s1",
                  "turns": [{"id": "t", "speaker": "A", "text": "买了单车", "caption": "红"}]}
        def member(part, source_start, source_end, byte_start, byte_end):
            return dict(turn_id="t", part=part, source_start=source_start, source_end=source_end,
                        byte_start=byte_start, byte_end=byte_end)
        records = [
            ("b1", "A: 买了", [member("body", 0, 6, 3, 9)]),
            ("b2", "单车 [image: 红]", [member("body", 6, 12, 0, 6), member("caption", 0, 3, 15, 18)]),
        ]
        receipt = dict(blocks=[dict(event_id=k, revision=1, members=m) for k, _, m in records])
        stored = [dict(scope="chat", session_instance="s1", event_id=k, revision=1, metadata=dict(members=m),
                       parts=[dict(part_id="body", text=text)]) for k, text, m in records]
        batch = dict(session=source, events=stored, receipt=receipt)
        _, parts, blocks = read_write_batch(batch)
        def hit(k, lo, hi):
            return dict(evidence=dict(event_id=k, part_id="body", byte_start=lo, byte_end=hi),
                        text=blocks[k]["text"].encode()[lo:hi].decode())
        self.assertEqual(visible_events([hit("b1", 0, 3)], parts, blocks), (set(), set()))
        self.assertEqual(visible_events([hit("b1", 0, 9), hit("b2", 0, 6)], parts, blocks), ({"t"}, set()))
        self.assertEqual(visible_events([hit("b1", 3, 9), hit("b2", 0, 18)], parts, blocks), ({"t"}, {"t"}))
        # Removing a range from stored provenance must be detected during ingestion.
        records[1][2].pop()
        with self.assertRaisesRegex(ValueError, "incomplete source"):
            read_write_batch(batch)


if __name__ == "__main__":
    unittest.main()
