"""CPU-only regression checks for the released streaming experiments."""
import gzip
import hashlib
import json
import unittest
from dataclasses import replace
from pathlib import Path

from contract import State, encode, msg, parse
from workshop.scale43.latency import score


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.state = State(0, 0.52, 2250, 0, True, n=16, draft=0, version=1)

    def test_message_roundtrip(self):
        packet = msg(2, 3, expiry=900)
        for fmt in range(8):
            with self.subTest(fmt=fmt):
                self.assertEqual(parse(encode(packet, fmt), fmt), packet)

    def test_expiry_at_arrival(self):
        packet = msg(1, 1, expiry=100)
        for arrival, expected in [(99, 1), (100, 0), (101, 0)]:
            received = self.state.receive(packet, 6, arrival)
            self.assertEqual(received.authorization()[0], expected)

    def test_interruption_and_resume(self):
        pending = replace(self.state, pending=(4, None))
        advice = pending.receive(msg(1, 1, authority="advisory"), 7, 50)
        self.assertEqual(advice.label(), (6, None))
        conflict = pending.receive(msg(1, 2), 7, 50)
        self.assertEqual(conflict.label(), (5, None))
        active = replace(conflict, pending=None).receive(msg(2, 1), 6, 60)
        self.assertEqual(active.label(), (3, 1))
        edited = active.apply(3, 1)
        self.assertEqual((edited.version, edited.n, edited.label()), (2, 5, (0, None)))
        self.assertEqual(replace(edited, n=16).label(), (4, None))


class ScoringTests(unittest.TestCase):
    def test_strict_requires_resuming_the_submitted_version(self):
        event = {
            "initial": {"deadline": 2250, "draft": 0},
            "physical": {"success": True, "hidden_target_for_audit": 1,
                         "payload": {"bin": 1, "landing_ms": 2250}},
            "submit": {"queued": True, "target": 1, "version": 2},
            "decisions": [
                {"interrupt": True}, {"pred": {"op": 3}},
                {"executed": [3, 1], "state": {"draft": 0, "n": 16},
                 "before": [1, 2, 3, 4, 0], "after": [1, 2, 3, 4, 1],
                 "proposed_by": 1, "version_after": 2},
                {"executed": [0, None], "state": {"version": 2}},
            ],
        }
        self.assertEqual(score(event), (1, 1, 1, 1))
        event["submit"]["version"] = 3
        self.assertEqual(score(event), (1, 1, 0, 0))
        event["submit"]["version"] = 2
        event["physical"]["payload"]["landing_ms"] += 1
        self.assertEqual(score(event), (1, 0, 0, 0))

    def test_advisory_joint_requires_no_interruption(self):
        event = {
            "initial": {"deadline": 2250, "draft": 1},
            "physical": {"success": True, "hidden_target_for_audit": 1,
                         "payload": {"bin": 1, "landing_ms": 2100}},
            "submit": {"queued": True, "target": 1, "version": 1},
            "decisions": [{"pred": {"op": 6}}],
        }
        self.assertEqual(score(event), (0, 1, 0, 1))
        event["decisions"][0]["pred"]["op"] = 5
        self.assertEqual(score(event), (0, 1, 0, 0))


class ReleaseTests(unittest.TestCase):
    def test_shard_integrity(self):
        checked = set()
        for family in ("train20", "train24", "train25"):
            manifest = Path("explore13", family, "meta.json")
            for group in json.loads(manifest.read_text()):
                for item in group if isinstance(group, list) else [group]:
                    path = Path(item["file"])
                    self.assertEqual(path.parent, manifest.parent)
                    self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),
                                     item["sha"], path)
                    checked.add(path)
        self.assertEqual(len(checked), 21)

    def test_paired_worlds(self):
        with gzip.open("workshop/cost/formal.jsonl.gz") as f:
            worlds = [json.loads(line) for line in f]
        self.assertEqual(len(worlds), 64)
        for a, b in zip(worlds[::2], worlds[1::2]):
            self.assertEqual(a["state"], b["state"])
            self.assertEqual(a["events"][0][2]["authority"], "advisory")
            self.assertEqual(b["events"][0][2]["authority"], "verified")
        layouts = json.loads(Path("explore13/layouts.json").read_text())
        self.assertEqual(len(set(layouts["first"])), 288)
        self.assertEqual(len(set(layouts["scan"])), 32)
        self.assertTrue(set(layouts["first"]).isdisjoint(layouts["scan"]))
