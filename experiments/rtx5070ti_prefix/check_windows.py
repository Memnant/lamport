"""Independent checks for the fixed archive. Run with python -m unittest check_windows."""

from __future__ import annotations

import copy
import math
import random
import tempfile
import unittest
from itertools import pairwise
from pathlib import Path

import stream_windows as w

ROOT = Path(__file__).resolve().parent


class CheckWindows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = w.read(ROOT / "observations.jsonl")
        cls.cells = w.audit(cls.rows)
        cls.pairs = list(w.compare(cls.cells))

    def test_shapes(self):
        self.assertEqual(len(self.cells), 40)
        self.assertEqual(sum(r["cached_reports"] for r in self.cells), 1920)
        self.assertEqual(sum(r["server_minus_client_ms"] > 0 for r in self.cells), 13)
        self.assertEqual(len(self.pairs), 20)
        for p in self.pairs:
            block, shared = p["block"], p["shared"]
            num, denom = [c for c in self.cells if c["block"] == block and c["shared"] == shared]
            if num["arm"] == "D":
                num, denom = denom, num
            self.assertAlmostEqual(p["rate_ratio"], denom["span_s"] / num["span_s"])
            self.assertAlmostEqual(p["stream_ratio"], num["post"] / denom["post"])
            self.assertAlmostEqual(p["middle_ratio"], num["middle_post"] / denom["middle_post"])

    def test_boundaries(self):
        # A simultaneous completion and start cannot create extra active time.
        t = [(0, 0.25, 2, 128)] * 16 + [(2, 2, 3, 128)] * 16
        self.assertEqual(w.integrate(t), (3, 4, 44, 0, 14))
        with self.assertRaisesRegex(ValueError, "overlap"):
            w.integrate([*t, (1, 1, 3, 128)])

    def test_event_order(self):
        # Input order is irrelevant. Recompute by testing the midpoint
        # of each interval between event times, including the middle cut.
        for launch in self.rows:
            for c in launch["phases"]:
                rows = c["times"][:]
                random.Random(406).shuffle(rows)
                firsts = sorted(x[0] for x in rows)
                lo, hi = firsts[15], firsts[-1]
                cuts = sorted({y for x in rows for y in x[:3]})
                wait = post = free = mid = 0.0
                for a, b in pairwise(cuts):
                    m = (a + b) / 2
                    waiting = sum(start <= m < first for start, first, _, _ in rows)
                    live = sum(first <= m < end for _, first, end, _ in rows)
                    wait += waiting * (b - a)
                    post += live * (b - a)
                    free += (16 - waiting - live) * (b - a)
                    if lo <= m < hi:
                        mid += live * (b - a)
                manual = (cuts[-1] - cuts[0], wait, post, free, mid / (hi - lo))
                for x, y in zip(manual, w.integrate(rows), strict=True):
                    self.assertAlmostEqual(x, y, places=9)

    def test_cache_details(self):
        for k, value in [(1, None), (1, 0), (1, 976), (1, 992.0), (0, 0), (0, 16)]:
            with self.subTest(k=k, value=value):
                rows = copy.deepcopy(self.rows)
                rows[0]["phases"][k]["cached"][-1] = value
                with self.assertRaisesRegex(ValueError, "cached tokens|zero control"):
                    w.audit(rows)

    def test_change_detection(self):
        def sample(source, field, value, error):
            rows = copy.deepcopy(self.rows)
            dest = rows[1]["phases"][0]
            if source:
                dest = dest[source]
            dest[field] = value
            with self.assertRaisesRegex(ValueError, error):
                w.audit(rows)

        sample(None, "prompts_sha256", "changed", "digest")
        sample("summary", "output_tok_s", 1.0, "!=")
        sample("times", 0, [0, 1, 0.8, 128], "stream")
        sample("times", 2, [0, math.nan, 1, 128], "stream")
        sample("server", "time_to_first_token_seconds_count", 65, "server count")
        sample("server", "prefix_cache_hits_total", 1, "zero control")
        with self.assertRaisesRegex(ValueError, "launch order"):
            w.audit(list(reversed(self.rows)))
        with self.assertRaisesRegex(ValueError, "launch count"):
            w.audit(self.rows[:-1])

    def test_transport(self):
        with tempfile.TemporaryDirectory() as tmp:
            new = Path(tmp) / "trial.jsonl"
            raw = (ROOT / "observations.jsonl").read_bytes().replace(b"\r\n", b"\n")
            new.write_bytes(raw.replace(b"\n", b"\r\n"))
            self.assertEqual(w.read(new), self.rows)
            new.write_bytes(raw + b" ")
            with self.assertRaisesRegex(ValueError, "published"):
                w.read(new)

    def test_pair_contrast(self):
        for b in (0, 1, 3, 4):
            lo, hi = [p for p in self.pairs if p["block"] == b and p["shared"] >= 1984]
            self.assertLess(abs(hi["stream_ratio"] - lo["stream_ratio"]), 0.004)
            self.assertLess(abs(hi["middle_ratio"] - lo["middle_ratio"]), 0.003)
            self.assertLess(hi["per_stream_speed_ratio"], lo["per_stream_speed_ratio"])
            self.assertLess(hi["rate_ratio"], lo["rate_ratio"])
            self.assertLess(hi["first_delta_s"], lo["first_delta_s"])
            self.assertGreater(hi["span_delta_s"], lo["span_delta_s"])


if __name__ == "__main__":
    unittest.main()
