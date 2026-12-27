"""Small negative tests for compare.py. No build, network or test data required."""

import importlib.util
import json
import struct
import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("compare", Path(__file__).with_name("compare.py"))
w = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w)


def f64(value):
    return "f64:" + struct.pack(">d", value).hex()


def case():
    header = dict(id=0, mode="Hal", key="fixture", scenario="stock", suite="matrix",
                  variant="ttft", upstream_bench=False)
    plan = {"plan": {"pp": 1, "stage_layers": None}, "step": {"tpot": f64(.02), "feasible": True},
            "ir": {}, "objective_s": f64(.02), "tpot_bits": f64(.02)[4:], "layer_group_by_index": [],
            "launch": {"vllm": {}, "sglang": {}}}
    row = dict(header, input={"stages": "Rebalanced", "tie_band": f64(.1), "ttft": [128, f64(0), f64(.005)]},
               status="ok", best=plan, ties=[], observed_ttft_s=[f64(.005)],
               stats={"candidates": 1, "placed": 1, "pruned": 0, "ties": 0})
    return row, header


class Tests(unittest.TestCase):
    def test_boundary_and_cap(self):
        row, h = case()
        self.assertEqual(w.check_case(row, h, "ttft")["timed_plans"], 1)
        row["observed_ttft_s"] = [f64(.005001)]
        with self.assertRaisesRegex(ValueError, "TTFT over ceiling"):
            w.check_case(row, h, "ttft")
        row["input"]["ttft"][2] = f64(1)
        with self.assertRaisesRegex(ValueError, "wrong TTFT inputs"):
            w.check_case(row, h, "ttft")

    def test_wrong_strategy(self):
        row, h = case()
        row["input"]["stages"] = "Even"
        with self.assertRaisesRegex(ValueError, "wrong stages"):
            w.check_case(row, h, "ttft")

    def test_missing_measurements(self):
        row, h = case()
        row["ties"].append(row["best"])
        row["stats"]["ties"] = 1
        with self.assertRaisesRegex(ValueError, "TTFT count"):
            w.check_case(row, h, "ttft")

    def test_spurious_infeasibility(self):
        row, h = case()
        row["status"] = "infeasible"
        with self.assertRaisesRegex(ValueError, "has plans"):
            w.check_case(row, h, "ttft")

    def test_four_stages_are_observed(self):
        row, h = case()
        h.update(variant="exact", scenario="middle-stages")
        row.update(h, observed_ttft_s=[])
        row["input"].update(stages="Exact", ttft=None, max_pp=4, prune=False,
                            allow_dp=False, groups=[4], tie_band=f64(1000))
        with self.assertRaisesRegex(ValueError, "four-stage"):
            w.check_case(row, h, "exact")
        row["best"]["plan"]["pp"] = 4
        self.assertTrue(w.check_case(row, h, "exact")["four"])

    def test_empty_upstream_benchmark(self):
        row, header = case()
        header.update(suite="bench", variant="rebalanced", upstream_bench=True)
        row.update(header, status="infeasible", best=None, observed_ttft_s=[])
        row["input"]["ttft"] = None
        with self.assertRaisesRegex(ValueError, "missing upstream"):
            w.check_case(row, header, "rebalanced")

    def test_explicit_partition(self):
        row, h = case()
        row["best"]["layer_group_by_index"] = [[i, 0] for i in range(5)]
        plan = row["best"]["plan"]
        plan.update(pp=2, stage_layers=[2, 3])
        self.assertTrue(w.check_case(row, h, "ttft")["partition"])
        for bad in ([5], [2, 2], [5, 0], [6, -1], [True, 4]):
            plan.update(stage_layers=bad)
            with self.assertRaisesRegex(ValueError, "explicit partition"):
                w.check_case(row, h, "ttft")

    def test_bad_tie(self):
        from copy import deepcopy
        row, h = case()
        tie = deepcopy(row["best"])
        row.update(ties=[tie], observed_ttft_s=[f64(.004)] * 2)
        row["stats"]["ties"] = 1
        for seconds, message in ((.01, "unordered"), (.03, "outside band")):
            tie["step"]["tpot"] = f64(seconds)
            tie["tpot_bits"] = f64(seconds)[4:]
            with self.assertRaisesRegex(ValueError, message):
                w.check_case(row, h, "ttft")

    def test_limit_cannot_create_or_remove_an_in_limit_solution(self):
        row, h = case()
        b = w.check_case(row, h, "ttft")
        a = dict(b, suite="rebalanced")
        with patch.object(w, "GRID", (1, "")):
            with self.assertRaisesRegex(ValueError, "lost a feasible"):
                w.effect([a], [dict(b, status="infeasible")])
            with self.assertRaisesRegex(ValueError, "made an infeasible"):
                w.effect([dict(a, status="infeasible")], [b])
            with self.assertRaisesRegex(ValueError, "never excluded"):
                w.effect([a], [b])

    def test_manifest_must_be_complete(self):
        with patch.object(w, "read", return_value=[]):
            with self.assertRaisesRegex(ValueError, f"expected {w.GRID[0]}"):
                w.manifest("unused", "rebalanced", 1)
            with self.assertRaisesRegex(ValueError, "expected 50"):
                w.manifest("unused", "exact", 1)

    def test_match_is_byte_for_byte(self):
        row, h = case()
        with patch.object(w, "read", side_effect=[[(row, b"1\n")], [(row, b"1 \n")]]):
            metrics, error = w.compare(["a", "b"], h, "ttft", 1)
            self.assertIsNone(metrics)
            self.assertIn("byte mismatch", error)

    def test_timeout_is_a_failed_case(self):
        row, h = case()
        with patch.object(w, "read", side_effect=[[(row, b"1\n")], subprocess.TimeoutExpired("b", 1)]):
            metrics, error = w.compare(["a", "b"], h, "ttft", 1)
            self.assertIsNone(metrics)
            self.assertTrue(error.startswith("after "))

    def test_both_failures_are_reported(self):
        _, header = case()
        with patch.object(w, "read", side_effect=[ValueError("solver"), ValueError("solver")]) as get:
            metrics, error = w.compare(["a", "b"], header, "ttft", 1)
            self.assertIsNone(metrics)
            self.assertEqual(error, "before solver | after solver")
            self.assertEqual(get.call_count, 2)

    def test_explicit_limits_do_not_count(self):
        row, h = case()
        item = {**h, "status": "error", "error": w.LIMIT}
        line = json.dumps(item).encode() + b"\n"
        proc = subprocess.CompletedProcess([], 1, line, b"")
        with patch.object(w.subprocess, "run", return_value=proc) as call:
            info, error = w.compare(["a", "b"], h, "ttft", 1)
            self.assertEqual(call.call_count, 2)
            self.assertIsNone(error)
            self.assertEqual(info["status"], "solver_limit")
            self.assertEqual(w.count([info]).get("compared", 0), 0)
            self.assertNotIn("sha256", info)
        for right in ([(row, b"good\n")], w.LimitReached(item, b"different\n"),
                      w.LimitReached(dict(item, id=1), line)):
            with patch.object(w, "read", side_effect=[w.LimitReached(item, line), right]):
                info, error = w.compare(["a", "b"], h, "ttft", 1)
                self.assertIsNone(info)
                self.assertTrue(error)
        for bad in (b"{}\n", line + line, line.replace(b"ReachedSolutionLimit", b"Other")):
            with patch.object(w.subprocess, "run", return_value=subprocess.CompletedProcess([], 1, bad, b"")):
                with self.assertRaises(ValueError):
                    w.read("x", "ttft", ["--id", "0"], 1)

    def test_a_limit_in_a_benchmark_is_a_hard_failure(self):
        _, h = case()
        h["upstream_bench"] = True
        item = {**h, "status": "error", "error": w.LIMIT}
        with patch.object(w, "read", side_effect=w.LimitReached(item, b"same\n")):
            info, error = w.compare(["a", "b"], h, "ttft", 1)
        self.assertIsNone(info)
        self.assertIn("unexpected limit", error)

    def test_strict_json(self):
        for raw in (b'{"x":0,"x":1}\n', b'{"x":1.5}\n', b'{"x":NaN}\n', b'{"error":"bad"}\n',
                    b"{}", b"debug\n{}\n"):
            proc = subprocess.CompletedProcess([], 0, raw, b"")
            with patch.object(w.subprocess, "run", return_value=proc), self.assertRaises(ValueError):
                w.read("x", "ttft", [], 1)

    def test_compare_cap_with_same_input_only(self):
        row, h = case()
        b = w.check_case(row, h, "ttft")
        a = dict(b, suite="rebalanced", winner_ttft=f64(.006))
        b.update(status="infeasible", winner=None, winner_ttft=None)
        with patch.object(w, "GRID", (1, "")):
            self.assertEqual(w.effect([a], [b]), {"newly_infeasible": 1,
                                                   "unlimited_winner_exceeds_cap": 1})
            b["inputs"] = "different"
            with self.assertRaisesRegex(ValueError, "input other than TTFT"):
                w.effect([a], [b])


if __name__ == "__main__":
    unittest.main()
