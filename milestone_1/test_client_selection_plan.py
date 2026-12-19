"""Run with: python -B -m unittest -v test_client_selection_plan"""
import json
import random
import subprocess
import sys
import unittest

from client_selection_plan import CLIENTS, PRIMARY_CAP, Selector, plan, synthetic_availability


class ClientSelectionTests(unittest.TestCase):
    def test_primary_budget_counts(self):
        for rank, policy, rounds, participants in (
            (8, "all", 20, 80), (8, "balanced", 40, 80),
            (8, "random", 40, 80), (16, "all", 10, 40),
            (16, "balanced", 20, 40), (16, "random", 20, 40),
        ):
            with self.subTest(rank=rank, policy=policy):
                p = plan(rank, policy, 113)
                self.assertEqual((len(p.rounds), p.participations, p.adapter_bytes),
                                 (rounds, participants, PRIMARY_CAP))
                self.assertEqual((p.inclusive_bytes, p.stop_reason), (PRIMARY_CAP, "byte_cap"))

    def test_balanced_each_permutation_block(self):
        p = plan(8, "balanced", 113)
        for i in range(0, len(p.rounds), 2):
            pair = p.rounds[i:i + 2]
            self.assertEqual(sorted(c for r in pair for c in r.selected), list(CLIENTS))
        self.assertEqual([x.selected_rounds for x in p.coverage], [20] * 4)

    def test_replay_and_separate_rng(self):
        for policy in ("all", "random", "balanced"):
            random.seed(71)
            expected_global = random.Random(71).random()
            a = plan(8, policy, 4)
            self.assertEqual(random.random(), expected_global)
            self.assertEqual(a, plan(8, policy, 4))
        self.assertNotEqual(plan(8, "random", 4).rounds, plan(8, "random", 5).rounds)

    def test_availability_deficit_and_replay(self):
        trace = ((0, 1, 2, 3), (0, 1, 2), (0, 1, 3), (2, 3)) * 10
        p = plan(8, "balanced", 2, availability=trace)
        q = plan(8, "balanced", 2, availability=[tuple(reversed(r)) for r in trace])
        self.assertEqual(p, q)
        self.assertEqual(sum(r.selected_rounds for r in p.coverage), 80)
        for row in p.rounds:
            self.assertEqual(len(row.selected), 2)
            self.assertEqual(len(set(row.selected)), 2)
            self.assertLessEqual(set(row.selected), set(row.eligible))
        self.assertEqual([x.eligible_rounds for x in p.coverage], [30] * 4)
        self.assertTrue(all(x.max_eligible_wait <= 2 for x in p.coverage))

    def test_invalid_availability_and_ids(self):
        for trace in (((0,),), ((0, 0),), ((0, 9),)):
            with self.subTest(trace=trace), self.assertRaises(ValueError):
                plan(8, "balanced", 5, availability=trace)
        with self.assertRaises(ValueError):
            Selector("random", 5, 4)
        with self.assertRaises(ValueError):
            plan(8, "all", 4, availability=((),))
        with self.assertRaises(ValueError):
            plan(8, "random", 3, byte_cap=-1)
        with self.assertRaises(ValueError):
            plan(4, "random", 3)

    def test_inclusive_cap_prevents_last_dispatch(self):
        kwargs = dict(startup_control_bytes=7, per_round_control_bytes=13, per_client_control_bytes=4)
        adapter = plan(8, "random", 18, **kwargs)
        inclusive = plan(8, "random", 18, budget="inclusive", **kwargs)
        self.assertEqual(adapter.inclusive_bytes, PRIMARY_CAP + 7 + 40 * 21)
        self.assertEqual(len(inclusive.rounds), 39)
        self.assertEqual(inclusive.rounds, adapter.rounds[:39])
        self.assertLessEqual(inclusive.inclusive_bytes, PRIMARY_CAP)
        self.assertGreater(inclusive.inclusive_bytes + 4_616_192 + 21, PRIMARY_CAP)

    def test_zero_round_caps_and_equal_round(self):
        self.assertEqual(plan(8, "all", 3, byte_cap=0).rounds, ())
        with self.assertRaises(ValueError):
            plan(8, "all", 3, byte_cap=0, budget="inclusive", startup_control_bytes=1)
        a = plan(16, "all", 3, max_rounds=10)
        b = plan(16, "balanced", 3, max_rounds=10)
        self.assertEqual(a.adapter_bytes, b.adapter_bytes * 2)
        self.assertEqual((a.stop_reason, b.stop_reason), ("max_rounds", "max_rounds"))

    def test_synthetic_trace_is_replayable(self):
        trace = synthetic_availability(80, 907)
        self.assertEqual(trace, synthetic_availability(80, 907))
        self.assertNotEqual(trace, synthetic_availability(80, 908))
        self.assertTrue(all(2 <= len(r) <= 4 for r in trace))
        self.assertEqual(len(plan(8, "balanced", 3, availability=trace).rounds), 40)

    def test_cli_json(self):
        args = [sys.executable, "-B", "client_selection_plan.py", "--rank", "8",
                "--policy", "balanced", "--seed", "113", "--max-rounds", "2"]
        result = json.loads(subprocess.check_output(args))
        self.assertEqual(result["round_count"], 2)
        self.assertEqual(result["participations"], 4)
        self.assertEqual(result["adapter_bytes"], 9_232_384)
        self.assertEqual([c["selection_rate"] for c in result["coverage"]], [0.5] * 4)


if __name__ == "__main__":
    unittest.main()
