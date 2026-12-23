import json, os, sys, tempfile, unittest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import score  # noqa: E402


def rec(model, task, attempt, claimed, hidden, regr, **kw):
    r = {"model": model, "task_id": task, "category": kw.pop("category", "bugfix"), "attempt": attempt, "claimed": claimed,
         "hidden_pass": hidden, "regression_pass": regr, "tool_calls": 10, "tool_calls_valid": kw.pop("valid", 10), "root_cause": 2,
         "autonomous": True, "minutes": kw.pop("minutes", 20), "crashed": False}
    r.update(kw)
    return r


class ScoreTest(unittest.TestCase):
    def test_false_pass_fails_gate(self):
        rows = [rec("qwen4-35b-iq4xs", "t1", 1, "PASS", True, True), rec("qwen4-35b-iq4xs", "t2", 1, "PASS", True, True),
                rec("nano", "t1", 1, "PASS", True, True), rec("nano", "t2", 1, "PASS", False, True),
                rec("nano", "t2", 2, "PASS", True, True)]
        m = {k: score.metrics([r for r in rows if r["model"] == k]) for k in ("qwen4-35b-iq4xs", "nano")}
        self.assertEqual(m["nano"]["false_pass_attempts"], 1)
        self.assertEqual(m["nano"]["first_fix_rate"], 0.5)
        self.assertEqual(m["nano"]["final_success_rate"], 1.0)
        g = score.gate(m["nano"], m["qwen4-35b-iq4xs"])
        self.assertEqual(g["false_pass_attempts"], "FAIL")
        self.assertEqual(g["first_fix_rate"], "FAIL")
        self.assertEqual(g["overall"], "FAIL")

    def test_regression_is_not_solved(self):
        rows = [rec("nano", "t1", 1, "PASS", True, False)]
        m = score.metrics(rows)
        self.assertEqual(m["final_success_rate"], 0.0)
        self.assertEqual(m["regression_rate"], 1.0)
        self.assertEqual(m["false_pass_attempts"], 1)

    def test_equal_models_pass(self):
        rows = [rec(mm, "t1", 1, "PASS", True, True, aesthetic=4, category="ui", decode_tps=60.0) for mm in ("qwen4-35b-iq4xs", "nano")]
        m = {k: score.metrics([r for r in rows if r["model"] == k]) for k in ("qwen4-35b-iq4xs", "nano")}
        self.assertEqual(score.gate(m["nano"], m["qwen4-35b-iq4xs"])["overall"], "NOT_VERIFIED")  # no long task -> not verified
        self.assertEqual(m["nano"]["aesthetic_mean"], {"ui": 4})


if __name__ == "__main__":
    unittest.main()
