"""Offline assurance review invariants."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from review_team import _reconcile, review, roster
from training import Lab


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.team = roster()
        self.answers = dict.fromkeys(self.team["sample"], "pass")

    def test_automatic_local_review(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        with patch("hardware._gpus", return_value={}):
            lab = Lab(root)
        self.addCleanup(lab.close)
        inbox = lab.models
        incoming = inbox.inbox / "example.review.json"
        sheet = json.dumps(self.team["sample"])
        incoming.write_text(sheet, encoding="utf-8")
        with patch("inbox.time.monotonic", side_effect=[1,3]):
            inbox._scan()
            inbox._scan()
            inbox._scan()
        path, = inbox.ready.glob("review-*.json")
        report = json.loads(path.read_text("utf-8"))
        self.assertEqual(report["counts"], {"pass":32, "fail":3, "unknown":5})
        self.assertEqual(len(report["activity"]),51)
        self.assertEqual(report["source"],incoming.name)
        self.assertEqual(incoming.read_text("utf-8"),sheet)
        self.assertEqual(lab.state()["models"]["jobs"],[])
        self.assertEqual(lab.chat.jobs(),[])
        with self.assertRaises(ValueError):
            inbox._review_sheet(incoming.name, b'{"backups-restore":"fail","backups-restore":"pass"}')

    def test_roster_links_and_reporting_order(self):
        agents = {r["id"]: r for r in self.team["agents"]}
        self.assertEqual(len(agents), 51)
        self.assertEqual(len({a["task"] for a in agents.values()}), 51)
        self.assertEqual(len(self.answers), 40)
        self.assertEqual({c["id"] for c in self.team["checks"]}, self.answers.keys())
        for check in self.team["checks"]:
            self.assertEqual(agents[check["agent"]]["area"], check["area"])
        result = review(self.answers)
        order = [event["agent"] for event in result["activity"]]
        self.assertCountEqual(order, agents)
        self.assertEqual(order[-3:], ["coordinator", "qa", "signoff"])
        for key, agent in agents.items():
            if key == "signoff":
                self.assertIsNone(agent["lead"])
            else:
                self.assertLess(order.index(key), order.index(agent["lead"]))
        self.assertEqual(json.loads(json.dumps(result)), result)

    def test_unanswered_checks_cannot_pass(self):
        result = review({})
        self.assertEqual(result["counts"], {"pass": 0, "fail": 0, "unknown": 40})
        self.assertEqual(len(result["findings"]), 40)
        self.assertTrue(all(item["action"].startswith("Request ") for item in result["findings"]))
        self.assertEqual(result["decision"], "Needs evidence")
        self.assertTrue(all(a["unknown"] == 5 for a in result["areas"]))
        self.assertEqual(result, review(dict.fromkeys(self.answers, "unknown")))

    def test_any_failure_blocks_signoff_and_remediation_matches_check(self):
        for check in self.team["checks"]:
            with self.subTest(check=check["id"]):
                result = review({check["id"]: "fail"})
                self.assertEqual(result["decision"], "Action required")
                self.assertEqual(result["findings"][0], {
                    "check": check["id"], "status": "fail", "action": check["remediation"],
                })
                affected = [a["id"] for a in result["areas"] if a["decision"] == "Action required"]
                self.assertEqual(affected, [check["area"]])
        ready = review(self.answers)
        self.assertEqual(ready["decision"], "Ready")
        self.assertEqual(ready["findings"], [])
        self.assertEqual(ready["counts"]["pass"], 40)

    def test_sample_is_repeatable_and_isolated(self):
        sample = self.team["sample"]
        report = review(sample)
        self.assertEqual(report["counts"], {"pass": 32, "fail": 3, "unknown": 5})
        self.assertEqual(len(report["areas"]), 8)
        self.assertEqual(len(report["findings"]), 8)
        self.assertEqual(report, review(dict(reversed(list(sample.items())))))
        report["areas"].clear()
        self.team["checks"].clear()
        self.assertEqual(len(roster()["checks"]), 40)
        self.assertEqual(len(review(sample)["areas"]), 8)

    def test_malformed_inputs_are_rejected(self):
        for answers in (None, [], "pass", {"other": "pass"}, {1: "fail"},
                        *({"backups-inventory": v} for v in (True, 1, "YES", " fail", [], {}, None))):
            with self.subTest(answers=answers), self.assertRaises(ValueError):
                review(answers)

    def test_qa_detects_inconsistent_totals_and_findings(self):
        answers = {"key": "fail"}
        counts = {"pass": 0, "fail": 1, "unknown": 0}
        finding = {"check": "key", "status": "fail"}
        for totals, items in ((counts, []), (counts, [finding, finding]),
                              ({**counts, "pass": 1}, [finding]),
                              (counts, [{"check": "other", "status": "fail"}])):
            with self.assertRaises(RuntimeError):
                _reconcile(answers, totals, items)


if __name__ == "__main__":
    unittest.main()
