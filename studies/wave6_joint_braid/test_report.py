"""Check that the published comparison fails closed on unmatched trials."""

import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import report


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.data = json.loads((report.ROOT / "results.json").read_text(encoding="utf-8"))

    def test_missing_null(self):
        self.data["rows"] = [r for r in self.data["rows"] if r["peel"] != "random_post"]
        with self.assertRaises(ValueError):
            report.audit(self.data)

    def test_changed_cost_or_score(self):
        r = self.data["rows"][-1]
        for field in ("kv_bytes", "kl", "score_max_abs"):
            r[field] += 1
            with self.assertRaises(ValueError):
                report.audit(self.data)
            r[field] -= 1
        self.data["rows"].append(r)
        with self.assertRaises(ValueError):
            report.audit(self.data)

    def test_no_tradeoffs(self):
        a = dict(bpw="2", bpe="2", ppl=10, kl=1, top1=60)
        b = dict(a, ppl=11, kl=2)
        self.assertTrue(report.better(a, b))
        for change in (dict(bpe="3"), dict(bpw="3"), dict(top1=59), dict(kl=2), dict(ppl=11)):
            self.assertFalse(report.better(dict(a, **change), b))


if __name__ == "__main__":
    unittest.main()
