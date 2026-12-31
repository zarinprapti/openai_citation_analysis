import csv
import tempfile
import unittest
from pathlib import Path

from sca.coverage_report import coverage, write_report


class CoverageReport(unittest.TestCase):
    def test_counts_appearances_and_pools_before_comparing(self):
        rows = [dict(prompt_id=p, cited=c, scraped=s, url_key="same")
                for p, c, s in [("a", 1, 0), ("a", 1, 1), ("a", 0, 1),
                                ("b", 1, 1), ("b", 0, 0)]]
        total, a, b = coverage(rows)
        self.assertEqual(total["cited_total"], 3)
        self.assertEqual(total["gap_pp"], 16.67)
        self.assertEqual(a["gap_pp"], -50)
        self.assertEqual(b["gap_pp"], 100)

    def test_missing_group_is_blank_and_zero_coverage_is_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = [dict(prompt_id="a", cited="1", scraped="0")]
            total, note = write_report(rows, Path(tmp))
            self.assertIsNone(total["gap_pp"])
            self.assertIn("unavailable", note)
            with (Path(tmp) / "page_coverage.csv").open(encoding="utf-8-sig") as f:
                overall, prompt = list(csv.DictReader(f))
            self.assertEqual(overall["scope"], "overall")
            self.assertEqual(prompt["uncited_pct"], "")
            self.assertEqual(prompt["gap_pp"], "")
            self.assertEqual(float(prompt["cited_pct"]), 0)

    def test_missing_flag_is_not_counted_as_zero(self):
        with self.assertRaises(ValueError):
            coverage([dict(prompt_id="a", cited=0, scraped="")])
