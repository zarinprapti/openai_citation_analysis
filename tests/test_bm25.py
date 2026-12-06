"""BM25: formula checked by hand, tokenizer rules, and an end-to-end run."""
import json
import math
import shutil
import tempfile
import unittest
from pathlib import Path

from sca import analyse as A
from sca.bm25 import BM25, run_bm25, tokenize


class Formula(unittest.TestCase):
    def test_score_matches_hand_calculation(self):
        docs = {"d1": ["petite", "jean", "petite"], "d2": ["jean", "denim", "wash", "care"]}
        index = BM25(docs)
        n, df, avg = 2, 1, 3.5
        idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
        tf, length = 2, 3
        expected = idf * tf * 2.2 / (tf + 1.2 * (1 - 0.75 + 0.75 * length / avg))
        self.assertAlmostEqual(index.score(["petite"], "d1"), expected, places=9)
        self.assertEqual(index.score(["petite"], "d2"), 0.0)
        self.assertIsNone(index.score(["petite"], "not-scraped"))   # missing, not zero

    def test_common_words_count_less_and_repeats_saturate(self):
        docs = {f"d{i}": ["jean"] * 1 + ["filler"] * 5 for i in range(9)}
        docs["rare"] = ["jean", "inseam"] + ["filler"] * 4
        docs["spam"] = ["inseam"] * 6
        index = BM25(docs)
        self.assertGreater(index.score(["inseam"], "rare"), index.score(["jean"], "rare"))
        self.assertLess(index.score(["inseam"], "spam"), 6 * index.score(["inseam"], "rare"))


class Tokenizer(unittest.TestCase):
    def test_rules(self):
        self.assertEqual(tokenize("Levi's 501 Jeans"), ["levi", "501", "jean"])
        self.assertEqual(tokenize("Levis Levi"), ["levi", "levi"])          # one brand, one token
        self.assertEqual(tokenize("site:next.co.uk petite jeans"), ["next", "petite", "jean"])
        self.assertEqual(tokenize("Straight-leg, high-waisted"), ["straight", "leg", "high", "waisted"])
        self.assertEqual(tokenize("Brands for the UK"), ["brand"])
        self.assertEqual(tokenize("dress"), ["dress"])            # -ss is not a plural
        self.assertEqual(tokenize("Café"), ["cafe"])


class EndToEnd(unittest.TestCase):
    def test_run(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        texts = {"https://a.com/petite": ("Best petite jeans", "petite jeans inseam short leg petite " * 20),
                 "https://b.com/care": ("How to wash denim", "wash denim cold water care " * 20),
                 "https://c.com/shop": ("Shop all", "jeans tops dresses shoes " * 20)}
        rows = []
        for i, (url, (title, text)) in enumerate(texts.items()):
            pid = f"p{i}"
            rows.append({"page_id": pid, "url_key": url, "extracted": "1", "status": "ok"})
            (tmp / "pages" / "extracted").mkdir(parents=True, exist_ok=True)
            (tmp / "pages" / "extracted" / f"{pid}.json").write_text(json.dumps(
                {"title": title, "headings": {"h1": [title]}, "text": text}), encoding="utf-8")
        rows.append({"page_id": "p9", "url_key": "https://d.com/blocked", "extracted": "0",
                     "status": "failed"})
        A.write_csv(tmp / "pages" / "pages.csv", rows)
        trail = [("https://a.com/petite", 1, 2), ("https://b.com/care", 0, 1),
                 ("https://c.com/shop", 0, 3), ("https://d.com/blocked", 0, 4)]
        A.write_csv(tmp / "ex" / "source_trail.csv", [
            {"trial_id": "t1", "prompt_id": "jeans_petite", "url_key": u, "cited": c,
             "first_call": 1, "position": pos} for u, c, pos in trail])
        A.write_csv(tmp / "ex" / "queries.csv", [
            {"trial_id": "t1", "prompt_id": "jeans_petite", "search_action": 1,
             "query": "best petite jeans short inseam UK"}])
        A.write_csv(tmp / "an" / "source_trials.csv", [
            {"trial_id": "t1", "prompt": "I'm 5 foot 2 and want petite jeans"}])
        summary = run_bm25(tmp / "pages", tmp / "ex", tmp / "an", tmp / "out")
        scores = {r["url_key"]: r for r in A.read_csv(tmp / "out" / "bm25_scores.csv")}
        self.assertEqual(scores["https://a.com/petite"]["bm25_rank_in_call"], "1")
        self.assertEqual(scores["https://d.com/blocked"]["scraped"], "0")
        self.assertEqual(scores["https://d.com/blocked"].get("bm25_query_body", ""), "")
        self.assertEqual(scores["https://d.com/blocked"]["missing_reason"], "failed")
        self.assertEqual(summary["rows_missing_text"], 1)
        keywords = [r for r in A.read_csv(tmp / "out" / "bm25_page_keywords.csv")
                    if r["url_key"] == "https://a.com/petite"]
        self.assertEqual(keywords[0]["term"], "petite")


if __name__ == "__main__":
    unittest.main()
