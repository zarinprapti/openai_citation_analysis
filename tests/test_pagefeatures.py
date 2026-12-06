"""Page features and cited-vs-uncited contrasts."""
import json
import random
import shutil
import tempfile
import unittest
from pathlib import Path

from sca import analyse as A
from sca.pagefeatures import (benjamini_hochberg, brand_counts, brand_owner, brand_slugs,
                              compile_brands, contrast, page_features, permutation_p, pick,
                              run_features)

BRANDS = {"Levi's": ["Levis"], "Gap": [], "Lee": [], "Next": [], "Marks & Spencer": ["M&S"],
          "COS": [], "H&M": ["HM"]}


class Brands(unittest.TestCase):
    def setUp(self):
        self.patterns = compile_brands(BRANDS)

    def test_whole_words_only_and_ordinary_words_are_not_brands(self):
        text = ("The sleeve gaps at the waist and the cost is high. Next, measure the gap. "
                "Fleece lining. We rate Levi's and Levis 501, sold at Next and M&S.")
        counts = brand_counts(text, self.patterns)
        self.assertEqual(counts["Levi's"], 2)
        self.assertEqual(counts["Next"], 1)              # "Next, measure" is not the shop
        self.assertEqual(counts["Marks & Spencer"], 1)
        self.assertNotIn("Lee", counts)                  # sleeve / Fleece
        self.assertNotIn("Gap", counts)                  # gaps / the gap
        self.assertNotIn("COS", counts)                  # cost

    def test_brand_owned_sites(self):
        slugs = brand_slugs(BRANDS)
        self.assertEqual(brand_owner("levi.com", slugs), "Levi's")
        self.assertEqual(brand_owner("www2.hm.com", slugs), "H&M")
        self.assertEqual(brand_owner("marksandspencer.com", slugs), "Marks & Spencer")
        self.assertIsNone(brand_owner("womanandhome.com", slugs))
        self.assertIsNone(brand_owner("nextdoor.com", slugs))


class OnePage(unittest.TestCase):
    def test_review_article(self):
        ex = {"title": "12 best petite jeans, tested", "text": (
                  "We tested twelve pairs. Our favourite is Levi's 501 with a 28 inch inseam. "
                  "Prices start at £25 at M&S. We may earn a commission. \"These fit me "
                  "perfectly straight out of the bag,\" said one tester. 80% of testers agreed."),
              "headings": {"h1": ["12 best petite jeans"], "h2": ["Best overall", "Best budget"]},
              "counts": {"ul": 1, "table": 1}, "links": [
                  {"href": "https://www.awin1.com/cread.php?x=1", "rel": "sponsored", "external": True},
                  {"href": "https://www.which.co.uk/x", "rel": "", "external": True}],
              "jsonld": {"types": ["Article"]}, "author": {"meta": "Jane"},
              "dates": {"jsonld_published": "2026-09-29"}}
        ex["text_full"] = ex["text"]
        page = {"url_key": "https://www.mag.co.uk/fashion/best-petite-jeans", "first_collected": "2026-10-29"}
        f = page_features(ex, page, compile_brands(BRANDS), brand_slugs(BRANDS), {})
        self.assertEqual((f["is_article"], f["is_product_page"], f["is_uk_domain"]), (1, 0, 1))
        self.assertEqual(f["is_article"] + f["is_product_page"] + f["is_category_page"]
                         + f["is_other_page"], 1)               # exactly one page type
        self.assertEqual((f["has_author"], f["has_published_date"], f["age_days"]), (1, 1, 30))
        self.assertEqual((f["distinct_brands"], f["multi_brand_page"]), (2, 0))
        self.assertEqual(f["brand_concentration_hhi"], 0.5)
        self.assertEqual((f["has_affiliate_links"], f["has_sponsored_links"], f["has_disclosure"]), (1, 1, 1))
        self.assertEqual((f["has_first_hand_testing"], f["has_measurements"], f["has_prices"]), (1, 1, 1))
        self.assertEqual((f["is_listicle_title"], f["external_links"]), (1, 2))
        self.assertGreater(f["quotes_per_1000"], 0)
        self.assertGreater(f["percentages_per_1000"], 0)

    def test_empty_page_does_not_crash_and_unknowns_are_missing_not_zero(self):
        f = page_features({}, {"url_key": "https://x.com/p/123456", "first_collected": ""},
                          compile_brands(BRANDS), brand_slugs(BRANDS), {})
        self.assertIsNone(f["age_days"])
        self.assertIsNone(f["brand_concentration_hhi"])
        self.assertEqual(f["is_product_page"], 1)


class Statistics(unittest.TestCase):
    def test_contrast_finds_the_real_difference_and_not_the_noise(self):
        rng = random.Random(1)
        cited = [{"signal": 1, "noise": rng.random(), "missing": None} for _ in range(30)]
        uncited = [{"signal": int(i < 3), "noise": rng.random(), "missing": None} for i in range(30)]
        rows = {r["feature"]: r for r in contrast(cited, uncited, ["signal", "noise", "missing"], 7, 500)}
        self.assertNotIn("missing", rows)                       # nothing to compare
        self.assertEqual(rows["signal"]["type"], "yes/no")
        self.assertEqual((rows["signal"]["cited"], rows["signal"]["uncited"]), (1.0, 0.1))
        self.assertLess(rows["signal"]["q_value_fdr"], 0.05)
        self.assertGreater(rows["noise"]["q_value_fdr"], 0.10)
        self.assertIn("could be chance", rows["noise"]["reading"])

    def test_permutation_and_fdr_basics(self):
        self.assertGreater(permutation_p([1, 2, 3, 4], [1, 2, 3, 4], random.Random(0), 300), 0.9)
        q = benjamini_hochberg([0.01, 0.04, 0.03, 0.9])
        self.assertEqual([round(x, 3) for x in q], [0.04, 0.053, 0.053, 0.9])

    def test_pick_caps_pages_per_website_and_is_reproducible(self):
        rows = [{"host": "a.com", "pos": 1, "id": i} for i in range(5)] + \
               [{"host": f"s{i}.com", "pos": 2 + i, "id": 10 + i} for i in range(5)]
        one = pick(rows, lambda r: r["pos"], 4, 2, random.Random(3))
        two = pick(rows, lambda r: r["pos"], 4, 2, random.Random(3))
        self.assertEqual([r["id"] for r in one], [r["id"] for r in two])
        self.assertEqual(sum(r["host"] == "a.com" for r in one), 2)
        self.assertEqual([r["pos"] for r in one], [1, 1, 2, 3])


class EndToEnd(unittest.TestCase):
    def test_three_contrasts_and_samples(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        pages, trail = [], []
        body = "Straight leg jeans with a 28 inch inseam and £30 price. " * 12
        filler = "Fashion trends this season are all about street style. " * 12
        for i in range(12):
            for group, text, position, cited in (("c", body, 1 + i % 2, 1), ("t", filler, 1 + i % 3, 0),
                                                 ("b", filler, 30 + i, 0)):
                pid, url = f"{group}{i}", f"https://{group}{i}.co.uk/p/{i}"
                pages.append({"page_id": pid, "url_key": url, "host": f"{group}{i}.co.uk",
                              "status": "ok", "first_collected": "2026-10-29", "fetch_method": "direct"})
                (tmp / "pages" / "extracted").mkdir(parents=True, exist_ok=True)
                (tmp / "pages" / "extracted" / f"{pid}.json").write_text(json.dumps(
                    {"title": "t", "text": text, "text_full": text}), encoding="utf-8")
                trail.append({"trial_id": "t1", "prompt_id": "jeans_petite", "url_key": url,
                              "cited": cited, "position": position})
        pages.append({"page_id": "x", "url_key": "https://blocked.com/a", "host": "blocked.com",
                      "status": "failed"})
        A.write_csv(tmp / "pages" / "pages.csv", pages)
        A.write_csv(tmp / "ex" / "source_trail.csv", trail)
        summary = run_features(tmp / "pages", tmp / "ex", tmp / "out", None, None,
                               sample=5, seed=1, rounds=300)
        self.assertEqual((summary["cited_pages"], summary["never_cited_pages"]), (12, 24))
        samples = A.read_csv(tmp / "out" / "sample_pages.csv")
        by = {s: [r for r in samples if r["sample"] == s] for s in
              ("top_cited", "bottom_never_cited", "top_never_cited")}
        self.assertEqual([len(v) for v in by.values()], [5, 5, 5])
        self.assertTrue(all(int(r["best_position"]) >= 37 for r in by["bottom_never_cited"]))
        self.assertTrue(all(int(r["best_position"]) <= 2 for r in by["top_never_cited"]))
        self.assertTrue(all(r["group"] == "never_cited" for r in by["bottom_never_cited"]))
        table = {r["feature"]: r for r in
                 A.read_csv(tmp / "out" / "contrast_all_cited_vs_never_cited.csv")}
        row = table["has_measurements"]
        self.assertEqual((row["cited"], row["uncited"]), ("1.0", "0.0"))
        self.assertLess(float(row["q_value_fdr"]), 0.05)
        self.assertEqual(row["std_difference"], "9.99")          # perfect separation, capped
        self.assertEqual(table["is_product_page"]["difference"], "0.0")
        self.assertTrue((tmp / "out" / "contrast_top_cited_vs_top_never_cited.csv").is_file())


if __name__ == "__main__":
    unittest.main()
