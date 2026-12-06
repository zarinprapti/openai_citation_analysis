"""citemodel: rows, correlations, logistic, SHAP, flip pages, neighbours."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    import pandas as pd
    import shap  # noqa: F401
    import sklearn  # noqa: F401
    import statsmodels  # noqa: F401
    import matplotlib  # noqa: F401
    HAVE = True
except ImportError:
    HAVE = False

if HAVE:
    from sca.citemodel import (OUTCOME_LEAKS, build_rows, correlations, feature_columns,
                               flip_pages, neighbours, run_citemodel)

BRANDS = {"Levi's": ["Levis"], "Gap": []}


def synthetic(seed=1, prompts=4, repeats=3, per_call=10):
    """Trail + page features where shop pages near the top get cited."""
    rng = np.random.default_rng(seed)
    pages = [f"https://{'levi.com' if i % 5 == 0 else f'site{i}.co.uk'}/p{i}" for i in range(40)]
    trail, queries = [], []
    for p in range(prompts):
        for r in range(repeats):
            trial = f"P{p}-R{r}"
            queries.append({"trial_id": trial, "prompt_id": f"P{p}", "search_action": 1,
                            "query": "levis jeans uk" if p % 2 else "best jeans uk",
                            "is_site_query": 0, "site_target": ""})
            chosen = rng.choice(len(pages), per_call, replace=False)
            for pos, i in enumerate(chosen, 1):
                shop = i % 2 == 0
                chance = 0.6 if (shop and pos <= 4) else 0.05
                trail.append({"trial_id": trial, "prompt_id": f"P{p}", "url_key": pages[i],
                              "cited": int(rng.random() < chance), "first_call": 1,
                              "calls_in_response": 1, "position": pos,
                              "position_band": "1-3" if pos <= 3 else "4+",
                              "top_3": int(pos <= 3), "top_10": int(pos <= 10),
                              "from_site_query": 0, "website_was_site_target": 0,
                              "later_call": 0, "genuine_appearances": 1, "pdf_or_forum": 0})
    features = pd.DataFrame({
        "page_id": range(len(pages)), "url_key": pages, "host": "", "group": "x",
        "responses_cited_in": 99, "best_position_when_cited": 1, "title": "t",
        "is_shop_page": [int(i % 2 == 0) for i in range(len(pages))],
        "has_author": [int(i % 2 == 1) for i in range(len(pages))],
        "is_brand_own_site": [int(i % 5 == 0) for i in range(len(pages))],
        "has_prices": [int(i % 2 == 0 or i % 7 == 0) for i in range(len(pages))],
        "words_full": rng.integers(100, 3000, len(pages)),
        "age_days": [np.nan if i % 3 else float(i * 10) for i in range(len(pages))]})
    return pd.DataFrame(trail), features, pd.DataFrame(queries)


@unittest.skipUnless(HAVE, "needs pandas, statsmodels, scikit-learn, shap, matplotlib")
class Rows(unittest.TestCase):
    def setUp(self):
        self.trail, self.features, self.queries = synthetic()
        self.rows = build_rows(self.trail, self.features, None, self.queries, BRANDS)

    def test_outcome_columns_never_become_features(self):
        names = feature_columns(self.rows)
        self.assertFalse(OUTCOME_LEAKS & set(names))
        self.assertNotIn("position", names)              # log_position is used instead
        self.assertIn("log_position", names)
        self.assertNotIn("log_position", feature_columns(self.rows, include_search=False))

    def test_brand_named_in_query_and_competition(self):
        levi = self.rows[self.rows["url_key"].str.contains("levi.com")]
        named = levi.groupby("prompt_id")["brand_named_in_query"].max()
        self.assertEqual(named.get("P1"), 1)            # "levis jeans uk"
        self.assertEqual(named.get("P0"), 0)            # "best jeans uk"
        top = self.rows[self.rows["position"] == 1]
        self.assertTrue((top["shop_pages_above"] == 0).all())
        self.assertTrue((self.rows["results_in_call"] == 10).all())

    def test_within_response_correlation_finds_the_planted_signal(self):
        table = correlations(self.rows, ["is_shop_page", "log_position"], reps=50).set_index("feature")
        self.assertGreater(table.loc["is_shop_page", "r_within_response"], 0.1)
        self.assertLess(table.loc["log_position", "r_within_response"], -0.1)


@unittest.skipUnless(HAVE, "needs pandas, statsmodels, scikit-learn, shap, matplotlib")
class Matching(unittest.TestCase):
    def test_flip_pages_compare_a_page_with_itself(self):
        rows = pd.DataFrame([
            {"url_key": "a", "prompt_id": "P", "trial_id": "1", "cited": 1, "position": 2,
             "log_position": 0.69, "top_3": 1, "website_was_site_target": 0},
            {"url_key": "a", "prompt_id": "P", "trial_id": "2", "cited": 0, "position": 8,
             "log_position": 2.08, "top_3": 0, "website_was_site_target": 0},
            {"url_key": "b", "prompt_id": "P", "trial_id": "1", "cited": 1, "position": 1,
             "log_position": 0.0, "top_3": 1, "website_was_site_target": 0},
            {"url_key": "b", "prompt_id": "P", "trial_id": "2", "cited": 1, "position": 1,
             "log_position": 0.0, "top_3": 1, "website_was_site_target": 0}])
        flips, effects, strata = flip_pages(rows)
        self.assertEqual(set(flips["url_key"]), {"a"})   # b was always cited
        effect = effects.set_index("feature")
        self.assertEqual(effect.loc["position", "mean_difference"], -6)

    def test_neighbours_come_from_the_same_call_and_nearby_positions(self):
        trail, features, queries = synthetic(seed=3)
        rows = build_rows(trail, features, None, queries, BRANDS)
        members, table = neighbours(rows, ["is_shop_page", "position"], window=2)
        for _, group in members.groupby("set_id"):
            self.assertEqual(group["cited"].sum(), 1)
            self.assertEqual(group["trial_id"].nunique(), 1)
            self.assertEqual(group["first_call"].nunique(), 1)
            cited_position = group.loc[group["cited"] == 1, "position"].iloc[0]
            self.assertTrue(((group["position"] - cited_position).abs() <= 2).all())
            self.assertLessEqual(len(group), 5)


@unittest.skipUnless(HAVE, "needs pandas, statsmodels, scikit-learn, shap, matplotlib")
class EndToEnd(unittest.TestCase):
    def test_run_writes_tables_and_charts(self):
        folder = Path(tempfile.mkdtemp())
        try:
            trail, features, queries = synthetic(prompts=5, repeats=3, per_call=14)
            (folder / "explore").mkdir()
            (folder / "features").mkdir()
            trail.to_csv(folder / "explore" / "source_trail.csv", index=False)
            queries.to_csv(folder / "explore" / "queries.csv", index=False)
            features.to_csv(folder / "features" / "page_features.csv", index=False)
            (folder / "brands.json").write_text(json.dumps(BRANDS))
            summary = run_citemodel(folder / "explore", folder / "features", folder / "out",
                                    None, folder / "brands.json", reps=30)
            out = folder / "out"
            for name in ("correlations.csv", "logistic_odds_ratios.csv",
                         "logistic_probabilities.csv", "3_shap_all_importance.csv",
                         "flip_effects.csv", "neighbour_effects.csv", "citemodel_summary.json"):
                self.assertTrue((out / name).exists(), name)
            self.assertTrue((out / "charts" / "3_shap_all_beeswarm.png").exists())
            self.assertGreater(summary["neighbour_sets"], 0)
            self.assertIn("is_shop_page", summary["shap"]["3_shap_all"]["top_features"]
                          + summary["shap"]["3_shap_content"]["top_features"])
        finally:
            shutil.rmtree(folder, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
