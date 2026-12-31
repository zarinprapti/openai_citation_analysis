"""Which features go with citation, how strongly, and which contribute most.

Unit of analysis: one page in one response (a "row"). Every row knows its search
position, the search call that found it and whether it was cited; rows whose page was
scraped also carry ~50 page features (analysis/features/page_features.csv) and BM25
scores. Five analyses, each written to its own CSV and chart:

  1. correlation   feature vs citation, raw and WITHIN response (each response's mean
                   removed, so prompt differences cannot create a correlation), with
                   95% intervals from resampling whole prompts; plus citation rate by
                   feature value
  2. logistic      a pre-chosen compact model. Conditional logit grouped by response
                   gives within-response odds ratios; a prompt-fixed-effects logit gives
                   the average probability of being cited with each feature on vs off
  3. shap          gradient-boosted trees on all features, explained with SHAP, judged
                   by leave-one-prompt-out accuracy against a position-only baseline;
                   run with and without the search-position features
  4. flip pages    (A3) pages cited in one repeat of a prompt and not in another. The
                   page and the prompt are identical, so only the search route differs
  5. neighbours    (A4) each cited page against uncited pages from the SAME search call
                   at nearby positions (default within 3), so position is held roughly
                   constant and page content is compared

Everything is observational: results are associations, not causes. Pages from one
website and repeats of one prompt are not independent; intervals resample prompts.
"""

import json
import math
import re
import warnings
from collections import defaultdict
from pathlib import Path

try:
    import numpy as np
    import pandas as pd
except ImportError as error:                                   # pragma: no cover
    raise ImportError("citemodel needs: py -m pip install pandas numpy statsmodels "
                      "scikit-learn shap matplotlib scipy") from error

from .analyse import read_json
from .pagefeatures import brand_owner, brand_slugs, compile_brands

SEED = 20261205
OUTCOME_LEAKS = {"responses_cited_in", "best_position_when_cited", "group", "cited",
                 "responses_seen_in", "best_position"}
ID_COLUMNS = {"page_id", "url_key", "host", "prompts", "fetch_method", "title", "trial_id",
              "prompt_id", "position_band", "pdf_or_forum"}

# search-route features: known for every row, scraped or not
SEARCH_FEATURES = ["log_position", "top_3", "top_10", "website_was_site_target",
                   "from_site_query", "brand_named_in_query", "later_call",
                   "genuine_appearances", "results_in_call", "shop_pages_above"]
BM25_FEATURES = ["bm25_query_full", "bm25_prompt_full", "bm25_query_title"]

# the interpretable model: chosen before looking at its results, one feature per idea
COMPACT = ["log_position", "website_was_site_target", "brand_named_in_query",
           "is_shop_page", "is_brand_own_site", "has_prices", "has_author",
           "has_affiliate_links", "has_measurements", "log_words_full",
           "bm25_query_full", "is_uk_domain"]

GROUPS = {
    "search position": ["log_position", "top_3", "top_10", "later_call", "results_in_call",
                        "shop_pages_above", "genuine_appearances"],
    "searched for it": ["website_was_site_target", "from_site_query", "brand_named_in_query"],
    "query match (BM25)": BM25_FEATURES,
    "page type": ["is_product_page", "is_category_page", "is_article", "is_other_page",
                  "is_shop_page"],
    "website type": ["is_brand_own_site", "is_retailer", "is_publisher", "is_uk_domain"],
    "author and dates": ["has_author", "has_published_date", "has_modified_date", "age_days"],
    "prices and shopping": ["has_prices", "price_mentions_per_1000", "has_product_data",
                            "has_offer_price_data", "has_rating_data"],
    "brands": ["brand_mentions", "distinct_brands", "brand_mentions_per_1000",
               "top_brand_share", "brand_concentration_hhi", "single_brand_page",
               "multi_brand_page", "brand_in_title"],
    "affiliate and sponsorship": ["affiliate_links", "has_affiliate_links",
                                  "has_sponsored_links", "has_disclosure"],
    "fit detail and evidence": ["has_first_hand_testing", "measurements_per_1000",
                                "has_measurements", "fit_terms_per_1000",
                                "need_terms_per_1000", "percentages_per_1000",
                                "quotes_per_1000", "recommendation_words",
                                "is_listicle_title", "uk_terms_per_1000"],
    "size and structure": ["words_main", "words_full", "log_words_full", "n_h2", "n_lists",
                           "n_tables", "n_images", "has_faq", "has_jsonld",
                           "external_links"],
}

LABELS = {
    "log_position": "search position (log; lower = higher up)",
    "top_3": "in top 3 of its search", "top_10": "in top 10 of its search",
    "website_was_site_target": "model searched this website (site:)",
    "from_site_query": "found by a site: search",
    "brand_named_in_query": "page's brand named in a query",
    "later_call": "first found in a later search",
    "genuine_appearances": "searches that returned it",
    "results_in_call": "results in that search",
    "shop_pages_above": "shop pages ranked above it",
    "bm25_query_full": "query match (BM25, full text)",
    "bm25_prompt_full": "prompt match (BM25, full text)",
    "bm25_query_title": "query match (BM25, title)",
    "log_words_full": "page length (log words)",
}


def label(name):
    return LABELS.get(name, name.replace("_", " "))


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def _read(path):
    return pd.read_csv(path, encoding="utf-8-sig")


def build_rows(trail, features, bm25=None, queries=None, brand_config=None):
    """One row per page per response, search features for all, page features if scraped."""
    rows = trail.copy()
    rows["cited"] = rows["cited"].astype(int)
    rows["log_position"] = np.log(rows["position"].astype(float))
    call = rows.groupby(["trial_id", "first_call"])["url_key"].transform("count")
    rows["results_in_call"] = call.astype(float)

    page_cols = [c for c in features.columns
                 if c not in OUTCOME_LEAKS and (c == "url_key" or c not in ID_COLUMNS)]
    rows = rows.merge(features[page_cols], on="url_key", how="left")
    rows["scraped"] = rows["is_shop_page"].notna().astype(int) if "is_shop_page" in rows else 0
    if "words_full" in rows:
        rows["log_words_full"] = np.log1p(rows["words_full"])

    # competition: scraped shop pages that sat above this page in the same search
    rows["shop_pages_above"] = 0.0
    if "is_shop_page" in rows:
        for _, group in rows.groupby(["trial_id", "first_call"]):
            shop_positions = group.loc[group["is_shop_page"] == 1, "position"].values
            rows.loc[group.index, "shop_pages_above"] = [
                float((shop_positions < p).sum()) for p in group["position"].values]

    if bm25 is not None:
        keep = ["trial_id", "url_key"] + [c for c in BM25_FEATURES if c in bm25]
        rows = rows.merge(bm25[keep], on=["trial_id", "url_key"], how="left")

    rows["brand_named_in_query"] = 0
    if queries is not None and brand_config:
        patterns = defaultdict(list)
        for canonical, pattern in compile_brands(brand_config):
            patterns[canonical].append(pattern)
        slugs = brand_slugs(brand_config)
        texts = defaultdict(list)
        for q in queries.itertuples():
            texts[q.trial_id].append((int(q.search_action), str(q.query)))
        hosts = rows["url_key"].str.extract(r"https?://([^/]+)")[0].str.lower()
        hosts = hosts.str.replace(r"^www\.", "", regex=True)
        flags = []
        for row, host in zip(rows.itertuples(), hosts):
            brand = brand_owner(host or "", slugs)
            hit = 0
            if brand:
                for action, text in texts.get(row.trial_id, []):
                    if action <= row.first_call and any(p.search(text) for p in patterns[brand]):
                        hit = 1
                        break
            flags.append(hit)
        rows["brand_named_in_query"] = flags
    return rows


def feature_columns(rows, include_search=True):
    skip = OUTCOME_LEAKS | ID_COLUMNS | {"position", "first_call", "calls_in_response",
                                        "scraped"}
    names = [c for c in rows.columns if c not in skip and pd.api.types.is_numeric_dtype(rows[c])]
    if not include_search:
        names = [c for c in names if c not in SEARCH_FEATURES]
    return [c for c in names if rows[c].nunique(dropna=True) > 1]


def _is_binary(series):
    return set(series.dropna().unique()) <= {0, 1, 0.0, 1.0}


def _impute(frame):
    """Median-fill missing numbers (e.g. age_days when a page shows no date)."""
    out = frame.copy()
    for column in out:
        if out[column].isna().any():
            out[column] = out[column].fillna(out[column].median())
    return out


# --------------------------------------------------------------------------- #
# 1. correlations
# --------------------------------------------------------------------------- #
def _pearson(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.std() == 0 or y.std() == 0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def _within(frame, column):
    """Subtract each response's mean, so only within-response variation remains."""
    return frame[column] - frame.groupby("trial_id")[column].transform("mean")


def _prompt_bootstrap(frame, statistic, reps, rng):
    prompts = frame["prompt_id"].unique()
    groups = {p: frame[frame["prompt_id"] == p] for p in prompts}
    values = []
    for _ in range(reps):
        sample = pd.concat([groups[p] for p in rng.choice(prompts, len(prompts))],
                           ignore_index=True)
        value = statistic(sample)
        if value is not None and not np.isnan(value):
            values.append(value)
    if len(values) < reps * 0.5:
        return np.nan, np.nan
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def correlations(rows, names, reps=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    data = rows[rows["scraped"] == 1].copy()
    out = []
    for name in names:
        frame = data[["trial_id", "prompt_id", "cited", name]].dropna()
        if frame[name].nunique() < 2:
            continue
        within = lambda f: _pearson(_within(f, name), _within(f, "cited"))      # noqa: E731
        low, high = _prompt_bootstrap(frame, within, reps, rng)
        binary = _is_binary(frame[name])
        entry = {"feature": name, "label": label(name), "type": "yes/no" if binary else "number",
                 "n_rows": len(frame), "r_raw": round(_pearson(frame[name], frame["cited"]), 4),
                 "r_spearman": round(float(frame[[name, "cited"]].rank().corr().iloc[0, 1]), 4),
                 "r_within_response": round(within(frame), 4),
                 "ci_low": round(low, 4) if not np.isnan(low) else None,
                 "ci_high": round(high, 4) if not np.isnan(high) else None}
        entry["interval_excludes_zero"] = int(entry["ci_low"] is not None and
                                              (entry["ci_low"] > 0 or entry["ci_high"] < 0))
        out.append(entry)
    table = pd.DataFrame(out)
    return table.reindex(table["r_within_response"].abs().sort_values(ascending=False).index)


def citation_rates(rows, names):
    """Citation rate (share of rows cited) by feature value: on/off, or quartile."""
    data = rows[rows["scraped"] == 1]
    out = []
    for name in names:
        frame = data[[name, "cited"]].dropna()
        if frame[name].nunique() < 2:
            continue
        if _is_binary(frame[name]):
            for value, sub in frame.groupby(name):
                out.append({"feature": name, "label": label(name), "bin": "yes" if value else "no",
                            "order": int(value), "rows": len(sub), "cited": int(sub["cited"].sum()),
                            "citation_rate": round(sub["cited"].mean(), 4)})
        else:
            bins = pd.qcut(frame[name].rank(method="first"), 4, labels=False)
            for b, sub in frame.groupby(bins):
                out.append({"feature": name, "label": label(name),
                            "bin": f"Q{int(b) + 1}: {sub[name].min():.3g} to {sub[name].max():.3g}",
                            "order": int(b), "rows": len(sub), "cited": int(sub["cited"].sum()),
                            "citation_rate": round(sub["cited"].mean(), 4)})
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- #
# 2. logistic regression
# --------------------------------------------------------------------------- #
def _standardise(frame, names):
    out, scales = frame.copy(), {}
    for name in names:
        if not _is_binary(out[name]):
            mean, sd = out[name].mean(), out[name].std() or 1.0
            out[name] = (out[name] - mean) / sd
            scales[name] = sd
    return out, scales


def _independent(data, names):
    """Keep features in order, skipping any that duplicate a combination of earlier ones
    (a model cannot separate perfectly collinear features)."""
    kept, dropped = [], []
    for name in names:
        trial = data[kept + [name]].astype(float).values
        trial = trial - trial.mean(0)
        if np.linalg.matrix_rank(trial) == len(kept) + 1:
            kept.append(name)
        else:
            dropped.append(name)
    return kept, dropped


def _exp(value):
    return math.exp(max(min(value, 50.0), -50.0))


def logistic(rows, names=COMPACT, reps=300, seed=SEED):
    import statsmodels.api as sm
    from statsmodels.discrete.conditional_models import ConditionalLogit

    names = [n for n in names if n in rows and rows[n].nunique(dropna=True) > 1]
    data = _impute(rows[rows["scraped"] == 1][["trial_id", "prompt_id", "cited"] + names])
    data = data.reset_index(drop=True)
    names, dropped = _independent(data, names)
    std, _ = _standardise(data, names)

    # (a) within-response odds ratios
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        conditional = ConditionalLogit(std["cited"], std[names], groups=std["trial_id"]).fit(disp=0)
    ci = conditional.conf_int()
    odds = []
    for name in names:
        binary = _is_binary(data[name])
        odds.append({"feature": name, "label": label(name),
                     "scale": "yes vs no" if binary else "per 1 standard deviation",
                     "odds_ratio": round(_exp(conditional.params[name]), 3),
                     "ci_low": round(_exp(ci.loc[name, 0]), 3),
                     "ci_high": round(_exp(ci.loc[name, 1]), 3),
                     "p_value": round(float(conditional.pvalues[name]), 4)})

    # (b) probability of being cited, prompt fixed effects
    def design(frame):
        dummies = pd.get_dummies(frame["prompt_id"], prefix="prompt", drop_first=True, dtype=float)
        return sm.add_constant(pd.concat([frame[names].astype(float), dummies], axis=1),
                               has_constant="add")

    def effects(frame):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = sm.Logit(frame["cited"].astype(float), design(frame)).fit(disp=0, maxiter=200)
        x = design(frame)
        result = {"__base__": float(model.predict(x).mean())}
        for name in names:
            low_x, high_x = x.copy(), x.copy()
            if _is_binary(frame[name]):
                low_x[name], high_x[name] = 0.0, 1.0
            else:
                low_x[name] = frame[name].quantile(0.25)
                high_x[name] = frame[name].quantile(0.75)
            result[name] = (float(model.predict(low_x).mean()), float(model.predict(high_x).mean()))
        return model, result

    model, point = effects(data)
    rng = np.random.default_rng(seed)
    prompts = data["prompt_id"].unique()
    draws = defaultdict(list)
    for _ in range(reps):
        sample = pd.concat([data[data["prompt_id"] == p].assign(prompt_id=f"{p}#{i}")
                            for i, p in enumerate(rng.choice(prompts, len(prompts)))],
                           ignore_index=True)
        try:
            _, result = effects(sample)
        except Exception:                                      # noqa: BLE001  separation
            continue
        for name in names:
            draws[name].append(result[name][1] - result[name][0])
    probabilities = []
    for name in names:
        low, high = point[name]
        d = draws[name]
        binary = _is_binary(data[name])
        probabilities.append({
            "feature": name, "label": label(name),
            "comparison": "without vs with" if binary else "25th vs 75th percentile",
            "probability_low": round(low, 4), "probability_high": round(high, 4),
            "difference": round(high - low, 4),
            "diff_ci_low": round(float(np.percentile(d, 2.5)), 4) if len(d) > 20 else None,
            "diff_ci_high": round(float(np.percentile(d, 97.5)), 4) if len(d) > 20 else None,
            "bootstrap_fits": len(d)})
    fit = {"rows": len(data), "cited_rows": int(data["cited"].sum()),
           "average_probability": round(point["__base__"], 4),
           "mcfadden_pseudo_r2": round(float(model.prsquared), 4),
           "dropped_as_collinear": dropped,
           "conditional_logit_converged": bool(getattr(conditional, "mle_retvals", {}).get("converged", True))}
    return pd.DataFrame(odds), pd.DataFrame(probabilities), fit


def lopo_auc(rows, names, kind, seed=SEED):
    """Leave-one-prompt-out AUC: train on 7 prompts, score the 8th."""
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    data = rows[rows["scraped"] == 1]
    x = data[names].astype(float)
    y, groups = data["cited"].values, data["prompt_id"].values
    scores = np.zeros(len(y))
    for prompt in np.unique(groups):
        test = groups == prompt
        # A feature absent throughout training carries no signal for this fold.
        medians = x.loc[~test].median().fillna(0.0)
        train_x = x.loc[~test].fillna(medians).to_numpy()
        test_x = x.loc[test].fillna(medians).to_numpy()
        if kind == "logistic":
            mean, sd = train_x.mean(0), train_x.std(0) + 1e-9
            train_x = (train_x - mean) / sd
            test_x = (test_x - mean) / sd
            model = LogisticRegression(max_iter=2000, C=1.0)
        else:
            model = GradientBoostingClassifier(n_estimators=200, max_depth=2, learning_rate=0.05,
                                               subsample=0.8, random_state=seed)
        model.fit(train_x, y[~test])
        scores[test] = model.predict_proba(test_x)[:, 1]
    return round(float(roc_auc_score(y, scores)), 4)


# --------------------------------------------------------------------------- #
# 3. SHAP
# --------------------------------------------------------------------------- #
def shap_analysis(rows, names, seed=SEED):
    import shap
    from sklearn.ensemble import GradientBoostingClassifier

    data = rows[rows["scraped"] == 1]
    x = _impute(data[names]).astype(float)
    model = GradientBoostingClassifier(n_estimators=200, max_depth=2, learning_rate=0.05,
                                       subsample=0.8, random_state=seed)
    model.fit(x.values, data["cited"].values)
    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(x.values)
    if isinstance(values, list):                       # older shap: one array per class
        values = values[1]
    importance = pd.DataFrame({
        "feature": names, "label": [label(n) for n in names],
        "mean_abs_shap": np.abs(values).mean(0),
        # direction: correlation between the feature and its SHAP value
        "direction": [("higher -> more likely cited" if _pearson(x[n], values[:, i]) > 0
                       else "higher -> less likely cited") if x[n].std() > 0 else ""
                      for i, n in enumerate(names)]})
    importance["share_of_total"] = importance["mean_abs_shap"] / importance["mean_abs_shap"].sum()
    importance = importance.sort_values("mean_abs_shap", ascending=False)
    group_of = {f: g for g, members in GROUPS.items() for f in members}
    groups = (importance.assign(group=importance["feature"].map(group_of).fillna("other"))
              .groupby("group")["mean_abs_shap"].sum().sort_values(ascending=False))
    return model, x, values, importance.round(5), groups.round(5)


# --------------------------------------------------------------------------- #
# 4. flip pages (A3)
# --------------------------------------------------------------------------- #
FLIP_FEATURES = ["position", "log_position", "top_3", "website_was_site_target",
                 "from_site_query", "brand_named_in_query", "later_call",
                 "genuine_appearances", "results_in_call", "shop_pages_above",
                 "bm25_query_full", "bm25_query_title"]


def flip_pages(rows, same_prompt=True):
    """Pages cited in some responses and not others, compared with themselves."""
    from scipy.stats import wilcoxon

    key = ["url_key", "prompt_id"] if same_prompt else ["url_key"]
    outcome = rows.groupby(key)["cited"].agg(["min", "max"])
    strata = outcome[(outcome["min"] == 0) & (outcome["max"] == 1)].index
    flips = rows.set_index(key).loc[strata].reset_index()
    flips["stratum"] = flips[key].astype(str).agg(" | ".join, axis=1)
    effects, per_stratum = [], []
    for name in [f for f in FLIP_FEATURES if f in flips]:
        frame = flips[["stratum", "cited", name]].dropna()
        means = frame.groupby(["stratum", "cited"])[name].mean().unstack()
        means = means.dropna()
        if means.empty:
            continue
        diff = means[1] - means[0]
        nonzero = diff[diff != 0]
        p = float(wilcoxon(nonzero).pvalue) if len(nonzero) >= 6 else None
        p = None if p is not None and math.isnan(p) else p
        effects.append({"feature": name, "label": label(name), "strata": len(diff),
                        "mean_when_cited": round(means[1].mean(), 4),
                        "mean_when_not_cited": round(means[0].mean(), 4),
                        "mean_difference": round(diff.mean(), 4),
                        "share_higher_when_cited": round((diff > 0).mean(), 3),
                        "share_lower_when_cited": round((diff < 0).mean(), 3),
                        "wilcoxon_p": round(p, 4) if p is not None else None})
    for stratum, group in flips.groupby("stratum"):
        per_stratum.append({"stratum": stratum, "rows": len(group),
                            "position_when_cited": group.loc[group["cited"] == 1, "position"].mean(),
                            "position_when_not_cited": group.loc[group["cited"] == 0, "position"].mean(),
                            "site_target_when_cited": group.loc[group["cited"] == 1,
                                                                "website_was_site_target"].mean(),
                            "site_target_when_not_cited": group.loc[group["cited"] == 0,
                                                                    "website_was_site_target"].mean()})
    return flips, pd.DataFrame(effects), pd.DataFrame(per_stratum)


# --------------------------------------------------------------------------- #
# 5. same-call neighbours (A4)
# --------------------------------------------------------------------------- #
def neighbours(rows, names, window=3, max_neighbours=4, seed=SEED, reps=2000):
    """Each cited scraped row vs up to `max_neighbours` uncited scraped rows from the same
    search call within `window` positions."""
    from scipy.stats import wilcoxon

    rng = np.random.default_rng(seed)
    data = rows[rows["scraped"] == 1].reset_index(drop=True)
    sets = []
    for idx, row in data[data["cited"] == 1].iterrows():
        pool = data[(data["trial_id"] == row["trial_id"]) & (data["first_call"] == row["first_call"])
                    & (data["cited"] == 0) & ((data["position"] - row["position"]).abs() <= window)]
        if pool.empty:
            continue
        pool = pool.assign(_d=(pool["position"] - row["position"]).abs(),
                           _r=rng.random(len(pool))).sort_values(["_d", "_r"]).head(max_neighbours)
        sets.append((idx, list(pool.index)))
    members = []
    for set_id, (cited_idx, neighbour_idx) in enumerate(sets):
        for i in [cited_idx] + neighbour_idx:
            members.append({**data.loc[i].to_dict(), "set_id": set_id})
    members = pd.DataFrame(members)
    out = []
    for name in names:
        if name not in members or members[name].nunique(dropna=True) < 2:
            continue
        frame = members[["set_id", "cited", name]].dropna()
        cited = frame[frame["cited"] == 1].set_index("set_id")[name]
        others = frame[frame["cited"] == 0].groupby("set_id")[name].mean()
        both = pd.concat([cited, others], axis=1, keys=["c", "n"]).dropna()
        if len(both) < 10:
            continue
        diff = both["c"] - both["n"]
        sd = frame[name].std() or 1.0
        boot = [diff.values[rng.integers(0, len(diff), len(diff))].mean() for _ in range(reps)]
        nonzero = diff[diff != 0]
        out.append({"feature": name, "label": label(name), "type": "yes/no" if _is_binary(frame[name]) else "number",
                    "sets": len(both), "cited_mean": round(both["c"].mean(), 4),
                    "neighbours_mean": round(both["n"].mean(), 4),
                    "difference": round(diff.mean(), 4),
                    "std_difference": round(diff.mean() / sd, 3),
                    "ci_low": round(float(np.percentile(boot, 2.5)) / sd, 3),
                    "ci_high": round(float(np.percentile(boot, 97.5)) / sd, 3),
                    "wilcoxon_p": round(float(wilcoxon(nonzero).pvalue), 4) if len(nonzero) >= 6 else None})
    table = pd.DataFrame(out)
    if not table.empty:
        from .pagefeatures import benjamini_hochberg
        p = table["wilcoxon_p"].fillna(1.0).tolist()
        table["q_value_fdr"] = [round(v, 4) for v in benjamini_hochberg(p)]
        table = table.reindex(table["std_difference"].abs().sort_values(ascending=False).index)
    return members, table


# --------------------------------------------------------------------------- #
# charts
# --------------------------------------------------------------------------- #
CITED, UNCITED, ACCENT, GREY = "#1f6f8b", "#c8553d", "#2a9d8f", "#9aa5b1"


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "axes.titlesize": 12, "figure.dpi": 110})
    return plt


def chart_correlations(table, path, top=25):
    plt = _plt()
    t = table.dropna(subset=["ci_low"]).head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 0.32 * len(t) + 1.6))
    colours = [CITED if v > 0 else UNCITED for v in t["r_within_response"]]
    ax.barh(t["label"], t["r_within_response"], color=colours, alpha=0.85)
    ax.errorbar(t["r_within_response"], t["label"],
                xerr=[t["r_within_response"] - t["ci_low"], t["ci_high"] - t["r_within_response"]],
                fmt="none", ecolor="#333", elinewidth=0.8, capsize=2)
    ax.axvline(0, color="#333", lw=0.8)
    ax.set_xlabel("correlation with being cited, within the same response (95% interval)")
    ax.set_title("Which features go with citation")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def chart_rates(rates, correlations_table, path, top=12):
    plt = _plt()
    binary = correlations_table[correlations_table["type"] == "yes/no"].head(top)["feature"]
    t = rates[rates["feature"].isin(binary)]
    order = list(binary)[::-1]
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(order) + 1.6))
    y = np.arange(len(order))
    for offset, value, colour, name in ((-0.18, "no", GREY, "feature absent"),
                                        (0.18, "yes", ACCENT, "feature present")):
        rate = [t[(t["feature"] == f) & (t["bin"] == value)]["citation_rate"].sum() for f in order]
        ax.barh(y + offset, rate, height=0.36, color=colour, label=name)
    ax.set_yticks(y, [label(f) for f in order])
    ax.set_xlabel("share of appearances that were cited")
    ax.set_title("Citation rate with and without each feature")
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def chart_numeric_rates(rates, names, path):
    plt = _plt()
    names = [n for n in names if n in set(rates["feature"])][:6]
    if not names:
        return
    cols = 3
    fig, axes = plt.subplots(math.ceil(len(names) / cols), cols,
                             figsize=(11, 3.1 * math.ceil(len(names) / cols)), squeeze=False)
    for ax, name in zip(axes.flat, names):
        t = rates[rates["feature"] == name].sort_values("order")
        ax.bar(range(len(t)), t["citation_rate"], color=ACCENT)
        ax.set_xticks(range(len(t)), [b.split(":")[0] for b in t["bin"]])
        ax.set_title(label(name), fontsize=10)
        ax.set_ylabel("citation rate")
    for ax in list(axes.flat)[len(names):]:
        ax.axis("off")
    fig.suptitle("Citation rate by quartile (Q1 = lowest values)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def chart_odds(odds, path):
    plt = _plt()
    t = odds.sort_values("odds_ratio")
    fig, ax = plt.subplots(figsize=(9, 0.4 * len(t) + 1.6))
    colours = [CITED if (r.ci_low > 1) else UNCITED if (r.ci_high < 1) else GREY for r in t.itertuples()]
    ax.errorbar(t["odds_ratio"], range(len(t)),
                xerr=[t["odds_ratio"] - t["ci_low"], t["ci_high"] - t["odds_ratio"]],
                fmt="none", ecolor="#555", elinewidth=1, capsize=3)
    ax.scatter(t["odds_ratio"], range(len(t)), color=colours, zorder=3, s=40)
    ax.axvline(1, color="#333", lw=0.8)
    ax.set_xscale("log")
    ax.set_yticks(range(len(t)), [f"{l}  ({s})" for l, s in zip(t["label"], t["scale"])])
    ax.set_xlabel("odds ratio of being cited, within the same response (log scale; 1 = no effect)")
    ax.set_title("Logistic regression: each feature, others held fixed")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def chart_probabilities(probs, path):
    plt = _plt()
    t = probs.reindex(probs["difference"].abs().sort_values().index)
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(t) + 1.6))
    y = np.arange(len(t))
    ax.hlines(y, t["probability_low"], t["probability_high"], color=GREY, lw=2)
    ax.scatter(t["probability_low"], y, color=GREY, s=36, label="without / low", zorder=3)
    ax.scatter(t["probability_high"], y, color=ACCENT, s=36, label="with / high", zorder=3)
    ax.set_yticks(y, [f"{l}  ({c})" for l, c in zip(t["label"], t["comparison"])])
    ax.set_xlabel("average predicted probability of being cited")
    ax.set_title("Probability of being cited, feature off vs on (others as observed)")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def chart_shap(values, x, importance, groups, folder, prefix, title):
    import shap
    plt = _plt()
    top = importance.head(20)
    fig, ax = plt.subplots(figsize=(9, 0.34 * len(top) + 1.6))
    t = top.iloc[::-1]
    ax.barh(t["label"], t["mean_abs_shap"],
            color=[CITED if "more" in d else UNCITED for d in t["direction"]])
    ax.set_xlabel("mean |SHAP value| (average push on the log-odds of citation)")
    ax.set_title(f"{title}: feature contribution")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=CITED, label="higher value -> more likely cited"),
                       Patch(color=UNCITED, label="higher value -> less likely cited")],
              frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(folder / f"{prefix}_importance.png", bbox_inches="tight")
    plt.close(fig)

    shown = [label(c) for c in x.columns]
    plt.figure()
    shap.summary_plot(values, x.values, feature_names=shown, max_display=20, show=False,
                      plot_size=(10, 7))
    plt.title(f"{title}: SHAP values for every page appearance", fontweight="bold")
    plt.tight_layout()
    plt.savefig(folder / f"{prefix}_beeswarm.png", bbox_inches="tight")
    plt.close("all")

    fig, ax = plt.subplots(figsize=(8, 0.45 * len(groups) + 1.4))
    g = groups.iloc[::-1]
    ax.barh(g.index, g.values, color=ACCENT)
    ax.set_xlabel("sum of mean |SHAP| within the group")
    ax.set_title(f"{title}: contribution by feature group")
    fig.tight_layout()
    fig.savefig(folder / f"{prefix}_groups.png", bbox_inches="tight")
    plt.close(fig)

    names = list(importance["feature"].head(4))
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, name in zip(axes.flat, names):
        i = list(x.columns).index(name)
        jitter = np.random.default_rng(1).normal(0, 0.03, len(x)) if _is_binary(x[name]) else 0
        ax.scatter(x[name] + jitter, values[:, i], s=8, alpha=0.5, color=CITED)
        ax.axhline(0, color="#333", lw=0.7)
        ax.set_xlabel(label(name))
        ax.set_ylabel("SHAP value")
    fig.suptitle(f"{title}: how the top features push citation", fontweight="bold")
    fig.tight_layout()
    fig.savefig(folder / f"{prefix}_dependence.png", bbox_inches="tight")
    plt.close(fig)


def chart_flips(per_stratum, effects, path):
    plt = _plt()
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, max(4, 0.16 * len(per_stratum) + 1.5)),
                                      gridspec_kw={"width_ratios": [1.2, 1]})
    t = per_stratum.sort_values("position_when_cited").reset_index(drop=True)
    y = np.arange(len(t))
    left.hlines(y, t["position_when_cited"], t["position_when_not_cited"], color=GREY, lw=1)
    left.scatter(t["position_when_cited"], y, color=CITED, s=18, label="when cited", zorder=3)
    left.scatter(t["position_when_not_cited"], y, color=UNCITED, s=18, label="when not cited", zorder=3)
    left.set_yticks([])
    left.set_xlabel("search position (1 = top)")
    left.set_title("Same page, same prompt: position when cited vs not")
    left.legend(frameon=False)
    e = effects[effects["feature"].isin(["top_3", "website_was_site_target", "from_site_query",
                                         "brand_named_in_query", "later_call"])]
    yy = np.arange(len(e))
    right.barh(yy - 0.18, e["mean_when_not_cited"], height=0.36, color=UNCITED, label="when not cited")
    right.barh(yy + 0.18, e["mean_when_cited"], height=0.36, color=CITED, label="when cited")
    right.set_yticks(yy, [label(f) for f in e["feature"]])
    right.set_xlabel("share of appearances")
    right.set_title("What changed between the two")
    right.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def chart_neighbours(table, path, top=20):
    plt = _plt()
    t = table.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 0.34 * len(t) + 1.6))
    colours = [CITED if v > 0 else UNCITED for v in t["std_difference"]]
    ax.barh(t["label"], t["std_difference"], color=colours, alpha=0.85)
    ax.errorbar(t["std_difference"], t["label"],
                xerr=[t["std_difference"] - t["ci_low"], t["ci_high"] - t["std_difference"]],
                fmt="none", ecolor="#333", elinewidth=0.8, capsize=2)
    ax.axvline(0, color="#333", lw=0.8)
    ax.set_xlabel("cited page minus its uncited neighbours (standard deviations, 95% interval)")
    ax.set_title("Same search call, nearby positions: how cited pages differ")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# run
# --------------------------------------------------------------------------- #
def run_citemodel(explore_path, features_path, out_path, bm25_path=None,
                  brands_path="config/brands.json", window=3, reps=1000, seed=SEED):
    out = Path(out_path)
    charts = out / "charts"
    charts.mkdir(parents=True, exist_ok=True)
    trail = _read(Path(explore_path) / "source_trail.csv")
    queries_file = Path(explore_path) / "queries.csv"
    queries = _read(queries_file) if queries_file.exists() else None
    features = _read(Path(features_path) / "page_features.csv")
    bm25 = _read(Path(bm25_path) / "bm25_scores.csv") if bm25_path and \
        (Path(bm25_path) / "bm25_scores.csv").exists() else None
    brand_config = read_json(brands_path) if brands_path and Path(brands_path).exists() else {}

    rows = build_rows(trail, features, bm25, queries, brand_config)
    rows.to_csv(out / "model_rows.csv", index=False, encoding="utf-8-sig")
    names = feature_columns(rows)
    content = feature_columns(rows, include_search=False)
    scraped = rows[rows["scraped"] == 1]
    print(f"rows: {len(rows)} page appearances, {len(scraped)} with page features "
          f"({int(scraped['cited'].sum())} cited) across {rows['trial_id'].nunique()} responses")

    # 1. correlations
    corr = correlations(rows, names, reps, seed)
    corr.to_csv(out / "correlations.csv", index=False, encoding="utf-8-sig")
    rates = citation_rates(rows, names)
    rates.to_csv(out / "citation_rate_by_feature.csv", index=False, encoding="utf-8-sig")
    chart_correlations(corr, charts / "1_correlations.png")
    chart_rates(rates, corr, charts / "1_citation_rate_yes_no.png")
    numeric = [f for f in corr[corr["type"] == "number"]["feature"]]
    chart_numeric_rates(rates, numeric, charts / "1_citation_rate_quartiles.png")

    # 2. logistic regression
    odds, probs, fit = logistic(rows, COMPACT, max(100, reps // 3), seed)
    odds.to_csv(out / "logistic_odds_ratios.csv", index=False, encoding="utf-8-sig")
    probs.to_csv(out / "logistic_probabilities.csv", index=False, encoding="utf-8-sig")
    chart_odds(odds, charts / "2_logistic_odds_ratios.png")
    chart_probabilities(probs, charts / "2_logistic_probabilities.png")
    position_only = ["log_position", "website_was_site_target", "brand_named_in_query"]
    fit["lopo_auc_search_only_logistic"] = lopo_auc(rows, position_only, "logistic", seed)
    fit["lopo_auc_compact_logistic"] = lopo_auc(rows, [c for c in COMPACT if c in rows], "logistic", seed)

    # 3. SHAP, with and without search-route features
    shap_summary = {}
    for prefix, title, chosen in (("3_shap_all", "All features", names),
                                  ("3_shap_content", "Page content only", content)):
        model, x, values, importance, groups = shap_analysis(rows, chosen, seed)
        importance.to_csv(out / f"{prefix}_importance.csv", index=False, encoding="utf-8-sig")
        groups.rename("mean_abs_shap").to_csv(out / f"{prefix}_groups.csv", encoding="utf-8-sig")
        chart_shap(values, x, importance, groups, charts, prefix, title)
        shap_summary[prefix] = {"lopo_auc_trees": lopo_auc(rows, chosen, "trees", seed),
                                "top_features": list(importance["feature"].head(8)),
                                "top_groups": list(groups.index[:5])}

    # 4. flip pages
    flips, flip_effects, flip_strata = flip_pages(rows, same_prompt=True)
    flips.to_csv(out / "flip_rows.csv", index=False, encoding="utf-8-sig")
    flip_effects.to_csv(out / "flip_effects.csv", index=False, encoding="utf-8-sig")
    flip_strata.to_csv(out / "flip_pages.csv", index=False, encoding="utf-8-sig")
    if not flip_strata.empty:
        chart_flips(flip_strata, flip_effects, charts / "4_flip_pages.png")

    # 5. neighbours
    members, neighbour_table = neighbours(rows, list(dict.fromkeys(content + BM25_FEATURES + ["position"])),
                                          window, 4, seed)
    members.to_csv(out / "neighbour_sets.csv", index=False, encoding="utf-8-sig")
    neighbour_table.to_csv(out / "neighbour_effects.csv", index=False, encoding="utf-8-sig")
    if not neighbour_table.empty:
        chart_neighbours(neighbour_table[neighbour_table["feature"] != "position"],
                         charts / "5_neighbours.png")

    summary = {
        "rows": len(rows), "rows_with_page_features": len(scraped),
        "cited_rows_with_page_features": int(scraped["cited"].sum()),
        "responses": int(rows["trial_id"].nunique()), "prompts": int(rows["prompt_id"].nunique()),
        "logistic": fit, "shap": shap_summary,
        "flip_strata_same_prompt": int(len(flip_strata)),
        "flip_pages": int(flips["url_key"].nunique()) if not flips.empty else 0,
        "neighbour_sets": int(members["set_id"].nunique()) if not members.empty else 0,
        "neighbour_window_positions": window,
        "neighbour_position_gap": (neighbour_table.set_index("feature").loc["position", "difference"]
                                   if "position" in set(neighbour_table.get("feature", [])) else None),
        "seed": seed,
        "notes": ["Associations, not causes. Repeats of one prompt are not independent; "
                  "intervals resample whole prompts (8), so they are approximate.",
                  "Page features exist only for scraped pages; cited pages were missing more "
                  "often (blocked retailers).",
                  "SHAP splits credit between correlated features (e.g. shop page, prices, "
                  "no author), so read the group chart alongside the feature chart."]}
    (out / "citemodel_summary.json").write_text(json.dumps(summary, indent=2, default=float),
                                                encoding="utf-8")
    _print(corr, odds, probs, fit, shap_summary, flip_effects, flip_strata, neighbour_table,
           summary, out)
    return summary


def _print(corr, odds, probs, fit, shap_summary, flip_effects, flip_strata, nb, summary, out):
    print("\n1. CORRELATION WITH BEING CITED (within response; 95% interval resampling prompts)")
    for r in corr.head(12).itertuples():
        star = "*" if r.interval_excludes_zero else " "
        print(f"  {star} {r.label[:44]:<44} r={r.r_within_response:+.3f}  [{r.ci_low:+.3f}, {r.ci_high:+.3f}]")
    print("\n2. LOGISTIC REGRESSION (within-response odds ratios; * = interval excludes 1)")
    for r in odds.sort_values("odds_ratio", ascending=False).itertuples():
        star = "*" if r.ci_low > 1 or r.ci_high < 1 else " "
        print(f"  {star} {r.label[:44]:<44} OR {r.odds_ratio:>6.2f} [{r.ci_low:.2f}, {r.ci_high:.2f}] ({r.scale})")
    print(f"  average probability of a page appearance being cited: {fit['average_probability']:.1%}")
    for r in probs.reindex(probs['difference'].abs().sort_values(ascending=False).index).head(6).itertuples():
        print(f"    {r.label[:44]:<44} {r.probability_low:.1%} -> {r.probability_high:.1%}")
    print(f"  leave-one-prompt-out AUC: search-only {fit['lopo_auc_search_only_logistic']}, "
          f"compact model {fit['lopo_auc_compact_logistic']}")
    print("\n3. SHAP (gradient-boosted trees)")
    for key, s in shap_summary.items():
        print(f"  {key}: leave-one-prompt-out AUC {s['lopo_auc_trees']}; top groups {s['top_groups'][:3]}")
        print(f"      top features: {', '.join(s['top_features'][:6])}")
    print(f"\n4. FLIP PAGES: {len(flip_strata)} page-prompt pairs cited in one repeat and not another")
    for r in flip_effects.itertuples():
        if r.feature in ("position", "top_3", "website_was_site_target", "brand_named_in_query",
                         "bm25_query_full", "later_call"):
            print(f"    {r.label[:40]:<40} when cited {r.mean_when_cited:.3g}  not cited "
                  f"{r.mean_when_not_cited:.3g}  (p={r.wilcoxon_p})")
    print(f"\n5. NEIGHBOURS: {summary['neighbour_sets']} cited pages vs uncited pages in the same "
          f"search within {summary['neighbour_window_positions']} positions")
    for r in nb[nb["feature"] != "position"].head(8).itertuples():
        print(f"    {r.label[:40]:<40} cited {r.cited_mean:.3g} vs {r.neighbours_mean:.3g}  "
              f"std diff {r.std_difference:+.2f}  q={r.q_value_fdr}")
    print(f"\ntables in {out}; charts in {out / 'charts'}")
