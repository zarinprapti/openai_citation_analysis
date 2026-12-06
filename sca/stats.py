"""Variation diagnostics and cluster-aware comparison.

Two ideas drive this module.

VARIATION. "I don't get varying results" is a measurable claim, so measure it.
At a fixed reasoning effort with no conversation history, repeats of the SAME
prompt are expected to look alike; the interesting variance lives between
prompts, dates and providers. ``variation.csv`` shows you exactly where your
variance actually is, so sample size gets spent where it buys something.

DEPENDENCE. Source rows are not independent samples. Ten rows from one response
share one model state and one search; the same URL recurs across responses. The
unit of independence is the TRIAL, so every interval here comes from a bootstrap
that resamples whole trials, not rows. 200 rows are not 200 experiments.
"""

import json
import random
from collections import defaultdict
from itertools import combinations
from pathlib import Path

from .analyse import read_csv, write_csv
from .study import write_json

NUMERIC = ["relevance_0_to_2", "evidence_0_to_2"]
CATEGORICAL = ["source_type", "first_hand_testing", "content_status"]
ALLOWED = {
    "content_status": {"accessible", "blocked", "missing", "paywalled"},
    "source_type": {"publisher", "brand_owned", "retailer", "forum", "aggregator", "other", "unknown"},
    "first_hand_testing": {"yes", "no", "unclear"},
    "relevance_0_to_2": {"0", "1", "2"},
    "evidence_0_to_2": {"0", "1", "2"},
}


def _jaccard(a, b):
    if not a and not b:
        return None
    return len(a & b) / len(a | b)


def _mean_pairwise(sets):
    values = [_jaccard(a, b) for a, b in combinations(sets, 2)]
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def variation(analysis_path, out_path):
    analysis = Path(analysis_path)
    rows = [r for r in read_csv(analysis / "source_trials.csv") if r["source_usable"] == "1"]
    brands_path = analysis / "brands.csv"
    brand_rows = read_csv(brands_path) if brands_path.exists() else []

    by_trial_retrieved, by_trial_cited, trial_meta = defaultdict(set), defaultdict(set), {}
    for row in rows:
        by_trial_retrieved[row["trial_id"]].add(row["url_key"])
        if row["cited"] == "1":
            by_trial_cited[row["trial_id"]].add(row["url_key"])
        trial_meta[row["trial_id"]] = (row["arm"], row["provider"], row["model_returned"],
                                       row["prompt_id"], row["collection_date"],
                                       row["protocol_id"], row["prompt_hash"])
    by_trial_brands = defaultdict(set)
    for row in brand_rows:
        by_trial_brands[row["trial_id"]].add(row["brand"])

    cells = defaultdict(list)
    for trial_id, meta in trial_meta.items():
        cells[meta].append(trial_id)

    report = []
    for meta, trials in sorted(cells.items()):
        arm, provider, model, prompt_id, date, protocol_id, prompt_hash = meta
        retrieved = [by_trial_retrieved[t] for t in trials]
        cited = [by_trial_cited[t] for t in trials]
        brands = [by_trial_brands[t] for t in trials] if brands_path.exists() else []
        union = set().union(*retrieved) if retrieved else set()
        counts = defaultdict(int)
        for source_set in retrieved:
            for key in source_set:
                counts[key] += 1
        report.append({
            "arm": arm, "provider": provider, "model_returned": model,
            "protocol_id": protocol_id, "prompt_hash": prompt_hash,
            "prompt_id": prompt_id, "collection_date": date, "n_trials": len(trials),
            "mean_sources_per_trial": round(sum(len(s) for s in retrieved) / len(retrieved), 2),
            "distinct_sources_across_trials": len(union),
            "sources_seen_in_one_trial_only": sum(1 for c in counts.values() if c == 1),
            "source_set_overlap_jaccard": _round(_mean_pairwise(retrieved)),
            "cited_set_overlap_jaccard": _round(_mean_pairwise(cited)),
            "brand_set_overlap_jaccard": _round(_mean_pairwise(brands)) if brands else None,
            "mean_cited_per_trial": round(sum(len(s) for s in cited) / len(cited), 2),
        })

    # Compare trial sets, never unions of multiple repeats. Only compare trials
    # with the same protocol, returned model and date.
    pair_cells = defaultdict(lambda: {"within": [], "between": []})
    for (ta, ma), (tb, mb) in combinations(trial_meta.items(), 2):
        cell_a = (ma[5], ma[2], ma[4])
        cell_b = (mb[5], mb[2], mb[4])
        if cell_a != cell_b:
            continue
        overlap = _jaccard(by_trial_retrieved[ta], by_trial_retrieved[tb])
        if overlap is not None:
            pair_cells[cell_a]["within" if ma[6] == mb[6] else "between"].append(overlap)
    pair_report = []
    for (protocol, model, date), values in sorted(pair_cells.items()):
        record = {"protocol_id": protocol, "model_returned": model, "collection_date": date}
        for kind in ("within", "between"):
            scores = values[kind]
            record[kind + "_prompt_pairs"] = len(scores)
            record[kind + "_prompt_source_overlap"] = _round(sum(scores) / len(scores)) if scores else None
        pair_report.append(record)
    within = [r["source_set_overlap_jaccard"] for r in report
              if r["source_set_overlap_jaccard"] is not None]
    single = [r for r in report if r["n_trials"] < 2]
    summary = {
        "mean_within_prompt_source_overlap": (pair_report[0]["within_prompt_source_overlap"]
                                              if len(pair_report) == 1 else None),
        "cells_with_one_trial_only": len(single),
        "within_prompt_overlap_note": (
            "null because every prompt/date cell has a single trial -- within-prompt "
            "variation needs at least 2 repeats per cell to be measurable"
            if not within else ""),
        "between_prompt_source_overlap": (pair_report[0]["between_prompt_source_overlap"]
                                           if len(pair_report) == 1 else None),
        "n_prompts": len({m[6] for m in trial_meta.values()}), "n_trials": len(trial_meta),
        "reading": ("Use variation_pairs.csv for matched protocol/model/date comparisons. "
                    "Pairs are dependent and these are descriptive overlaps. Stable retrieval "
                    "is a valid finding; repeats still estimate citation stability."),
    }
    out = Path(out_path)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "variation.csv", report)
    write_csv(out / "variation_pairs.csv", pair_report)
    write_json(out / "variation_summary.json", summary)
    print(json.dumps(summary, indent=2))
    return report, summary


def _round(value, places=3):
    return None if value is None else round(value, places)


# --------------------------------------------------------------------------- #
#  Feature join + cluster bootstrap
# --------------------------------------------------------------------------- #

def _load_reviews(path, id_field, issues):
    reviews = {}
    if not path or not Path(path).exists():
        return reviews
    for line, row in enumerate(read_csv(path), start=2):
        review_id = row.get(id_field, "")
        if not review_id:
            issues.append({"file": str(path), "line": line, "problem": "missing review id"})
            continue
        if review_id in reviews:
            issues.append({"file": str(path), "line": line,
                           "problem": f"duplicate {id_field} {review_id}; first one kept"})
            continue
        for field, allowed in ALLOWED.items():
            value = row.get(field, "")
            if value and value.lower() not in allowed:
                issues.append({"file": str(path), "line": line,
                               "problem": f"invalid {field}={value!r}; treated as missing"})
                row[field] = ""
            else:
                row[field] = value.lower()
        reviews[review_id] = row
    return reviews


def compare(analysis_path, out_path, source_features=None, relevance_features=None,
            scope="observed", bootstrap=2000, seed=20260917, overwrite=False):
    if bootstrap < 40:
        raise ValueError("bootstrap must be at least 40")
    analysis, out = Path(analysis_path), Path(out_path)
    if out.exists() and not overwrite:
        raise ValueError(f"{out} exists. Choose a new --out or pass --overwrite.")
    issues = []
    all_rows = [r for r in read_csv(analysis / "source_trials.csv") if r["source_usable"] == "1"]
    rows = list(all_rows)
    if scope == "opened":
        rows = [r for r in rows if r["opened"] == "1"]
    elif scope != "observed":
        raise ValueError("scope must be 'observed' or 'opened'")
    if not rows:
        raise ValueError(
            f"scope '{scope}' matched 0 rows. "
            + ("No open_page events were recorded: this provider may answer from search "
               "snippets without explicitly opening pages. Use --scope observed."
               if scope == "opened" else "Check runs.csv exclusion_reasons."))

    source_reviews = _load_reviews(source_features, "source_review_id", issues)
    relevance_reviews = _load_reviews(relevance_features, "relevance_review_id", issues)

    # Display columns may be reformatted by a spreadsheet and that is harmless.
    # A changed url_key is NOT harmless: it means a different page was reviewed.
    for id_field, reviews in (("source_review_id", source_reviews),
                              ("relevance_review_id", relevance_reviews)):
        expected = {r[id_field]: r["url_key"] for r in rows}
        all_review_ids = {r[id_field] for r in all_rows}
        for review_id, review in list(reviews.items()):
            if review_id not in expected:
                # A review that belongs to the analysis but not to this narrower
                # scope is normal (e.g. --scope opened). Only a review that
                # matches NOTHING in the analysis is a real problem.
                if review_id in all_review_ids:
                    continue
                issues.append({"file": id_field, "line": "",
                               "problem": f"{review_id} is not in this analysis; row ignored"})
                del reviews[review_id]
            elif review.get("url_key") != expected[review_id]:
                issues.append({"file": id_field, "line": "",
                               "problem": f"{review_id}: url_key differs from the template "
                                          f"({review.get('url_key')} vs {expected[review_id]}); row ignored"})
                del reviews[review_id]

    coded = []
    for row in rows:
        source = source_reviews.get(row["source_review_id"], {})
        relevance = relevance_reviews.get(row["relevance_review_id"], {})
        accessible = source.get("content_status") == "accessible"
        record = dict(row)
        record["content_status"] = source.get("content_status", "")
        # Unreachable pages are MISSING, never scored as zero.
        record["source_type"] = source.get("source_type", "") if accessible else ""
        record["evidence_0_to_2"] = source.get("evidence_0_to_2", "") if accessible else ""
        record["first_hand_testing"] = source.get("first_hand_testing", "") if accessible else ""
        record["publication_or_update_date"] = source.get("publication_or_update_date", "")
        record["relevance_0_to_2"] = relevance.get("relevance_0_to_2", "") if accessible else ""
        record["reviewer"] = source.get("reviewer", "") or relevance.get("reviewer", "")
        # Automatic measurements are later researcher fetches, not native model
        # page contents. Preserve provenance and never overwrite row identities.
        for field in ("word_count", "has_author_markup", "domain_class", "auto_published_date",
                      "page_word_count", "page_number_density", "page_has_testing_claim",
                      "page_comparison_density", "page_list_items", "page_headings", "page_has_price"):
            record[field] = source.get(field, "") if accessible else ""
        for field in ("fetched_at", "content_origin", "snapshot_html", "snapshot_text",
                      "html_sha256", "text_sha256", "extraction_method", "fetch_error"):
            record[field] = source.get(field, "")
        coded.append(record)

    # ---- descriptive summary --------------------------------------------- #
    summary = []
    grouped = defaultdict(list)
    for row in coded:
        for field in NUMERIC + CATEGORICAL:
            grouped[(row["group_id"], row["collection_date"], field, row.get(field) or "MISSING")].append(row)
    for (group, date, field, value), items in sorted(grouped.items()):
        cited = sum(r["cited"] == "1" for r in items)
        summary.append({"group_id": group, "collection_date": date,
                        "arm": items[0]["arm"], "prompt_id": items[0]["prompt_id"], "feature": field, "value": value,
                        "rows": len(items), "distinct_documents": len({r["url_key"] for r in items}),
                        "distinct_trials": len({r["trial_id"] for r in items}),
                        "cited_rows": cited, "uncited_rows": len(items) - cited,
                        "citation_rate": round(cited / len(items), 4)})

    # ---- within-trial paired contrasts ------------------------------------ #
    by_trial = defaultdict(list)
    for row in coded:
        by_trial[row["trial_id"]].append(row)
    contrasts = []
    for trial_id, items in sorted(by_trial.items()):
        for field in NUMERIC:
            cited = [int(r[field]) for r in items if r[field] and r["cited"] == "1"]
            uncited = [int(r[field]) for r in items if r[field] and r["cited"] == "0"]
            contrasts.append({
                "trial_id": trial_id, "arm": items[0]["arm"], "prompt_id": items[0]["prompt_id"],
                "group_id": items[0]["group_id"], "collection_date": items[0]["collection_date"],
                "feature": field, "n_cited_scored": len(cited), "n_uncited_scored": len(uncited),
                "cited_mean": _round(sum(cited) / len(cited)) if cited else None,
                "uncited_mean": _round(sum(uncited) / len(uncited)) if uncited else None,
                "difference": _round(sum(cited) / len(cited) - sum(uncited) / len(uncited))
                if cited and uncited else None,
                "unscored_rows": sum(1 for r in items if not r[field]),
            })

    # ---- cluster bootstrap over trials ------------------------------------ #
    rng = random.Random(seed)
    trials = sorted(by_trial)
    estimates = []
    cells = defaultdict(dict)
    for trial_id, items in by_trial.items():
        cells[(items[0]["group_id"], items[0]["collection_date"])][trial_id] = items
    for (group, date), cell_trials in sorted(cells.items()):
        meta = {"group_id": group, "collection_date": date,
                "prompt_id": next(iter(cell_trials.values()))[0]["prompt_id"]}
        for field in NUMERIC:
            paired = {c["trial_id"]: c["difference"] for c in contrasts
                      if c["feature"] == field and c["difference"] is not None}
            estimates.append({**meta, **_bootstrap_paired(field, paired, sorted(cell_trials), bootstrap, rng)})
        for field in CATEGORICAL:
            values = sorted({r.get(field) for items in cell_trials.values() for r in items if r.get(field)})
            for value in values:
                estimates.append({**meta, **_bootstrap_rate(field, value, cell_trials,
                                  sorted(cell_trials), bootstrap, rng)})

    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "coded_source_trials.csv", coded)
    write_csv(out / "feature_summary.csv", summary)
    write_csv(out / "within_trial_contrast.csv", contrasts)
    write_csv(out / "bootstrap_estimates.csv", estimates)
    write_csv(out / "join_issues.csv", issues, ["file", "line", "problem"])

    scored = sum(1 for r in coded if r["relevance_0_to_2"] or r["evidence_0_to_2"])
    coverage = {
        "scope": scope, "rows": len(coded), "distinct_trials": len(trials),
        "distinct_documents": len({r["url_key"] for r in coded}),
        "source_reviews_supplied": len(source_reviews),
        "relevance_reviews_supplied": len(relevance_reviews),
        "rows_with_any_score": scored,
        "score_coverage": round(scored / len(coded), 3) if coded else 0,
        "join_issues": len(issues),
        "bootstrap_resamples": bootstrap,
        "independence_note": ("Intervals resample trials within a fixed protocol/prompt/model/date. "
                              "They do not establish independence across dates, documents or domains, "
                              "nor support inference to untested prompts. Three repeats give very "
                              "unstable intervals; report descriptively and plan inference separately."),
    }
    write_json(out / "coverage.json", coverage)
    if issues:
        print(f"  ! {len(issues)} join issues recorded in join_issues.csv (not fatal)")
    if coverage["score_coverage"] < 0.5:
        print(f"  ! only {coverage['score_coverage']:.0%} of rows carry a manual score; "
              "contrasts below are provisional")
    print(json.dumps(coverage, indent=2))
    return {"coded": coded, "contrasts": contrasts, "estimates": estimates, "coverage": coverage}


def _bootstrap_paired(field, paired, trials, draws, rng):
    """Mean within-trial (cited - uncited) difference, resampling trials."""
    usable = [t for t in trials if t in paired]
    if len(usable) < 3:
        return {"estimand": f"within_trial_mean_difference[{field}]", "n_trials": len(usable),
                "point": None, "ci_low": None, "ci_high": None,
                "note": "fewer than 3 trials contain both a cited and an uncited scored source"}
    point = sum(paired[t] for t in usable) / len(usable)
    samples = []
    for _ in range(draws):
        pick = [paired[rng.choice(usable)] for _ in usable]
        samples.append(sum(pick) / len(pick))
    samples.sort()
    return {"estimand": f"within_trial_mean_difference[{field}]", "n_trials": len(usable),
            "point": _round(point), "ci_low": _round(samples[int(0.025 * draws)]),
            "ci_high": _round(samples[int(0.975 * draws) - 1]),
            "note": "positive means cited sources score higher than uncited ones in the same response"}


def _bootstrap_rate(field, value, by_trial, trials, draws, rng):
    """Citation rate among rows with this feature value, resampling trials."""
    per_trial = {}
    for trial_id, items in by_trial.items():
        matched = [r for r in items if r.get(field) == value]
        if matched:
            per_trial[trial_id] = (sum(r["cited"] == "1" for r in matched), len(matched))
    usable = [t for t in trials if t in per_trial]
    if len(usable) < 3:
        return {"estimand": f"citation_rate[{field}={value}]", "n_trials": len(usable),
                "point": None, "ci_low": None, "ci_high": None,
                "note": "fewer than 3 trials contain this value"}
    num = sum(per_trial[t][0] for t in usable)
    den = sum(per_trial[t][1] for t in usable)
    samples = []
    for _ in range(draws):
        pick = [per_trial[rng.choice(usable)] for _ in usable]
        total = sum(d for _, d in pick)
        samples.append(sum(n for n, _ in pick) / total if total else 0.0)
    samples.sort()
    return {"estimand": f"citation_rate[{field}={value}]", "n_trials": len(usable),
            "point": _round(num / den) if den else None,
            "ci_low": _round(samples[int(0.025 * draws)]),
            "ci_high": _round(samples[int(0.975 * draws) - 1]),
            "note": f"{num}/{den} rows cited"}
