"""The two-stage funnel: served -> opened -> cited.

The pipeline's original question ("cited vs not cited") collapses two different
decisions into one. A source can fail to be cited for two quite different
reasons, and they have different causes:

    stage 1   served but never opened   -- the impression did not earn a click
    stage 2   opened but not cited      -- the page was read and found wanting

Pooling them answers neither. This module fits them separately, with the
information-set rule from `features.py` enforced: stage 1 may only use what was
visible in the search impression.

A third path exists and is reported rather than hidden: a source cited WITHOUT
being opened, i.e. cited from the snippet alone. That is a substantive finding
about how shallow the citation decision can be, not a data error.

Inference is a cluster bootstrap over trials. Logistic regression is fitted by
IRLS with a small ridge penalty (pure Python, no dependencies); the penalty also
keeps the fit finite under perfect separation, which is common with few trials.
"""

import json
import math
import random
from collections import defaultdict
from pathlib import Path

from .analyse import read_csv, write_csv
from .features import build_matrix, for_stage
from .study import write_json


# --------------------------------------------------------------------------- #
#  Logistic regression (IRLS + ridge), pure Python
# --------------------------------------------------------------------------- #

def _standardise(matrix):
    n, p = len(matrix), len(matrix[0]) if matrix else 0
    means = [sum(row[j] for row in matrix) / n for j in range(p)]
    scales = []
    for j in range(p):
        var = sum((row[j] - means[j]) ** 2 for row in matrix) / max(n - 1, 1)
        scales.append(math.sqrt(var) or 1.0)
    return ([[(row[j] - means[j]) / scales[j] for j in range(p)] for row in matrix],
            means, scales)


def _solve(matrix, vector):
    """Gaussian elimination with partial pivoting."""
    n = len(vector)
    augmented = [list(matrix[i]) + [vector[i]] for i in range(n)]
    for column in range(n):
        pivot = max(range(column, n), key=lambda r: abs(augmented[r][column]))
        if abs(augmented[pivot][column]) < 1e-12:
            return None
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        for row in range(n):
            if row == column:
                continue
            factor = augmented[row][column] / augmented[column][column]
            for k in range(column, n + 1):
                augmented[row][k] -= factor * augmented[column][k]
    return [augmented[i][n] / augmented[i][i] for i in range(n)]


def fit_logistic(matrix, outcomes, ridge=1.0, iterations=60, tolerance=1e-8):
    """Return coefficients on the STANDARDISED scale, intercept first."""
    if not matrix:
        return None
    scaled, means, scales = _standardise(matrix)
    design = [[1.0, *row] for row in scaled]
    n, p = len(design), len(design[0])
    beta = [0.0] * p
    for _ in range(iterations):
        eta = [sum(b * x for b, x in zip(beta, row)) for row in design]
        mu = [1.0 / (1.0 + math.exp(-max(-35.0, min(35.0, e)))) for e in eta]
        weights = [max(m * (1 - m), 1e-6) for m in mu]
        gradient = [sum((outcomes[i] - mu[i]) * design[i][j] for i in range(n))
                    - (ridge * beta[j] if j else 0.0) for j in range(p)]
        hessian = [[sum(weights[i] * design[i][j] * design[i][k] for i in range(n))
                    + ((ridge if j == k and j else 0.0)) for k in range(p)] for j in range(p)]
        step = _solve(hessian, gradient)
        if step is None:
            return None
        beta = [b + s for b, s in zip(beta, step)]
        if max(abs(s) for s in step) < tolerance:
            break
    return {"beta": beta, "means": means, "scales": scales, "n": n,
            "events": int(sum(outcomes))}


def _predict(fit, row):
    z = fit["beta"][0] + sum(
        fit["beta"][j + 1] * (row[j] - fit["means"][j]) / fit["scales"][j]
        for j in range(len(row)))
    return 1.0 / (1.0 + math.exp(-max(-35.0, min(35.0, z))))


# --------------------------------------------------------------------------- #
#  Stage fitting with a cluster bootstrap
# --------------------------------------------------------------------------- #

def _correlation(matrix, i, j):
    n = len(matrix)
    xi = [row[i] for row in matrix]
    xj = [row[j] for row in matrix]
    mi, mj = sum(xi) / n, sum(xj) / n
    cov = sum((a - mi) * (b - mj) for a, b in zip(xi, xj))
    vi = math.sqrt(sum((a - mi) ** 2 for a in xi))
    vj = math.sqrt(sum((b - mj) ** 2 for b in xj))
    return cov / (vi * vj) if vi and vj else 0.0


def collinearity(matrix, names, threshold=0.9):
    """Flag near-duplicate predictors.

    Ridge does not drop a redundant feature, it SPLITS the coefficient between
    the members of the group. Two perfectly correlated features therefore come
    back with identical coefficients and identical intervals, which looks like
    two independent findings and is one. This is easy to miss, so it is reported
    rather than left for the reader to notice.
    """
    pairs = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            r = _correlation(matrix, i, j)
            if abs(r) >= threshold:
                pairs.append({"feature_a": names[i], "feature_b": names[j],
                              "correlation": round(r, 4),
                              "note": ("effectively the same variable; the ridge splits one "
                                       "effect between them, so do not read them as two "
                                       "independent findings")})
    return pairs


def fit_stage(rows, stage, outcome_field, feature_names=None, draws=1000, seed=20260917,
              ridge=1.0, min_events=8, tier="instrumented"):
    """Fit one stage. Raises LeakageError if a requested feature was not visible."""
    features = for_stage(stage, feature_names, tier)
    matrix, kept, names, dropped = build_matrix(rows, features)
    outcomes = [1.0 if str(r.get(outcome_field)) in ("1", "1.0", "True") else 0.0 for r in kept]
    events, non_events = int(sum(outcomes)), int(len(outcomes) - sum(outcomes))
    clusters = defaultdict(list)
    for index, row in enumerate(kept):
        clusters[row.get("trial_id", index)].append(index)

    summary = {"stage": stage, "outcome": outcome_field, "rows_in": len(rows),
               "rows_modelled": len(kept), "rows_dropped_missing": dropped,
               "events": events, "non_events": non_events, "clusters": len(clusters),
               "features": names, "ridge": ridge, "bootstrap_draws": draws,
               "collinear_pairs": collinearity(matrix, names) if matrix else []}

    if events < min_events or non_events < min_events or len(clusters) < 5:
        summary["status"] = "not_fitted"
        summary["reason"] = (
            f"needs at least {min_events} of each outcome and 5 trials; "
            f"have {events} events, {non_events} non-events, {len(clusters)} trials. "
            "Report the descriptive rates instead; a model here would be noise.")
        summary["coefficients"] = []
        return summary

    point = fit_logistic(matrix, outcomes, ridge=ridge)
    if point is None:
        summary["status"] = "not_fitted"
        summary["reason"] = "the fit did not converge (near-collinear features?)"
        summary["coefficients"] = []
        return summary

    rng = random.Random(seed)
    cluster_ids = list(clusters)
    samples = [[] for _ in range(len(point["beta"]))]
    successes = 0
    for _ in range(draws):
        picked = [rng.choice(cluster_ids) for _ in cluster_ids]
        indices = [i for cluster in picked for i in clusters[cluster]]
        sub_matrix = [matrix[i] for i in indices]
        sub_outcomes = [outcomes[i] for i in indices]
        if len(set(sub_outcomes)) < 2:
            continue
        draw = fit_logistic(sub_matrix, sub_outcomes, ridge=ridge, iterations=40)
        if draw is None:
            continue
        successes += 1
        for j, value in enumerate(draw["beta"]):
            samples[j].append(value)

    coefficients = []
    labels = ["(intercept)", *names]
    for j, label in enumerate(labels):
        column = sorted(samples[j])
        low = column[int(0.025 * len(column))] if column else None
        high = column[int(0.975 * len(column)) - 1] if column else None
        estimate = point["beta"][j]
        coefficients.append({
            "feature": label, "log_odds_per_sd": round(estimate, 4),
            "odds_ratio_per_sd": round(math.exp(max(-30, min(30, estimate))), 4),
            "ci_low": round(low, 4) if low is not None else None,
            "ci_high": round(high, 4) if high is not None else None,
            "crosses_zero": None if low is None else int(low <= 0 <= high),
        })
    summary["status"] = "fitted"
    summary["successful_draws"] = successes
    summary["coefficients"] = coefficients
    summary["_fit"] = point
    summary["_matrix"] = matrix
    summary["_kept"] = kept
    return summary


# --------------------------------------------------------------------------- #
#  Descriptive funnel
# --------------------------------------------------------------------------- #

def funnel(rows):
    """Counts and rates at every step, including the snippet-only citation path."""
    served = [r for r in rows if str(r.get("stage1_eligible")) == "1"]
    opened = [r for r in served if str(r.get("opened")) == "1"]
    skipped = [r for r in served if str(r.get("opened")) != "1"]
    cited_after_open = [r for r in opened if str(r.get("cited")) == "1"]
    cited_without_open = [r for r in skipped if str(r.get("cited")) == "1"]
    per_trial = defaultdict(lambda: [0, 0, 0])
    for row in served:
        bucket = per_trial[row.get("trial_id")]
        bucket[0] += 1
        bucket[1] += str(row.get("opened")) == "1"
        bucket[2] += str(row.get("cited")) == "1"
    return {
        "served": len(served),
        "opened": len(opened),
        "skipped_at_stage1": len(skipped),
        "open_rate": _rate(len(opened), len(served)),
        "cited_after_open": len(cited_after_open),
        "cite_rate_given_open": _rate(len(cited_after_open), len(opened)),
        "cited_without_open": len(cited_without_open),
        "cite_rate_given_skip": _rate(len(cited_without_open), len(skipped)),
        "overall_cite_rate": _rate(len(cited_after_open) + len(cited_without_open), len(served)),
        "trials": len(per_trial),
        "mean_served_per_trial": _rate(len(served), len(per_trial)),
        "mean_opened_per_trial": _rate(len(opened), len(per_trial)),
        "reading": (
            "cite_rate_given_skip well above zero means the model cites from snippets "
            "without reading the page, so 'visited' and 'read' are different things and "
            "stage 2 describes only part of the citation behaviour."),
    }


def _rate(numerator, denominator):
    return round(numerator / denominator, 4) if denominator else None


# --------------------------------------------------------------------------- #
#  CLI-facing entry point
# --------------------------------------------------------------------------- #

def analyse_stages(analysis_path, out_path, stage1_features=None, stage2_features=None,
                   draws=1000, seed=20260917, overwrite=False):
    analysis, out = Path(analysis_path), Path(out_path)
    if out.exists() and not overwrite:
        raise ValueError(f"{out} exists. Choose a new --out or pass --overwrite.")
    rows = [r for r in read_csv(analysis / "source_trials.csv") if r["source_usable"] == "1"]
    if not rows:
        raise ValueError("no usable source rows; run `analyse` first")
    if "stage1_eligible" not in rows[0]:
        raise ValueError(
            "this analysis has no stage columns; re-run `analyse` with the current code")

    # Which telemetry does this batch carry? Native gives both OUTCOMES (in the
    # inventory -> opened -> cited) but not the stage-1 EVIDENCE (no snippet,
    # no rank), so the feature set available at stage 1 is much thinner.
    tiers = {r.get("telemetry_tier") or "native" for r in rows}
    if len(tiers) > 1:
        raise ValueError(
            f"this analysis mixes telemetry tiers {sorted(tiers)}. Fit them separately: "
            "the stage-1 feature sets are not comparable.")
    tier = "native" if tiers == {"native"} else "instrumented"

    if tier == "native":
        if stage1_features is not None or stage2_features is not None:
            raise ValueError("Native telemetry is supported descriptively in this reviewed copy. "
                             "Use compare for coded associations; native two-stage regression needs a separate design.")
        groups = defaultdict(list)
        for row in rows:
            groups[(row["group_id"], row["collection_date"])].append(row)
        counts = []
        for (group, date), items in sorted(groups.items()):
            opened_items = [r for r in items if str(r.get("opened")) == "1"]
            cited_items = [r for r in items if str(r.get("cited")) == "1"]
            opened_cited = sum(str(r.get("cited")) == "1" for r in opened_items)
            counts.append({"group_id": group, "collection_date": date,
                "prompt_id": items[0]["prompt_id"], "recorded_source_rows": len(items),
                "inventory_source_rows": sum(str(r.get("retrieved")) == "1" for r in items),
                "explicitly_opened_rows": len(opened_items), "cited_rows": len(cited_items),
                "opened_and_cited_rows": opened_cited,
                "opened_and_uncited_rows": len(opened_items) - opened_cited,
                "cited_without_recorded_open": len(cited_items) - opened_cited,
                "citation_rate_when_recorded": _rate(len(cited_items), len(items)),
                "citation_rate_when_opened": _rate(opened_cited, len(opened_items)),
                "trials": len({r["trial_id"] for r in items})})
        report = {"telemetry_tier": tier, "status": "descriptive_only", "groups": counts,
                  "note": "Consulted URLs are not a complete search-impression list. No explicit "
                          "open does not mean ignored; an explicit open does not establish full "
                          "reading. Citations without recorded opens are valid observations."}
        out.mkdir(parents=True, exist_ok=True)
        write_json(out / "two_stage_report.json", report)
        write_csv(out / "funnel.csv", counts)
        print(json.dumps(report, indent=2))
        return report

    served = [r for r in rows if str(r.get("stage1_eligible")) == "1"]
    opened = [r for r in served if str(r.get("opened")) == "1"]
    report = {"funnel": funnel(rows), "telemetry_tier": tier}
    if tier == "native":
        report["stage1_caveat"] = (
            "Native telemetry. The open/skip OUTCOME is observed, but the EVIDENCE the "
            "model used (snippet, rank) is not returned by the API, so stage 1 runs on "
            "url/title/domain features only and is necessarily underspecified. Report "
            "the descriptive open rate as the main stage-1 result; treat the "
            "coefficients as exploratory.")
        print("  ! " + report["stage1_caveat"])

    report["stage1_open_given_served"] = fit_stage(
        served, 1, "opened", stage1_features, draws, seed, tier=tier)
    report["stage2_cite_given_opened"] = fit_stage(
        opened, 2, "cited", stage2_features, draws, seed, tier=tier)

    out.mkdir(parents=True, exist_ok=True)
    for key in ("stage1_open_given_served", "stage2_cite_given_opened"):
        block = report[key]
        write_csv(out / f"{key}.csv", block["coefficients"],
                  ["feature", "log_odds_per_sd", "odds_ratio_per_sd", "ci_low", "ci_high",
                   "crosses_zero"])
        for private in ("_fit", "_matrix", "_kept"):
            block.pop(private, None)
    write_json(out / "two_stage_report.json", report)
    write_csv(out / "funnel.csv", [report["funnel"]])

    print(json.dumps(report["funnel"], indent=2))
    for key in ("stage1_open_given_served", "stage2_cite_given_opened"):
        block = report[key]
        print(f"\n{key}: {block['status']} "
              f"({block['rows_modelled']} rows, {block['events']} events, "
              f"{block['clusters']} trials)")
        for pair in block.get("collinear_pairs") or []:
            print(f"  ! {pair['feature_a']} and {pair['feature_b']} correlate at "
                  f"{pair['correlation']:+.2f} -- {pair['note']}")
        if block["status"] != "fitted":
            print("  " + block["reason"])
            continue
        for coefficient in block["coefficients"][1:]:
            mark = "*" if coefficient["crosses_zero"] == 0 else " "
            low, high = coefficient["ci_low"], coefficient["ci_high"]
            interval = ("[  n/a  ,   n/a  ]" if low is None
                        else f"[{low:>7.3f}, {high:>7.3f}]")
            print(f" {mark} {coefficient['feature']:<28} "
                  f"OR/SD={coefficient['odds_ratio_per_sd']:>7.3f}  {interval}")
    print("\n* = 95% cluster-bootstrap interval excludes zero on the log-odds scale.")
    return report
