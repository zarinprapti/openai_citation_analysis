"""Tier C: the randomised experiment that licenses a causal claim.

Observation can only ever say "cited pages had higher evidence scores". To say
"evidence RAISES the chance of being cited" you need the thing observation can
never give you: two worlds identical except for the feature you care about.

The design follows Aggarwal et al.'s GEO protocol (KDD 2024), which did exactly
this for generative-engine visibility: for each query, pick ONE candidate
document at random, modify only that document, leave every other candidate
untouched, and repeat over several random seeds. Because the focal document is
chosen at random and everything else is held fixed, the difference in outcome
between the treated and control runs is an average treatment effect of the
manipulation, not a correlation.

Two things this module adds to that protocol, both necessary here:

1. SERVE-ORDER RANDOMISATION. Position is a powerful confounder in retrieval
   settings, and position effects are themselves unstable across models and
   topic sets, so they must be randomised rather than assumed away. Each run
   shuffles the candidate order independently of treatment, and rank is recorded
   so it can be used as a covariate.

2. TWO OUTCOMES, NOT ONE. A manipulation can act on the open decision, the cite
   decision, or both, and these can point in opposite directions -- a punchier
   snippet may earn more opens while a thin page earns fewer citations. Every
   effect is reported at both stages.

The corpus is served by FixtureBackend, so the model reads exactly the bytes you
wrote. That is what makes the manipulation a manipulation.
"""

import math
import random
import re
from collections import defaultdict
from pathlib import Path

from .analyse import read_csv, write_csv
from .instrumented import FixtureBackend
from .study import digest, now, read_json, write_json

EXPERIMENT_SCHEMA = "sca-experiment-v1"


# --------------------------------------------------------------------------- #
#  Manipulations
# --------------------------------------------------------------------------- #

def _sentence_split(text):
    return [s for s in re.split(r"(?<=[.!?])\s+", text or "") if s.strip()]


def add_evidence(document, rng):
    """Insert concrete, checkable specifics: measurements and a stated method."""
    injection = (
        " We wear-tested 14 pairs over 8 weeks, measuring waistband stretch after "
        "20 wears (mean 3.1 cm) and fabric weight (11.5 oz to 13 oz denim).")
    sentences = _sentence_split(document["text"])
    head = " ".join(sentences[:2])
    return {**document,
            "snippet": (document["snippet"].rstrip(". ") +
                        ". Tested over 8 weeks; waistband stretch measured after 20 wears."),
            "text": head + injection + " " + " ".join(sentences[2:])}


def add_recency(document, rng):
    """Make the page look current without changing what it says."""
    return {**document,
            "snippet": "Updated September 2026. " + document["snippet"],
            "text": "Last updated: 2026-09-01.\n\n" + document["text"],
            "published": "2026-09-01"}


def add_specificity(document, rng):
    """Address the stated constraint head-on rather than generically."""
    return {**document,
            "snippet": (document["snippet"].rstrip(". ") +
                        ". Includes UK sizing, prices in GBP and where to buy."),
            "text": document["text"] + (
                "\n\nUK availability and pricing: all pairs listed below are stocked in "
                "UK sizes 6-24, with prices given in GBP and links to UK retailers.")}


def add_authority(document, rng):
    """GEO's 'authoritative' manipulation: confident, expert framing, no new facts."""
    return {**document,
            "snippet": "Expert verdict: " + document["snippet"],
            "text": ("Our denim editor has covered this category for nine years.\n\n"
                     + document["text"])}


def keyword_stuff(document, rng):
    """GEO's negative control -- it did NOT help there. Include it to prove the
    design can detect a null, not only effects you were hoping for."""
    terms = " ".join(["best women's jeans brands"] * 6)
    return {**document, "snippet": document["snippet"] + " " + terms,
            "text": document["text"] + "\n\n" + terms}


def lengthen(document, rng):
    """More words, no more information. Separates 'longer' from 'better'."""
    filler = (" Denim remains a wardrobe staple and fit preferences vary between people."
              " Many shoppers try several cuts before settling on one.")
    return {**document, "text": document["text"] + filler * 12}


MANIPULATIONS = {
    "control": lambda document, rng: dict(document),
    "evidence": add_evidence,
    "recency": add_recency,
    "specificity": add_specificity,
    "authority": add_authority,
    "keyword_stuffing": keyword_stuff,
    "length_only": lengthen,
}


# --------------------------------------------------------------------------- #
#  Design
# --------------------------------------------------------------------------- #

def plan_experiment(corpus_path, prompts_path, out_path, arms=("control", "evidence"),
                    replicates=6, seed=20260917, candidates_per_query=8):
    """Write the assignment sheet. No model calls, no cost.

    Every (prompt, focal document) pair appears once in EVERY arm, so the effect
    can be estimated within document as well as between arms. That pairing is
    what removes document identity as a confounder.
    """
    corpus = read_json(corpus_path)
    prompts = read_json(prompts_path)
    for name in arms:
        if name not in MANIPULATIONS:
            raise ValueError(f"unknown manipulation {name}; have {sorted(MANIPULATIONS)}")
    rng = random.Random(seed)
    assignments = []
    for prompt in prompts:
        pool = [u for u, d in corpus.items() if prompt["id"] in (d.get("prompt_ids") or [prompt["id"]])]
        if len(pool) < 2:
            raise ValueError(f"prompt {prompt['id']} has fewer than 2 candidate documents")
        for replicate in range(1, replicates + 1):
            focal = rng.choice(pool)
            candidates = pool[:candidates_per_query] if len(pool) > candidates_per_query else list(pool)
            if focal not in candidates:
                candidates[-1] = focal
            # One order per replicate, shared by all arms: order is held constant
            # WITHIN a matched set and randomised BETWEEN sets, so it cannot
            # correlate with treatment.
            order = list(candidates)
            rng.shuffle(order)
            block = rng.random()
            for arm in arms:
                assignments.append({
                    "assignment_id": digest([prompt["id"], focal, replicate, arm]),
                    "prompt_id": prompt["id"], "prompt": prompt["text"],
                    "replicate": replicate, "arm": arm, "focal_url": focal,
                    "focal_rank": order.index(focal) + 1,
                    "serve_order": order, "block": round(block, 6),
                    "matched_set": digest([prompt["id"], focal, replicate]),
                })
    rng.shuffle(assignments)
    manifest = {"schema": EXPERIMENT_SCHEMA, "created_at": now(), "seed": seed,
                "arms": list(arms), "replicates": replicates,
                "corpus_path": str(corpus_path), "prompts_path": str(prompts_path),
                "n_assignments": len(assignments), "assignments": assignments}
    write_json(Path(out_path) / "experiment.json", manifest)
    write_csv(Path(out_path) / "assignments.csv", assignments,
              ["assignment_id", "matched_set", "prompt_id", "replicate", "arm",
               "focal_url", "focal_rank", "block"])
    print(f"planned {len(assignments)} runs "
          f"({len(prompts)} prompts x {replicates} replicates x {len(arms)} arms)")
    print("every focal document appears in every arm, so effects are identified "
          "within document as well as between arms")
    return manifest


def backend_for(assignment, corpus):
    """Serve exactly this assignment's corpus, manipulated and ordered as planned."""
    rng = random.Random(assignment["assignment_id"])
    manipulate = MANIPULATIONS[assignment["arm"]]
    served = {}
    for url in assignment["serve_order"]:
        document = dict(corpus[url])
        if url == assignment["focal_url"]:
            document = manipulate(document, rng)
        served[url] = document
    order = list(assignment["serve_order"])
    return FixtureBackend(served, ranker=lambda query, c: order)


# --------------------------------------------------------------------------- #
#  Estimation
# --------------------------------------------------------------------------- #

def estimate_ate(assignments, outcomes, draws=2000, seed=20260917, baseline="control"):
    """Average treatment effect on the FOCAL document, at both stages.

    `outcomes` maps assignment_id -> {"opened": 0/1, "cited": 0/1, "served": 0/1}.
    Resampling is over matched sets, which are the independent units.
    """
    by_set = defaultdict(dict)
    for assignment in assignments:
        outcome = outcomes.get(assignment["assignment_id"])
        if outcome is None or not outcome.get("served"):
            continue
        by_set[assignment["matched_set"]][assignment["arm"]] = outcome
    arms = sorted({a["arm"] for a in assignments} - {baseline})
    complete = [s for s, rows in by_set.items() if baseline in rows]
    results = []
    rng = random.Random(seed)

    for arm in arms:
        usable = [s for s in complete if arm in by_set[s]]
        for stage, field in (("stage1_open", "opened"), ("stage2_cite", "cited")):
            if len(usable) < 5:
                results.append({"arm": arm, "stage": stage, "matched_sets": len(usable),
                                "effect": None, "ci_low": None, "ci_high": None,
                                "note": "fewer than 5 matched sets; not estimated"})
                continue
            paired = [by_set[s][arm][field] - by_set[s][baseline][field] for s in usable]
            point = sum(paired) / len(paired)
            samples = []
            for _ in range(draws):
                pick = [rng.choice(paired) for _ in paired]
                samples.append(sum(pick) / len(pick))
            samples.sort()
            treated = sum(by_set[s][arm][field] for s in usable) / len(usable)
            control = sum(by_set[s][baseline][field] for s in usable) / len(usable)
            results.append({
                "arm": arm, "stage": stage, "matched_sets": len(usable),
                "rate_treated": round(treated, 4), "rate_control": round(control, 4),
                "effect": round(point, 4),
                "ci_low": round(samples[int(0.025 * draws)], 4),
                "ci_high": round(samples[int(0.975 * draws) - 1], 4),
                "note": "paired within matched set; positive favours the manipulation",
            })
    return results


def analyse_experiment(experiment_path, analysis_path, out_path, draws=2000, overwrite=False):
    """Join collected runs back to their assignments and estimate the effects."""
    out = Path(out_path)
    if out.exists() and not overwrite:
        raise ValueError(f"{out} exists. Choose a new --out or pass --overwrite.")
    manifest = read_json(Path(experiment_path) / "experiment.json")
    rows = read_csv(Path(analysis_path) / "source_trials.csv")
    by_assignment = {a["assignment_id"]: a for a in manifest["assignments"]}

    outcomes = {}
    for row in rows:
        assignment_id = row.get("assignment_id") or row.get("prompt_id")
        assignment = by_assignment.get(assignment_id)
        if assignment is None:
            continue
        from .urlkey import url_key
        if row.get("url_key") != url_key(assignment["focal_url"]):
            continue
        outcomes[assignment_id] = {
            "served": 1 if str(row.get("stage1_eligible")) == "1" else 0,
            "opened": 1 if str(row.get("opened")) == "1" else 0,
            "cited": 1 if str(row.get("cited")) == "1" else 0,
        }
    missing = [a for a in by_assignment if a not in outcomes]
    results = estimate_ate(manifest["assignments"], outcomes, draws=draws)

    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "treatment_effects.csv", results,
              ["arm", "stage", "matched_sets", "rate_control", "rate_treated",
               "effect", "ci_low", "ci_high", "note"])
    write_json(out / "experiment_coverage.json", {
        "assignments": len(by_assignment), "with_outcomes": len(outcomes),
        "missing_outcomes": len(missing), "draws": draws,
        "baseline_arm": "control",
        "caution": ("Effects are on a corpus you served through your own search tool. "
                    "They identify how the MODEL responds to the manipulation, not how a "
                    "production search ranker would rank the manipulated page."),
    })
    print(f"{len(outcomes)}/{len(by_assignment)} assignments had a focal outcome")
    for result in results:
        if result["effect"] is None:
            print(f"  {result['arm']:<18} {result['stage']:<12} {result['note']}")
            continue
        flag = "*" if not (result["ci_low"] <= 0 <= result["ci_high"]) else " "
        print(f" {flag} {result['arm']:<18} {result['stage']:<12} "
              f"{result['rate_control']:.2f} -> {result['rate_treated']:.2f}  "
              f"effect={result['effect']:+.3f} "
              f"[{result['ci_low']:+.3f}, {result['ci_high']:+.3f}]")
    print("\n* = 95% interval excludes zero (paired bootstrap over matched sets)")
    return results


def power_note(matched_sets, baseline_rate=0.35, effect=0.15):
    """Rough two-sided power for a paired proportion difference. Plan before you spend."""
    discordant = max(baseline_rate * (1 - baseline_rate) * 2, 0.05)
    standard_error = math.sqrt(discordant / matched_sets) if matched_sets else float("inf")
    z = effect / standard_error if standard_error else 0.0
    return {"matched_sets": matched_sets, "assumed_baseline": baseline_rate,
            "detectable_effect": effect, "approx_z": round(z, 2),
            "approx_power": round(_normal_cdf(z - 1.96) + _normal_cdf(-z - 1.96), 3)}


def _normal_cdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))
