"""Heuristic citation prominence, inspired by GEO but not an exact replication.

Each sentence's word credit is shared equally between its distinct cited URLs.
Repeated annotations for one URL in a sentence do not multiply credit. This
measures answer layout, not source trust, truth, causal influence or preference.
"""

import math
import re
from collections import defaultdict
from pathlib import Path

from .analyse import read_csv, write_csv
from .study import write_json

_SENTENCE = re.compile(r"[^.!?\n]+(?:[.!?]+|\n|$)")


def sentences(answer):
    """(start, end, text) for each sentence, over the stored answer string."""
    out = []
    for match in _SENTENCE.finditer(answer or ""):
        text = match.group(0)
        if text.strip():
            out.append((match.start(), match.end(), text))
    return out


def visibility(answer, citations, decay=True):
    """GEO-style visibility per url_key within one answer."""
    spans = sentences(answer)
    total_words = sum(len(text.split()) for _, _, text in spans) or 1
    n = len(spans) or 1
    per_source = defaultdict(lambda: {"cited_sentences": 0, "words": 0,
                                      "weighted_words": 0.0, "first_sentence": None})
    sentence_sources = defaultdict(set)
    for citation in citations:
        key, start = citation.get("url_key"), citation.get("answer_start")
        if not key or start in (None, ""):
            continue
        try:
            start = int(start)
        except (TypeError, ValueError):
            continue
        for index, (span_start, span_end, text) in enumerate(spans):
            if span_start <= start < span_end:
                sentence_sources[index].add(key)
                break
    for index, keys in sentence_sources.items():
        words = len(spans[index][2].split()) / len(keys)
        for key in keys:
            record = per_source[key]
            record["cited_sentences"] += 1
            record["words"] += words
            record["weighted_words"] += words * (math.exp(-index / n) if decay else 1.0)
            if record["first_sentence"] is None:
                record["first_sentence"] = index + 1

    rows = []
    weighted_total = sum(r["weighted_words"] for r in per_source.values()) or 1.0
    for key, record in per_source.items():
        rows.append({
            "url_key": key,
            "cited_sentences": record["cited_sentences"],
            "cited_words": record["words"],
            "first_cited_sentence": record["first_sentence"],
            "word_count_visibility": round(record["words"] / total_words, 5),
            "position_adjusted_visibility": round(record["weighted_words"] / weighted_total, 5),
        })
    rows.sort(key=lambda r: (-r["position_adjusted_visibility"], r["first_cited_sentence"]))
    for rank, row in enumerate(rows, start=1):
        row["prominence_rank"] = rank
    return rows


def build(analysis_path, out_path, top_n=10, overwrite=False):
    """Attach visibility to every cited source and write the per-response ranking."""
    analysis, out = Path(analysis_path), Path(out_path)
    if out.exists() and not overwrite:
        raise ValueError(f"{out} exists. Choose a new --out or pass --overwrite.")
    rows = [r for r in read_csv(analysis / "source_trials.csv") if r["source_usable"] == "1"]
    citations = read_csv(analysis / "citations.csv")

    by_trial_citations = defaultdict(list)
    for citation in citations:
        by_trial_citations[citation["trial_id"]].append(citation)
    by_trial_rows = defaultdict(list)
    for row in rows:
        by_trial_rows[row["trial_id"]].append(row)

    enriched, top_table = [], []
    for trial_id, trial_rows in by_trial_rows.items():
        exact = analysis / "answer_text" / f"{trial_id}.txt"
        if not exact.exists():
            raise ValueError("Exact answer text missing; re-run analyse with the reviewed parser.")
        answer = exact.read_text(encoding="utf-8")
        eligible_keys = {r["url_key"] for r in trial_rows}
        eligible_cites = [c for c in by_trial_citations[trial_id] if c.get("url_key") in eligible_keys]
        scores = {r["url_key"]: r for r in visibility(answer, eligible_cites)}
        for row in trial_rows:
            score = scores.get(row["url_key"], {})
            default = "" if row["cited"] == "1" else 0
            enriched.append({**row,
                             "cited_sentences": score.get("cited_sentences", default),
                             "cited_words": score.get("cited_words", default),
                             "first_cited_sentence": score.get("first_cited_sentence", ""),
                             "word_count_visibility": score.get("word_count_visibility", default),
                             "position_adjusted_visibility":
                                 score.get("position_adjusted_visibility", default),
                             "prominence_rank": score.get("prominence_rank", "")})
        for score in sorted(scores.values(), key=lambda s: s["prominence_rank"])[:top_n]:
            reference = next((r for r in trial_rows if r["url_key"] == score["url_key"]), {})
            top_table.append({
                "trial_id": trial_id, "group_id": reference.get("group_id", ""),
                "prompt_id": reference.get("prompt_id", ""),
                "collection_date": reference.get("collection_date", ""),
                "rank": score["prominence_rank"], "url_key": score["url_key"],
                "host": reference.get("host", ""),
                "opened": reference.get("opened", ""),
                **{k: score[k] for k in ("cited_sentences", "cited_words",
                                         "word_count_visibility",
                                         "position_adjusted_visibility")}})

    # Aggregate: which documents are most visible across the whole study.
    pooled = defaultdict(lambda: {"responses_cited": 0, "responses_observed": 0,
                                  "sum_visibility": 0.0, "visibility_scored": 0, "best_rank": None, "host": ""})
    for row in enriched:
        record = pooled[(row["group_id"], row["collection_date"], row["url_key"]) ]
        record["host"] = row.get("host", "")
        if str(row.get("observed")) == "1":
            record["responses_observed"] += 1
        if str(row.get("cited")) == "1":
            record["responses_cited"] += 1
            record["visibility_scored"] += row.get("position_adjusted_visibility") not in (None, "")
            record["sum_visibility"] += float(row.get("position_adjusted_visibility") or 0)
            rank = row.get("prominence_rank")
            if rank not in ("", None):
                rank = int(rank)
                record["best_rank"] = rank if record["best_rank"] is None else min(
                    record["best_rank"], rank)
    leaderboard = []
    for (group, date, key), record in pooled.items():
        if not record["responses_observed"]:
            continue
        leaderboard.append({
            "group_id": group, "collection_date": date, "url_key": key, "host": record["host"],
            "cited_responses_with_visibility_score": record["visibility_scored"],
            "responses_observed": record["responses_observed"],
            "responses_cited": record["responses_cited"],
            "citation_rate_when_observed":
                round(record["responses_cited"] / record["responses_observed"], 4),
            "mean_visibility_when_cited":
                round(record["sum_visibility"] / record["visibility_scored"], 5)
                if record["visibility_scored"] else None,
            "total_visibility": round(record["sum_visibility"], 5),
            "best_prominence_rank": record["best_rank"],
        })
    leaderboard.sort(key=lambda r: -r["total_visibility"])

    # The per-cell leaderboard above keeps prompt/model/date separate, which is
    # right for rates. But with 8 prompts x 3 dates one document is split across
    # 24 cells of n=3, and "this page was cited in 60 of 72 responses" becomes
    # invisible. So also pool across cells, clearly labelled as a DESCRIPTIVE
    # count that mixes conditions.
    across = defaultdict(lambda: {"responses_observed": 0, "responses_cited": 0,
                                  "sum_visibility": 0.0, "visibility_scored": 0,
                                  "host": "", "cells": set(), "prompts": set()})
    for row in enriched:
        record = across[row["url_key"]]
        record["host"] = row.get("host", "")
        record["cells"].add((row.get("group_id", ""), row.get("collection_date", "")))
        record["prompts"].add(row.get("prompt_id", ""))
        if str(row.get("observed")) == "1":
            record["responses_observed"] += 1
        if str(row.get("cited")) == "1":
            record["responses_cited"] += 1
            if row.get("position_adjusted_visibility") not in (None, ""):
                record["visibility_scored"] += 1
                record["sum_visibility"] += float(row.get("position_adjusted_visibility") or 0)
    pooled_rows = []
    for key, record in across.items():
        if not record["responses_observed"]:
            continue
        pooled_rows.append({
            "url_key": key, "host": record["host"],
            "distinct_prompts": len(record["prompts"]),
            "distinct_cells": len(record["cells"]),
            "responses_observed": record["responses_observed"],
            "responses_cited": record["responses_cited"],
            "citation_rate_when_observed":
                round(record["responses_cited"] / record["responses_observed"], 4),
            "mean_visibility_when_cited":
                round(record["sum_visibility"] / record["visibility_scored"], 5)
                if record["visibility_scored"] else None,
            "total_visibility": round(record["sum_visibility"], 5),
            "caution": "pools different prompts/dates; descriptive only, not a rate estimate",
        })
    pooled_rows.sort(key=lambda r: -r["total_visibility"])

    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "source_visibility.csv", enriched)
    write_csv(out / "top_sources_per_response.csv", top_table)
    write_csv(out / "source_leaderboard.csv", leaderboard)
    write_csv(out / "source_leaderboard_pooled.csv", pooled_rows)
    write_json(out / "visibility_notes.json", {
        "metric": "Heuristic fractional sentence credit with exponential position weighting; GEO-inspired",
        "top_n_per_response": top_n,
        "responses": len(by_trial_rows),
        "leaderboard_rows_are": "one row per (comparison group x date x document), NOT per document",
        "leaderboard_cells": len(leaderboard),
        "distinct_documents": len(pooled_rows),
        "documents_ever_cited": sum(1 for r in pooled_rows if r["responses_cited"]),
        "interpretation": (
            "Visibility is defined only for cited sources. An uncited source has no "
            "visibility; that is the cited/uncited contrast, not a zero to average in. "
            "Read citation_rate_when_observed and mean_visibility_when_cited as two "
            "separate quantities: a page can be rarely cited but prominent when it is."),
    })
    print(f"ranked {len(top_table)} source-appearances across {len(by_trial_rows)} responses")
    print(f"{len(pooled_rows)} distinct documents; "
          f"{sum(1 for r in pooled_rows if r['responses_cited'])} ever cited; "
          f"{len(leaderboard)} group x date x document cells")
    print("top documents pooled across prompts/dates (descriptive):")
    for row in pooled_rows[:10]:
        print(f"  {row['total_visibility']:>7.4f}  "
              f"{row['responses_cited']:>3}/{row['responses_observed']:<3} cited  "
              f"{row['distinct_prompts']:>2} prompts  {row['host'][:44]}")
    return leaderboard
