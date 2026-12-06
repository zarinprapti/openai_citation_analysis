"""Offline parsing of saved raw responses into analysis tables.

Runs entirely from disk. Safe to re-run as often as you like; it never calls an
API, so fixing a parsing decision costs nothing.

THE UNIT OF ANALYSIS is one document (``url_key``) within one response
(``trial_id``). That is the row in ``source_trials.csv``, and it carries the
outcome ``cited`` against the exposure flags ``retrieved`` / ``opened``.
"""

import csv
import json
from collections import defaultdict
from pathlib import Path

from .brands import extract as extract_brands
from .providers import PROVIDERS
from .study import digest, load_manifest, now, read_json, write_json
from .urlkey import duplicate_candidates
from .urlkey import url_key, registrable_host

REVIEW_SOURCE_FIELDS = [
    "source_review_id", "url_key", "url", "host", "collection_date",
    "content_status", "source_type", "evidence_0_to_2", "first_hand_testing",
    "publication_or_update_date", "reviewer", "reviewed_at_utc", "notes",
]
REVIEW_RELEVANCE_FIELDS = [
    "relevance_review_id", "url_key", "url", "prompt_id", "prompt", "collection_date",
    "relevance_0_to_2", "reviewer", "reviewed_at_utc", "notes",
]


def _cell(value):
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, str) and value:
        head = value[0]
        # Neutralise spreadsheet formula injection, but never touch an empty
        # cell (an empty string must stay empty, or every blank review field
        # arrives pre-filled with a stray apostrophe).
        if head in ("=", "+", "@") or (head == "-" and not value[1:2].isdigit()):
            return "'" + value
    return value


def write_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(dict.fromkeys(k for row in rows for k in row))
    if not fields:
        fields = ["empty"]
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _cell(row.get(k)) for k in fields})


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        return [{(k or "").strip(): (v or "").strip() for k, v in row.items()}
                for row in csv.DictReader(handle)]


def _best_attempt(run_dir):
    """Prefer the first completed generation; otherwise retain the last attempt."""
    from .collect import attempt_completed
    attempts = sorted(p for p in run_dir.glob("attempt_*") if p.is_dir()) if run_dir.exists() else []
    failed = None
    for attempt in attempts:
        meta_path = attempt / "meta.json"
        if not meta_path.exists():
            continue
        meta = read_json(meta_path)
        if attempt_completed(attempt, meta):
            return attempt, meta, len(attempts)
        failed = (attempt, meta, len(attempts))
    return failed if failed else (None, None, len(attempts))


def _apply_aliases(obs, aliases):
    """Remap url_keys through a resolved-redirect map, merging any rows that
    turn out to be the same document. Required for Gemini, whose grounding URIs
    are redirect wrappers rather than publisher URLs."""
    if not aliases:
        return obs
    for old, new in aliases.items():
        if old != url_key(old) or new != url_key(new):
            raise ValueError("Alias keys and values must be conservative URL keys.")
        if new in aliases and aliases[new] != new:
            raise ValueError("Alias chains/cycles are ambiguous; map directly to a reviewed final URL.")
    merged = {}
    for source in obs["sources"]:
        key = aliases.get(source["url_key"], source["url_key"])
        if key not in merged:
            merged[key] = {**source, "url_key": key, "host": registrable_host(key)}
            if key != source["url_key"]:
                merged[key]["url"] = key
                merged[key]["needs_url_resolution"] = 0
            continue
        target = merged[key]
        for flag in ("retrieved", "opened", "found_in_page", "cited", "observed",
                     "failed_open_attempt_recorded", "recorded_subset_usable"):
            target[flag] = max(target.get(flag, 0), source.get(flag, 0))
        for counter in ("retrieved_count", "citation_count", "raw_url_variants"):
            target[counter] += source[counter]
        target["raw_urls"] = list(dict.fromkeys(target["raw_urls"] + source["raw_urls"]))
        target["tool_titles"] = list(dict.fromkeys(target["tool_titles"] + source["tool_titles"]))
        target["source_notes"] = sorted(set(target["source_notes"]) | set(source["source_notes"]) |
                                         {"merged_via_reviewed_alias"})
    for source in merged.values():
        source["source_usable"] = int(obs["response_usable"] and source["observed"])
        source["cited_without_exposure"] = int(source["cited"] and not source["observed"])
        if source.get("telemetry_tier") == "native":
            source["primary_usable"] = int(source["source_usable"] and source.get("inventory_complete", 0))
            source["source_usable"] = source["primary_usable"]
            source["stage1_eligible"] = int(source["source_usable"] and source["retrieved"])
            source["stage2_eligible"] = int(source["source_usable"] and source["opened"])
            source["stage1_outcome_opened"] = source["opened"]
            source["stage2_outcome_cited"] = source["cited"] if source["opened"] else 0
            source["cited_without_open"] = int(source["cited"] and not source["opened"])
    obs["sources"] = list(merged.values())
    for citation in obs["citations"]:
        if citation.get("url_key"):
            citation["url_key"] = aliases.get(citation["url_key"], citation["url_key"])
    obs["n_observed"] = sum(s["observed"] for s in obs["sources"])
    obs["n_cited"] = sum(s["cited"] for s in obs["sources"])
    obs["n_uncited_observed"] = sum(s["observed"] and not s["cited"] for s in obs["sources"])
    return obs


def analyse(batch_paths, out_path, brands_path=None, overwrite=False, aliases_path=None):
    out = Path(out_path)
    if out.exists() and not overwrite:
        raise ValueError(f"{out} exists. Choose a new --out or pass --overwrite.")
    brand_config = read_json(brands_path) if brands_path else {}
    aliases = read_json(aliases_path) if aliases_path else {}

    runs, source_trials, citations, events, brand_rows = [], [], [], [], []
    attempt_rows = []
    answers, unmatched_all = [], defaultdict(int)
    variant_map = defaultdict(set)
    seen_trials, seen_response_ids = set(), {}

    for batch_path in batch_paths:
        batch = Path(batch_path)
        manifest = load_manifest(batch)
        config = manifest["config"]
        provider = PROVIDERS[config["provider"]]
        for trial in manifest["trials"]:
            trial_id = trial["trial_id"]
            if trial_id in seen_trials:
                raise ValueError(f"duplicate trial_id {trial_id}: the same batch was passed twice")
            seen_trials.add(trial_id)
            base = {
                "batch_id": manifest["batch_id"], "trial_id": trial_id,
                "protocol_id": manifest["protocol_id"], "provider": provider.name,
                "model_requested": config["model"], "tool_choice": config["tool_choice"],
                "arm": config.get("arm", config["study_name"]),
                "prompt_id": trial["prompt_id"], "prompt": trial["prompt"],
                "prompt_hash": trial["prompt_hash"], "repeat": trial["repeat"],
            }
            attempt, meta, n_attempts = _best_attempt(batch / "runs" / trial_id)
            from .collect import attempt_completed
            for attempted in sorted((batch / "runs" / trial_id).glob("attempt_*")):
                if not (attempted / "meta.json").exists():
                    continue
                attempted_meta = read_json(attempted / "meta.json")
                try:
                    attempt_raw = read_json(attempted / "response.raw.json")
                    attempt_usage = attempt_raw.get("usage") or attempt_raw.get("usageMetadata") or {}
                except (OSError, ValueError):
                    attempt_usage = {}
                attempt_rows.append({**base, "attempt": attempted.name,
                    "selected": int(attempted == attempt), "generation_completed": int(attempt_completed(attempted, attempted_meta)),
                    "input_tokens": attempt_usage.get("input_tokens"),
                    "output_tokens": attempt_usage.get("output_tokens"), "usage_json": attempt_usage,
                    **{k: attempted_meta.get(k) for k in ("phase", "http_status", "started_at", "finished_at", "error_type")}})
            base["attempts"] = n_attempts
            if attempt is None:
                runs.append({**base, "phase": "not_attempted", "response_usable": 0,
                             "exclusion_reasons": ["not_attempted"]})
                continue
            base.update({k: meta.get(k) for k in
                         ("started_at", "finished_at", "phase", "http_status", "request_id")})
            base["collection_date"] = (meta.get("started_at") or "unknown")[:10]
            if meta.get("http_status") != 200:
                runs.append({**base, "response_usable": 0,
                             "exclusion_reasons": [f"http_{meta.get('http_status')}"],
                             "error_type": meta.get("error_type")})
                continue
            try:
                raw = read_json(attempt / "response.raw.json")
                obs = _apply_aliases(provider.parse(raw), aliases)
            except Exception as error:                      # noqa: BLE001
                runs.append({**base, "response_usable": 0,
                             "exclusion_reasons": [f"parse_failed_{type(error).__name__}"]})
                continue

            response_id = raw.get("id") or raw.get("responseId")
            if response_id:
                if response_id in seen_response_ids:
                    raise ValueError(
                        f"response id {response_id} appears in trials "
                        f"{seen_response_ids[response_id]} and {trial_id}: run files were copied")
                seen_response_ids[response_id] = trial_id
            usage = raw.get("usage") or raw.get("usageMetadata") or {}
            model_returned = raw.get("model") or raw.get("modelVersion") or config["model"]
            # A comparison group never mixes protocols, prompts or returned models.
            base["group_id"] = digest([manifest["protocol_id"], trial["prompt_hash"], model_returned])
            base["model_returned"] = model_returned
            base["response_id"] = response_id

            usable_sources = [s for s in obs["sources"] if s["source_usable"]]
            runs.append({
                **base, "response_usable": obs["response_usable"],
                "exclusion_reasons": obs["exclusion_reasons"], "warnings": obs["warnings"],
                "n_search_events": sum(e["action_type"] == "search" for e in obs["events"]),
                "n_open_events": sum(e["action_type"] == "open_page" for e in obs["events"]),
                "search_queries": obs["search_queries"],
                "observed_sources": obs["n_observed"], "cited_sources": obs["n_cited"],
                "uncited_observed_sources": obs["n_uncited_observed"],
                "usable_sources": len(usable_sources),
                "has_both_outcomes": int({s["cited"] for s in usable_sources} == {0, 1}),
                "cited_without_exposure": sum(s["cited_without_exposure"] for s in obs["sources"]),
                "answer_chars": len(obs["answer"]),
                "input_tokens": usage.get("input_tokens") or usage.get("promptTokenCount"),
                "output_tokens": usage.get("output_tokens") or usage.get("candidatesTokenCount"),
                "incomplete_details": raw.get("incomplete_details"),
                "citation_tail_length": obs.get("citation_tail_length"),
                "cited_only_in_citation_tail": obs.get("cited_only_in_citation_tail"),
                "usage_json": usage,
                "inventory_complete": obs.get("inventory_complete"),
                "at_tool_call_limit": int(bool(config.get("max_tool_calls")) and
                                          len(obs["events"]) >= config["max_tool_calls"]),
            })

            for source in obs["sources"]:
                source_review_id = digest([base["provider"], model_returned,
                                           base["collection_date"], source["url_key"]])
                relevance_review_id = digest([base["provider"], model_returned,
                                              base["collection_date"], trial["prompt_hash"],
                                              source["url_key"]])
                source_trials.append({**base, **source,
                                      "source_review_id": source_review_id,
                                      "relevance_review_id": relevance_review_id})
                for raw_url in source["raw_urls"]:
                    variant_map[source["url_key"]].add(raw_url)
            for citation in obs["citations"]:
                citations.append({**{k: base[k] for k in ("trial_id", "prompt_id", "group_id")},
                                  **citation})
            for event in obs["events"]:
                events.append({"trial_id": trial_id, "prompt_id": trial["prompt_id"], **event})

            if brand_config:
                rows, unmatched = extract_brands(obs["answer"], obs["citations"], brand_config)
                for row in rows:
                    brand_rows.append({**{k: base[k] for k in
                                          ("trial_id", "prompt_id", "group_id", "provider",
                                           "model_returned", "collection_date", "repeat")},
                                       **row})
                for item in unmatched:
                    unmatched_all[item["text"]] += item["count"]
            answers.append((trial_id, trial["prompt_id"], obs["answer"], obs["citations"]))

    # ---- write tables ----------------------------------------------------- #
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "runs.csv", runs)
    write_csv(out / "attempts.csv", attempt_rows)
    write_csv(out / "source_trials.csv", source_trials)
    write_csv(out / "citations.csv", citations)
    with (out / "events.jsonl").open("w", encoding="utf-8") as handle:
        for event in events:
            handle.write(json.dumps(event, ensure_ascii=False) + "\n")
    if brand_config:
        write_csv(out / "brands.csv", brand_rows)
        write_csv(out / "brand_dictionary_gaps.csv",
                  [{"text": t, "count": n} for t, n in
                   sorted(unmatched_all.items(), key=lambda kv: -kv[1])],
                  ["text", "count"])

    # Near-duplicate report: every place where url_key collapsed >1 raw URL.
    duplicates = [{"url_key": key, "n_variants": len(v), "variants": sorted(v)}
                  for key, v in sorted(variant_map.items()) if len(v) > 1]
    write_csv(out / "near_duplicates.csv", duplicates, ["url_key", "n_variants", "variants"])

    # Conservative keys never merge on their own, so the dangerous case is the
    # UNMERGED variant. near_duplicates.csv cannot show it; this can.
    candidates = duplicate_candidates({r["url_key"] for r in source_trials if r["source_usable"]})
    write_csv(out / "duplicate_candidates.csv", candidates,
              ["comparison_key", "n_distinct_analysis_keys", "analysis_keys", "action"])

    # Review templates, split so prompt-independent judgements are made once.
    source_reviews, relevance_reviews = {}, {}
    for row in source_trials:
        if not row["source_usable"]:
            continue
        source_reviews.setdefault(row["source_review_id"], {
            "source_review_id": row["source_review_id"], "url_key": row["url_key"],
            "url": row["url"], "host": row["host"], "collection_date": row["collection_date"]})
        relevance_reviews.setdefault(row["relevance_review_id"], {
            "relevance_review_id": row["relevance_review_id"], "url_key": row["url_key"],
            "url": row["url"], "prompt_id": row["prompt_id"], "prompt": row["prompt"],
            "collection_date": row["collection_date"]})
    write_csv(out / "review_source_template.csv",
              sorted(source_reviews.values(), key=lambda r: r["source_review_id"]),
              REVIEW_SOURCE_FIELDS)
    write_csv(out / "review_relevance_template.csv",
              sorted(relevance_reviews.values(), key=lambda r: r["relevance_review_id"]),
              REVIEW_RELEVANCE_FIELDS)

    answers_dir = out / "answers"
    answers_dir.mkdir(exist_ok=True)
    exact_dir = out / "answer_text"
    exact_dir.mkdir(exist_ok=True)
    for trial_id, prompt_id, answer, cites in answers:
        (exact_dir / f"{trial_id}.txt").write_text(answer, encoding="utf-8")
        refs = "\n".join(f"- {c.get('title') or 'source'}: {c.get('url')}" for c in cites)
        (answers_dir / f"{prompt_id}__{trial_id}.md").write_text(
            f"{answer}\n\n---\n\n## recorded citations\n\n{refs}\n", encoding="utf-8")

    usable_rows = [r for r in source_trials if r["source_usable"]]
    audit = {
        "schema": "sca-v2", "analysed_at": now(), "batches": [str(p) for p in batch_paths],
        "planned_trials": len(runs),
        "attempted_trials": sum(r.get("phase") not in (None, "not_attempted") for r in runs),
        "usable_responses": sum(r.get("response_usable", 0) for r in runs),
        "responses_with_both_outcomes": sum(r.get("has_both_outcomes", 0) for r in runs),
        "source_trial_rows": len(source_trials),
        "usable_source_trial_rows": len(usable_rows),
        "cited_rows": sum(r["cited"] for r in usable_rows),
        "uncited_rows": sum(not r["cited"] for r in usable_rows),
        "distinct_documents": len({r["url_key"] for r in usable_rows}),
        "near_duplicate_keys": len(duplicates),
        "duplicate_candidate_groups": len(candidates),
        "source_reviews_needed": len(source_reviews),
        "relevance_reviews_needed": len(relevance_reviews),
        "brand_rows": len(brand_rows),
        "exclusion_counts": _count_reasons(runs),
        "warning_counts": _count_warnings(runs),
    }
    write_json(out / "audit.json", audit)
    _sanity_checks(audit)
    return audit


def _count_reasons(runs):
    counts = defaultdict(int)
    for run in runs:
        for reason in run.get("exclusion_reasons") or []:
            counts[reason] += 1
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))


def _count_warnings(runs):
    counts = defaultdict(int)
    for run in runs:
        for warning in run.get("warnings") or []:
            counts[warning] += 1
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))


def _sanity_checks(audit):
    """Loud, specific complaints. Silence here is the dangerous failure mode."""
    problems = []
    if audit["usable_source_trial_rows"] == 0:
        problems.append("NO usable source rows. Check runs.csv exclusion_reasons before collecting more.")
    if audit["cited_rows"] == 0:
        problems.append("No cited sources: the positive class is empty.")
    if audit["uncited_rows"] == 0:
        problems.append("No uncited observed sources in this sample. Check the metadata, "
                        "but keep valid all-cited runs; do not retry to create negative cases.")
    if audit["responses_with_both_outcomes"] < 2:
        problems.append("Fewer than 2 responses contain both a cited and an uncited source; "
                        "within-response comparison is not yet possible.")
    if audit.get("duplicate_candidate_groups"):
        problems.append(
            f"{audit['duplicate_candidate_groups']} group(s) of DISTINCT url_keys may be the "
            "same document (www/scheme/AMP/trailing-slash variants). Left unmerged, each pair "
            "can create one fake uncited row and one fake cited row. Review "
            "duplicate_candidates.csv, then re-run with --aliases for confirmed pairs.")
    if audit["near_duplicate_keys"]:
        problems.append(f"{audit['near_duplicate_keys']} url_keys collapsed multiple raw URLs. "
                        "Skim near_duplicates.csv to confirm each collapse is the same document.")
    for line in problems:
        print("  ! " + line)
    return problems
