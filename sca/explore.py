"""Exploratory diagnostics: why responses differ, and what recurring sources share.

Answers three questions from saved raw responses (offline, free):

1. SEARCH BREADTH. Why did one prompt consult 236 sources and another 43?
   Counts search actions, the queries fanned out inside them, `site:` queries
   (the model searching a specific website directly), explicit page opens,
   billed searches, tokens and cost -- per response.

2. RECURRENCE. Which websites and exact pages appear across several prompts,
   and are the recurring ones cited more or less often?

3. COMPOSITION. Citation rate by website type, file type and page kind, so a
   cited-vs-uncited comparison can be checked for being dominated by a few
   categories (for example PDFs or forum threads that are never cited at all).

Everything here is descriptive. With one trial per prompt these are patterns to
check against the main study, not findings.
"""

import re
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlsplit

from .analyse import read_csv, write_csv
from .study import load_manifest, read_json, write_json
from .urlkey import url_key

PRICE_INPUT, PRICE_OUTPUT, PRICE_SEARCH = 5.0, 30.0, 0.01   # USD; per 1M tokens / per call

_SITE = re.compile(r"site:([^\s/]+)", re.I)
_PRODUCT = re.compile(r"/(product|products|p|prd|pd|item|dp)/|/\d{6,}|\.html?$")
_LISTING = re.compile(r"/(women|womens|ladies)(/|$).*(jeans|denim|bottoms)|/(jeans|denim)(/|$)"
                      r"|/c/|/l/|/category|/collections?/")
_EDITORIAL = re.compile(r"/(blog|article|articles|news|story|stories|guide|guides|review|reviews"
                        r"|fashion|style|shopping|lifestyle|indybest)/|best-|-review|-guide")
_FORUM_HOSTS = ("reddit.com", "mumsnet.com", "quora.com")


def _host(url):
    host = (urlsplit(url).hostname or "").lower()
    return host[4:] if host.startswith("www.") else host


def file_type(url):
    path = urlsplit(url).path.lower()
    if path.endswith(".pdf") or "/pdf" in path or "pdfs/" in path:
        return "pdf"
    return "html"


def page_kind(url):
    path = urlsplit(url).path.lower()
    if file_type(url) == "pdf":
        return "pdf document"
    if any(h in _host(url) for h in _FORUM_HOSTS):
        return "forum thread"
    if path in ("", "/"):
        return "homepage"
    if _PRODUCT.search(path):
        return "product page"
    if _LISTING.search(path):
        return "category/listing"
    if _EDITORIAL.search(path):
        return "editorial/article"
    return "other"


def _queries(action):
    queries = action.get("queries")
    if isinstance(queries, list):
        return [q for q in queries if isinstance(q, str)]
    return [action["query"]] if action.get("query") else []


def _mantel_haenszel(rows, feature, stratum="trial_id"):
    """Odds ratio for `feature` vs citation, computed WITHIN each response and
    pooled (Mantel-Haenszel). Citation rates differ about five-fold between
    prompts, so a pooled comparison would let 'which prompt' masquerade as an
    effect of the feature. Stratifying by response removes that."""
    strata = defaultdict(list)
    for row in rows:
        strata[row[stratum]].append(row)
    numerator = denominator = 0.0
    for group in strata.values():
        n = len(group)
        a = sum(1 for r in group if r[feature] and r["cited"])
        b = sum(1 for r in group if r[feature] and not r["cited"])
        c = sum(1 for r in group if not r[feature] and r["cited"])
        d = sum(1 for r in group if not r[feature] and not r["cited"])
        numerator += a * d / n
        denominator += b * c / n
    if denominator == 0:
        return None
    return round(numerator / denominator, 3)


def _raw_responses(batch_paths):
    """Yield (trial, raw) for the selected completed attempt of every trial."""
    for batch_path in batch_paths:
        batch = Path(batch_path)
        manifest = load_manifest(batch)
        for trial in manifest["trials"]:
            run_dir = batch / "runs" / trial["trial_id"]
            for attempt in sorted(run_dir.glob("attempt_*")) if run_dir.exists() else []:
                raw_path = attempt / "response.raw.json"
                if not raw_path.exists():
                    continue
                raw = read_json(raw_path)
                if raw.get("status") == "completed":
                    yield trial, raw
                    break


def explore(batch_paths, analysis_path, out_path, domain_classes_path=None, overwrite=False,
            aliases_path=None):
    out, analysis = Path(out_path), Path(analysis_path)
    aliases = read_json(aliases_path) if aliases_path else {}

    def canon(url):
        """url_key plus the same verified aliases `analyse` used, so rows join."""
        k = url_key(url)
        return aliases.get(k, k)

    if out.exists() and not overwrite:
        raise ValueError(f"{out} exists. Choose a new --out or pass --overwrite.")
    classes = read_json(domain_classes_path) if domain_classes_path else {}

    # ---- 1. search breadth per response ---------------------------------- #
    breadth, query_rows, site_targets, trail = [], [], set(), {}
    for trial, raw in _raw_responses(batch_paths):
        output = [i for i in raw.get("output") or [] if isinstance(i, dict)]
        actions = [i for i in output if i.get("type") == "web_search_call"]
        searches = [a for a in actions if (a.get("action") or {}).get("type") == "search"]
        opens = [a for a in actions if (a.get("action") or {}).get("type") == "open_page"]
        finds = [a for a in actions if (a.get("action") or {}).get("type") == "find_in_page"]

        cited = {canon(a.get("url")) for m in output if m.get("type") == "message"
                 for p in m.get("content") or [] if isinstance(p, dict)
                 for a in p.get("annotations") or []
                 if isinstance(a, dict) and a.get("type") == "url_citation"} - {None}
        per_call = []
        for item in searches:
            entries = [(canon(s.get("url")), s.get("url"))
                       for s in (item.get("action") or {}).get("sources") or []
                       if isinstance(s, dict) and s.get("url")]
            per_call.append([e for e in entries if e[0]])
        # The final search call ends with an appended copy of the cited URLs
        # (see providers.py). Strip it so counts and positions are genuine.
        tail = 0
        if per_call and cited and len(per_call[-1]) >= len(cited):
            last = [k for k, _ in per_call[-1][-len(cited):]]
            if len(set(last)) == len(cited) and set(last) == cited:
                tail = len(cited)
                per_call[-1] = per_call[-1][:-tail]

        queries, sources = [], []
        for index, (item, entries) in enumerate(zip(searches, per_call), start=1):
            action = item.get("action") or {}
            call_targets = set()
            for query in _queries(action):
                targets = [t.lower().removeprefix("www.") for t in _SITE.findall(query)]
                site_targets.update(targets)
                call_targets.update(targets)
                queries.append(query)
                query_rows.append({"trial_id": trial["trial_id"], "prompt_id": trial["prompt_id"],
                                   "search_action": index, "query": query,
                                   "is_site_query": int(bool(targets)),
                                   "site_target": targets[0] if targets else ""})
            sources += [u for _, u in entries]
            for position, (key, _) in enumerate(entries, start=1):
                host = _host(key)
                record = trail.setdefault((trial["trial_id"], key), {
                    "first_call": index, "calls_in_response": len(searches),
                    "position": position, "from_site_query": bool(call_targets),
                    "website_was_site_target": False, "genuine_appearances": 0})
                record["genuine_appearances"] += 1
                if any(host == t or host.endswith("." + t) for t in call_targets):
                    record["website_was_site_target"] = True
        usage = raw.get("usage") or {}
        billed = ((raw.get("tool_usage") or {}).get("web_search") or {}).get("num_requests")
        if billed is None:
            billed = len(searches)
        tokens_in, tokens_out = usage.get("input_tokens") or 0, usage.get("output_tokens") or 0
        cost = tokens_in / 1e6 * PRICE_INPUT + tokens_out / 1e6 * PRICE_OUTPUT + billed * PRICE_SEARCH
        breadth.append({
            "trial_id": trial["trial_id"], "prompt_id": trial["prompt_id"],
            "repeat": trial["repeat"], "search_actions": len(searches),
            "queries": len(queries), "site_queries": sum("site:" in q for q in queries),
            "queries_per_action": round(len(queries) / len(searches), 2) if searches else 0,
            "open_page_events": len(opens), "find_in_page_events": len(finds),
            "sources_returned": len(sources), "distinct_sources": len({canon(u) for u in sources}),
            "appended_citation_tail_removed": tail,
            "distinct_websites": len({_host(u) for u in sources}),
            "billed_searches": billed, "input_tokens": tokens_in, "output_tokens": tokens_out,
            "reasoning_tokens": (usage.get("output_tokens_details") or {}).get("reasoning_tokens"),
            "cost_usd": round(cost, 4)})
    breadth.sort(key=lambda r: -r["distinct_sources"])

    def website_type(host):
        for label, domains in classes.items():
            if any(host == d or host.endswith("." + d) for d in domains):
                return label
        if any(host == t or host.endswith("." + t) or t.endswith("." + host)
               for t in site_targets):
            return "searched_directly"
        return "unclassified"

    # ---- 2. recurrence across prompts ------------------------------------ #
    rows = [r for r in read_csv(analysis / "source_trials.csv") if r.get("source_usable") == "1"]
    if not rows:
        raise ValueError("no usable rows in source_trials.csv; run analyse first")
    by_doc = defaultdict(lambda: {"prompts": set(), "rows": 0, "cited": 0})
    by_site = defaultdict(lambda: {"prompts": set(), "pages": set(), "rows": 0, "cited": 0})
    for row in rows:
        key, host = row["url_key"], _host(row["url_key"])
        doc, site = by_doc[key], by_site[host]
        doc["prompts"].add(row["prompt_id"])
        site["prompts"].add(row["prompt_id"])
        site["pages"].add(key)
        for record in (doc, site):
            record["rows"] += 1
            record["cited"] += int(row["cited"] == "1")

    site_rows = [{"website": host, "website_type": website_type(host),
                  "prompts": len(v["prompts"]), "distinct_pages": len(v["pages"]),
                  "rows": v["rows"], "cited": v["cited"],
                  "citation_rate": round(v["cited"] / v["rows"], 4),
                  "prompt_ids": sorted(v["prompts"])}
                 for host, v in by_site.items()]
    site_rows.sort(key=lambda r: (-r["prompts"], -r["rows"]))
    doc_rows = [{"url_key": key, "website": _host(key), "website_type": website_type(_host(key)),
                 "page_kind": page_kind(key), "file_type": file_type(key),
                 "prompts": len(v["prompts"]), "rows": v["rows"], "cited": v["cited"],
                 "prompt_ids": sorted(v["prompts"])}
                for key, v in by_doc.items()]
    doc_rows.sort(key=lambda r: (-r["prompts"], -r["rows"]))

    # ---- 3. composition of cited vs uncited ------------------------------ #
    site_prompts = {host: len(v["prompts"]) for host, v in by_site.items()}

    def recurrence_band(host):
        n = site_prompts[host]
        return "1 prompt" if n == 1 else ("2-3 prompts" if n <= 3 else "4+ prompts")

    composition = []
    for dimension, fn in (
            ("website_type", lambda r: website_type(_host(r["url_key"]))),
            ("page_kind", lambda r: page_kind(r["url_key"])),
            ("file_type", lambda r: file_type(r["url_key"])),
            ("website_recurrence", lambda r: recurrence_band(_host(r["url_key"]))),
            ("explicitly_opened", lambda r: "opened" if r.get("opened") == "1" else "not opened")):
        tally = defaultdict(lambda: [0, 0])
        for row in rows:
            tally[fn(row)][0] += 1
            tally[fn(row)][1] += int(row["cited"] == "1")
        total_uncited = sum(n - c for n, c in tally.values()) or 1
        for value, (n, cited) in sorted(tally.items(), key=lambda kv: -kv[1][0]):
            composition.append({"dimension": dimension, "value": value, "rows": n,
                                "cited": cited, "uncited": n - cited,
                                "citation_rate": round(cited / n, 4),
                                "share_of_uncited": round((n - cited) / total_uncited, 4)})

    never_cited = [r for r in composition if r["cited"] == 0 and r["rows"] >= 20]

    # ---- 4. search trail: where each source sat when the model saw it ------ #
    # Positions are GENUINE positions: the appended copy of the cited URLs at the
    # end of the last search call has already been removed above.
    def position_band(p):
        return "1-3" if p <= 3 else "4-10" if p <= 10 else "11-20" if p <= 20 else "21+"

    trail_rows = []
    for row in rows:
        t = trail.get((row["trial_id"], row["url_key"]))
        if t is None:
            continue
        trail_rows.append({
            "trial_id": row["trial_id"], "prompt_id": row["prompt_id"],
            "url_key": row["url_key"], "cited": int(row["cited"] == "1"),
            "first_call": t["first_call"], "calls_in_response": t["calls_in_response"],
            "position": t["position"], "position_band": position_band(t["position"]),
            "top_3": int(t["position"] <= 3), "top_10": int(t["position"] <= 10),
            "from_site_query": int(t["from_site_query"]),
            "website_was_site_target": int(t["website_was_site_target"]),
            "later_call": int((t["first_call"] - 1) / max(t["calls_in_response"] - 1, 1) > 0.5),
            "genuine_appearances": t["genuine_appearances"],
            "pdf_or_forum": int(page_kind(row["url_key"]) in ("pdf document", "forum thread"))})

    for dimension in ("position_band", "from_site_query", "website_was_site_target"):
        tally = defaultdict(lambda: [0, 0])
        for row in trail_rows:
            tally[str(row[dimension])][0] += 1
            tally[str(row[dimension])][1] += row["cited"]
        total_uncited = sum(n - c for n, c in tally.values()) or 1
        for value, (n, cited) in sorted(tally.items()):
            composition.append({"dimension": dimension, "value": value, "rows": n,
                                "cited": cited, "uncited": n - cited,
                                "citation_rate": round(cited / n, 4),
                                "share_of_uncited": round((n - cited) / total_uncited, 4)})

    trail_effects = []
    for subset_label, subset in (("all sources", trail_rows),
                                 ("excluding PDFs and forums",
                                  [r for r in trail_rows if not r["pdf_or_forum"]])):
        for feature, label in (("top_3", "in top 3 of its search call"),
                               ("top_10", "in top 10 of its search call"),
                               ("from_site_query", "came from a call with site: queries"),
                               ("website_was_site_target", "its website was the site: target"),
                               ("later_call", "first appeared in the later half of calls")):
            with_f = [r for r in subset if r[feature]]
            without = [r for r in subset if not r[feature]]
            trail_effects.append({
                "subset": subset_label, "feature": label,
                "rows_with": len(with_f), "rate_with":
                    round(sum(r["cited"] for r in with_f) / len(with_f), 4) if with_f else None,
                "rows_without": len(without), "rate_without":
                    round(sum(r["cited"] for r in without) / len(without), 4) if without else None,
                "odds_ratio_within_response": _mantel_haenszel(subset, feature)})

    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "source_trail.csv", trail_rows)
    write_csv(out / "trail_effects.csv", trail_effects)
    write_csv(out / "search_breadth.csv", breadth)
    write_csv(out / "queries.csv", query_rows)
    write_csv(out / "website_recurrence.csv", site_rows)
    write_csv(out / "document_recurrence.csv", doc_rows)
    write_csv(out / "citation_composition.csv", composition)
    unclassified = Counter(_host(r["url_key"]) for r in rows
                           if website_type(_host(r["url_key"])) == "unclassified")
    write_csv(out / "unclassified_websites.csv",
              [{"website": h, "rows": n} for h, n in unclassified.most_common()],
              ["website", "rows"])

    def _corr(xs, ys):
        n = len(xs)
        if n < 3:
            return None
        mx, my = sum(xs) / n, sum(ys) / n
        sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        sx = sum((x - mx) ** 2 for x in xs) ** 0.5
        sy = sum((y - my) ** 2 for y in ys) ** 0.5
        return round(sxy / (sx * sy), 3) if sx and sy else None

    summary = {
        "responses": len(breadth),
        "total_cost_usd": round(sum(r["cost_usd"] for r in breadth), 2),
        "mean_cost_per_response_usd": round(sum(r["cost_usd"] for r in breadth) / len(breadth), 4)
        if breadth else None,
        "corr_queries_vs_distinct_sources": _corr([r["queries"] for r in breadth],
                                                  [r["distinct_sources"] for r in breadth]),
        "responses_with_any_open_page": sum(r["open_page_events"] > 0 for r in breadth),
        "distinct_documents": len(by_doc),
        "documents_in_one_prompt_only": sum(len(v["prompts"]) == 1 for v in by_doc.values()),
        "distinct_websites": len(by_site),
        "websites_in_one_prompt_only": sum(len(v["prompts"]) == 1 for v in by_site.values()),
        "unclassified_rows": sum(unclassified.values()),
        "categories_never_cited_with_20plus_rows": [
            f"{r['dimension']}={r['value']} ({r['rows']} rows, "
            f"{r['share_of_uncited']:.0%} of all uncited)" for r in never_cited],
        "caution": ("Descriptive. 'searched_directly' websites were targets of the model's own "
                    "site: queries, so their higher citation rate is partly built in by the "
                    "model's choice to go there."),
    }
    summary["appended_citation_tail_removed_in_responses"] = sum(
        1 for r in breadth if r["appended_citation_tail_removed"])
    write_json(out / "explore_summary.json", summary)
    _print(breadth, site_rows, composition, {**summary, "_trail_effects": trail_effects})
    return summary


def _print(breadth, site_rows, composition, summary):
    print("\n1. SEARCH BREADTH PER RESPONSE")
    print(f"   {'prompt':<20}{'actions':>8}{'queries':>8}{'site:':>6}{'opens':>6}"
          f"{'sources':>8}{'sites':>6}{'cost $':>8}")
    for r in breadth:
        print(f"   {r['prompt_id'][:19]:<20}{r['search_actions']:>8}{r['queries']:>8}"
              f"{r['site_queries']:>6}{r['open_page_events']:>6}{r['distinct_sources']:>8}"
              f"{r['distinct_websites']:>6}{r['cost_usd']:>8.3f}")
    print(f"   correlation(queries, distinct sources) = {summary['corr_queries_vs_distinct_sources']}")
    print(f"   total cost {summary['total_cost_usd']} USD, "
          f"mean {summary['mean_cost_per_response_usd']} per response")

    print("\n2. WEBSITES APPEARING IN THE MOST PROMPTS")
    for r in site_rows[:10]:
        print(f"   {r['website'][:30]:<31}{r['prompts']:>2} prompts {r['rows']:>4} rows "
              f"{r['cited']:>3} cited  {r['citation_rate']:>6.1%}  {r['website_type']}")
    print(f"   {summary['documents_in_one_prompt_only']}/{summary['distinct_documents']} documents "
          f"and {summary['websites_in_one_prompt_only']}/{summary['distinct_websites']} websites "
          "appear in one prompt only")

    for dimension in ("website_type", "page_kind", "website_recurrence"):
        print(f"\n3. CITATION RATE BY {dimension.upper()}")
        for r in (x for x in composition if x["dimension"] == dimension):
            print(f"   {r['value'][:22]:<23}{r['rows']:>5} rows {r['cited']:>4} cited "
                  f"{r['citation_rate']:>7.1%}   {r['share_of_uncited']:>5.0%} of uncited")
    if summary["categories_never_cited_with_20plus_rows"]:
        print("\n   NEVER CITED (20+ rows):")
        for line in summary["categories_never_cited_with_20plus_rows"]:
            print("    -", line)
    print("\n4. SEARCH TRAIL (within-response odds ratios; >1 means more likely cited)")
    for r in summary.get("_trail_effects", []):
        o = r["odds_ratio_within_response"]
        print(f"   [{r['subset'][:13]:<13}] {r['feature']:<40} "
              f"{(r['rate_with'] or 0):>6.1%} vs {(r['rate_without'] or 0):>6.1%}   "
              f"OR {o if o is not None else 'n/a'}")
    print(f"\n   {summary['unclassified_rows']} rows from unclassified websites "
          "-> see unclassified_websites.csv and extend config/domain_classes.json")
