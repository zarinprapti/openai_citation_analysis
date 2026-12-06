"""Brand layer.

The study is about brand recommendations, so a source-only table cannot answer
it and cannot feed the existing xgb_brand_rank / logistic_regression scripts.
This module recovers the brand level from the answer text:

  * which brands the model recommended, and in what order
  * which sources sit inside the cited span supporting each brand mention
    (``citation_supports_brand``), so "a citation" is not automatically read as
    "an endorsement of a brand"

Matching is dictionary-based and deliberately conservative: an alias must match
on word boundaries. Unknown brands are reported in ``unmatched_capitalised`` so
the dictionary can be extended rather than silently under-counting.
"""

import re
from collections import OrderedDict

# Sections of a recommendation answer that are not the recommendation itself.
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s*(.+?)\s*$", re.MULTILINE)
_CAPITALISED = re.compile(r"\b([A-Z][A-Za-z&'.\-]{2,}(?:\s+[A-Z][A-Za-z&'.\-]{2,}){0,2})\b")
_STOP = {
    "The", "This", "That", "These", "Those", "If", "For", "But", "And", "You", "Your",
    "It", "They", "There", "What", "When", "Which", "While", "With", "Best", "Top",
    "UK", "US", "USA", "Note", "Overall", "Why", "How", "Here", "Some", "Most", "Many",
    "Reddit", "TikTok", "Google", "Instagram", "Source", "Sources", "Summary",
}


def _alias_pattern(alias):
    return re.compile(r"(?<![\w&])" + re.escape(alias).replace(r"\ ", r"\s+") + r"(?![\w&])",
                      re.IGNORECASE)


def compile_dictionary(brand_config):
    """brand_config: {"canonical name": ["alias", ...], ...}"""
    compiled = OrderedDict()
    for canonical, aliases in brand_config.items():
        terms = [canonical, *aliases]
        # Longest alias first so "Levi's Premium" wins over "Levi's".
        compiled[canonical] = [_alias_pattern(a) for a in sorted(terms, key=len, reverse=True)]
    return compiled


def extract(answer, citations, brand_config, near_chars=240):
    """Return (brand_rows, unmatched_capitalised)."""
    compiled = compile_dictionary(brand_config)
    spans = []           # (start, end, canonical)
    for canonical, patterns in compiled.items():
        for pattern in patterns:
            for match in pattern.finditer(answer):
                if any(s < match.end() and match.start() < e for s, e, _ in spans):
                    continue      # already claimed by a longer alias
                spans.append((match.start(), match.end(), canonical))
    spans.sort()

    cited_spans = [(c.get("answer_start"), c.get("answer_end"), c.get("url_key"))
                   for c in citations
                   if c.get("answer_start") is not None and c.get("url_key")]

    rows, order = [], 0
    seen = {}
    for start, end, canonical in spans:
        if canonical not in seen:
            order += 1
            seen[canonical] = {
                "brand": canonical, "mention_order": order, "mentions": 0,
                "first_char": start, "in_heading": 0, "supporting_url_keys": set(),
            }
        record = seen[canonical]
        record["mentions"] += 1
        line_start = answer.rfind("\n", 0, start) + 1
        if _HEADING.match(answer, line_start) or answer[line_start:start].strip().startswith(("-", "*", "1.")):
            record["in_heading"] = 1
        for cite_start, cite_end, key in cited_spans:
            cite_end = cite_end if cite_end is not None else cite_start
            # A citation supports a brand if its annotated span overlaps the
            # mention, or sits within `near_chars` of it in the same passage.
            if cite_start - near_chars <= start <= cite_end + near_chars:
                record["supporting_url_keys"].add(key)

    for record in seen.values():
        keys = sorted(record.pop("supporting_url_keys"))
        record["supporting_url_keys"] = keys
        record["n_supporting_sources"] = len(keys)
        record["has_supporting_citation"] = int(bool(keys))
        rows.append(record)
    rows.sort(key=lambda r: r["mention_order"])

    known = {a.lower() for c, al in brand_config.items() for a in [c, *al]}
    unmatched = OrderedDict()
    for match in _CAPITALISED.finditer(answer):
        text = match.group(1).strip()
        if text.lower() in known or text.split()[0] in _STOP:
            continue
        unmatched[text] = unmatched.get(text, 0) + 1
    return rows, [{"text": t, "count": n} for t, n in
                  sorted(unmatched.items(), key=lambda kv: -kv[1])[:40]]
