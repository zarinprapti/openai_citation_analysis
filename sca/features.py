"""Feature registry with information-set discipline.

THE RULE THIS FILE ENFORCES
---------------------------
A model cannot use information it did not have. When the model decided whether
to OPEN a page, all it had was the search impression: the query, the title, the
snippet and the position. It had not read the page. So a stage-1 model of
P(open | served) must not contain page-content features -- word count, evidence
score, publication date read off the page, anything.

Putting a page feature in the stage-1 model is not a small statistical sin. It
produces a confident, publishable-looking coefficient for a quantity the model
provably could not have conditioned on. Every feature here is therefore tagged
with the earliest decision point at which it became visible, and `for_stage()`
refuses to hand a stage-1 model anything tagged `page` or `outcome`.

    serve    visible in the search result impression  -> usable in stage 1 and 2
    page     visible only after opening the page      -> usable in stage 2 only
    outcome  derived from the citation itself         -> never usable as a predictor
"""

import math
import re

STAGES = ("serve", "page", "outcome")

_WORD = re.compile(r"[a-z0-9']+")
_NUMBER = re.compile(r"\b\d+(?:[.,]\d+)?\b")
_MONEY = re.compile(r"[£$€]\s?\d")
_YEAR = re.compile(r"\b(19|20|21)\d{2}\b")
_COMPARATIVE = re.compile(
    r"\b(versus|vs\.?|compared (?:to|with)|better than|best for|unlike|whereas)\b", re.I)
_TESTING = re.compile(
    r"\b(we tested|our tests?|tested \d+|lab test|wear[- ]test|trial(?:l)?ed|"
    r"hands[- ]on|measured|we wore|road test)\b", re.I)
_LIST = re.compile(r"(?m)^\s*(?:[-*•]|\d+[.)])\s+")
_HEADING = re.compile(r"(?m)^\s{0,3}#{1,6}\s+\S")


class Feature:
    """`needs` records the weakest telemetry that can supply this feature.

    "native"       computable from the OpenAI web_search inventory (url + title)
    "instrumented" requires the search snippet or the true rank, which the native
                   API never returns, so only an instrumented run can provide it
    """

    __slots__ = ("name", "stage", "kind", "fn", "doc", "needs")

    def __init__(self, name, stage, kind, fn, doc, needs="instrumented"):
        assert stage in STAGES, stage
        assert needs in ("native", "instrumented"), needs
        self.name, self.stage, self.kind, self.fn, self.doc = name, stage, kind, fn, doc
        self.needs = needs


def _tokens(text):
    return set(_WORD.findall((text or "").lower()))


def _overlap(a, b):
    """Jaccard overlap of token sets; 0 when either side is empty."""
    ta, tb = _tokens(a), _tokens(b)
    return len(ta & tb) / len(ta | tb) if ta and tb else 0.0


def _coverage(query, text):
    """Share of query tokens present in the text. Directional, unlike Jaccard.

    Returns None when the query is unknown. A source surfaced by two different
    searches has no single attributable query, and native telemetry may omit the
    title entirely. Returning 0.0 there would record "no overlap" for something
    that was never measured, and build_matrix would silently keep the row.
    """
    if not query or not text:
        return None
    tq, tt = _tokens(query), _tokens(text)
    if not tq:
        return None
    return len(tq & tt) / len(tq)


# --------------------------------------------------------------------------- #
#  serve-stage features: everything visible in a search impression
# --------------------------------------------------------------------------- #

SERVE = [
    Feature("serve_rank", "serve", "numeric",
            lambda r: _num(r.get("serve_rank")),
            "1-based position in the result list the model was shown"),
    Feature("serve_rank_log", "serve", "numeric",
            lambda r: math.log(_num(r.get("serve_rank")) or 1) if _num(r.get("serve_rank")) else None,
            "log position; rank effects are usually multiplicative"),
    Feature("serve_top3", "serve", "binary",
            lambda r: _bin(_num(r.get("serve_rank")) is not None and _num(r["serve_rank"]) <= 3),
            "shown in the top three results"),
    Feature("snippet_chars", "serve", "numeric",
            lambda r: len(r.get("serve_snippet") or ""),
            "length of the snippet text shown"),
    Feature("snippet_query_coverage", "serve", "numeric",
            lambda r: _coverage(r.get("serve_query"), r.get("serve_snippet")),
            "share of query terms appearing in the snippet"),
    Feature("title_query_coverage", "serve", "numeric",
            lambda r: _coverage(r.get("serve_query"), r.get("serve_title")),
            "share of query terms appearing in the title", needs="native"),
    Feature("title_snippet_overlap", "serve", "numeric",
            lambda r: _overlap(r.get("serve_title"), r.get("serve_snippet")),
            "how much the snippet just repeats the title"),
    Feature("snippet_has_number", "serve", "binary",
            lambda r: _bin(_NUMBER.search(r.get("serve_snippet") or "")),
            "snippet contains a numeric fact"),
    Feature("snippet_has_price", "serve", "binary",
            lambda r: _bin(_MONEY.search(r.get("serve_snippet") or "")),
            "snippet contains a price"),
    Feature("snippet_has_year", "serve", "binary",
            lambda r: _bin(_YEAR.search(r.get("serve_snippet") or "")),
            "snippet contains a year"),
    Feature("snippet_has_comparison", "serve", "binary",
            lambda r: _bin(_COMPARATIVE.search(r.get("serve_snippet") or "")),
            "snippet signals a comparison"),
    Feature("snippet_has_testing_claim", "serve", "binary",
            lambda r: _bin(_TESTING.search(r.get("serve_snippet") or "")),
            "snippet claims first-hand testing"),
    Feature("title_chars", "serve", "numeric",
            lambda r: len(r.get("serve_title") or ""), "title length"),
    Feature("url_depth", "serve", "numeric",
            lambda r: (r.get("url_key") or "").count("/") - 2,
            "path segments in the URL", needs="native"),
    Feature("url_has_year", "serve", "binary",
            lambda r: _bin(_YEAR.search(r.get("url_key") or "")),
            "URL slug contains a year", needs="native"),
    Feature("url_chars", "serve", "numeric",
            lambda r: len(r.get("url_key") or ""), "URL length"),
    Feature("host_is_known_publisher", "serve", "binary",
            lambda r: _bin((r.get("domain_class") or "") == "publisher"),
            "domain class (a pre-registered list, not a page read)", needs="native"),
    Feature("host_is_forum", "serve", "binary",
            lambda r: _bin((r.get("domain_class") or "") == "forum"),
            "forum/UGC domain", needs="native"),
    Feature("host_is_retailer", "serve", "binary",
            lambda r: _bin((r.get("domain_class") or "") == "retailer"),
            "retailer domain", needs="native"),
    Feature("served_query_index", "serve", "numeric",
            lambda r: _num(r.get("serve_query_index")),
            "which search of the session first surfaced this document"),
    Feature("inventory_order", "serve", "numeric",
            lambda r: _num(r.get("inventory_order")),
            "position within the returned source inventory. NOT documented as a "
            "relevance rank -- treat it as array order and say so in the write-up",
            needs="native"),
    Feature("times_served", "serve", "numeric",
            lambda r: _num(r.get("retrieved_count")),
            "total session count; descriptive only, may occur after opening", needs="native"),
]

# --------------------------------------------------------------------------- #
#  page-stage features: only knowable after opening
# --------------------------------------------------------------------------- #

def page_metrics(text, query=""):
    """Compute every page-body metric once, at parse time.

    The page text can be 12k characters per source; storing it in a CSV would be
    unusable. These columns are computed from the EXACT bytes served to the model
    and then the text itself is dropped.
    """
    text = text or ""
    words = len(text.split())
    return {
        "page_word_count": words,
        "page_query_coverage": round(_coverage(query, text) or 0.0, 4),
        "page_number_density": round(_density(_NUMBER, text), 3),
        "page_has_testing_claim": int(bool(_TESTING.search(text))),
        "page_comparison_density": round(_density(_COMPARATIVE, text), 3),
        "page_list_items": len(_LIST.findall(text)),
        "page_headings": len(_HEADING.findall(text)),
        "page_has_price": int(bool(_MONEY.search(text))),
    }


PAGE = [
    Feature("page_words", "page", "numeric",
            lambda r: _num(r.get("page_word_count")),
            "words in the text served to the model", needs="native"),
    Feature("page_words_log", "page", "numeric",
            lambda r: math.log1p(_num(r.get("page_word_count")) or 0)
            if _num(r.get("page_word_count")) is not None else None, "log length", needs="native"),
    Feature("page_query_coverage", "page", "numeric",
            lambda r: _num(r.get("page_query_coverage")),
            "share of query terms in the page body", needs="native"),
    Feature("page_number_density", "page", "numeric",
            lambda r: _num(r.get("page_number_density")), "numeric facts per 1000 words", needs="native"),
    Feature("page_has_testing_claim", "page", "binary",
            lambda r: _num(r.get("page_has_testing_claim")),
            "page states its own testing method", needs="native"),
    Feature("page_comparison_density", "page", "numeric",
            lambda r: _num(r.get("page_comparison_density")),
            "comparative constructions per 1000 words", needs="native"),
    Feature("page_list_items", "page", "numeric",
            lambda r: _num(r.get("page_list_items")), "list items", needs="native"),
    Feature("page_headings", "page", "numeric",
            lambda r: _num(r.get("page_headings")), "headings", needs="native"),
    Feature("page_has_price", "page", "binary",
            lambda r: _num(r.get("page_has_price")), "price present", needs="native"),
    Feature("page_truncated", "page", "binary",
            lambda r: _bin(_num(r.get("page_chars_served")) and
                           _num(r["page_chars_served"]) >= 11900),
            "text hit the serving cap, so the model saw a partial page"),
    Feature("open_order", "page", "numeric",
            lambda r: _num(r.get("open_order")), "order in which the model opened pages", needs="native"),
    Feature("open_failed", "page", "binary",
            lambda r: _bin(r.get("open_http_status") not in (200, "200", None)),
            "the open returned a non-200 status", needs="native"),
    # Human codes live here too: they are page-reading judgements.
    Feature("relevance_0_to_2", "page", "numeric",
            lambda r: _num(r.get("relevance_0_to_2")), "human relevance code", needs="native"),
    Feature("evidence_0_to_2", "page", "numeric",
            lambda r: _num(r.get("evidence_0_to_2")), "human evidence code", needs="native"),
    Feature("first_hand_testing_yes", "page", "binary",
            lambda r: _bin((r.get("first_hand_testing") or "") == "yes"), "human testing code", needs="native"),
]

OUTCOME = [
    Feature("citation_count", "outcome", "numeric",
            lambda r: _num(r.get("citation_count")), "NEVER a predictor"),
    Feature("citation_order", "outcome", "numeric",
            lambda r: _num(r.get("citation_order")), "NEVER a predictor"),
]

REGISTRY = {f.name: f for f in SERVE + PAGE + OUTCOME}


def _num(value):
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _bin(value):
    return 1.0 if value else 0.0


def _density(pattern, text, per=1000):
    text = text or ""
    words = len(text.split())
    return (len(pattern.findall(text)) / words * per) if words else 0.0


class LeakageError(ValueError):
    """Raised when a model is asked to use information the agent did not have."""


class TelemetryError(ValueError):
    """Raised when a feature needs telemetry this batch simply does not contain."""


def for_stage(stage, names=None, tier="instrumented"):
    """Return the features legitimately usable at `stage` (1 or 2).

    Stage 1 is the open/skip decision: serve-visible information only.
    Stage 2 is the cite decision given the page was opened: serve + page.
    Outcome features are never predictors at either stage.
    """
    if stage == 1:
        allowed = {"serve"}
    elif stage == 2:
        allowed = {"serve", "page"}
    else:
        raise ValueError("stage must be 1 or 2")
    supported = {"native"} if tier == "native" else {"native", "instrumented"}
    if names is None:
        return [f for f in REGISTRY.values()
                if f.stage in allowed and f.needs in supported]
    chosen, leaks, unsupported = [], [], []
    for name in names:
        feature = REGISTRY.get(name)
        if feature is None:
            raise ValueError(f"unknown feature: {name}")
        if feature.stage not in allowed:
            leaks.append(f"{name} (visible only at '{feature.stage}')")
        elif feature.needs not in supported:
            unsupported.append(name)
        else:
            chosen.append(feature)
    if leaks:
        raise LeakageError(
            "these features were not available to the model at stage "
            f"{stage}: {', '.join(leaks)}. "
            "At stage 1 the model had seen only the query, title, snippet and rank.")
    if unsupported:
        raise TelemetryError(
            f"this is a '{tier}' batch, and these features need an instrumented run: "
            f"{', '.join(unsupported)}. The OpenAI web_search API returns only url "
            "and title per consulted source -- no snippet, no rank -- so they cannot "
            "be computed from it. Drop them, or collect an instrumented arm.")
    return chosen


def build_matrix(rows, features):
    """Return (X, names, dropped) with rows carrying a missing value removed."""
    names = [f.name for f in features]
    matrix, kept, dropped = [], [], 0
    for row in rows:
        values = [f.fn(row) for f in features]
        if any(v is None for v in values):
            dropped += 1
            continue
        matrix.append(values)
        kept.append(row)
    return matrix, kept, names, dropped
