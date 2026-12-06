"""BM25 relevance and keywords for every scraped page in groups A and B.

BM25 is the classic search-engine ranking formula. For a query q and a page d:

    score(q, d) = sum over query terms t of
                  idf(t) * tf(t,d) * (k1 + 1) / (tf(t,d) + k1 * (1 - b + b * len(d) / avg_len))

    idf(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))

tf = how often the term is on the page, df = how many pages contain it, N = pages in
the corpus. k1 = 1.2 caps the reward for repeating a word; b = 0.75 stops long pages
winning just by being long. Values are the standard defaults (Robertson and Zaragoza 2009).

Design decisions (fixed before looking at outcomes):
  - One corpus: every page scraped for the study, so a score means the same thing in
    every response. Pages that were not scraped get NO score (missing, never 0).
  - Three fields per page, scored separately: `title` (title + h1, what a search result
    shows), `body` (trafilatura's main text) and `full` (BeautifulSoup: all visible text
    minus menus, headers and footers; keeps product grids that trafilatura drops).
  - Three queries per page in a response: the user's prompt, the queries of the search
    call that first returned the page, and the best of all queries in that response.
    `site:` operators are stripped; the site name itself is kept as a word.
  - Re-ranking: inside each search call, pages are re-ranked by BM25 against that
    call's queries and compared with the position OpenAI gave them.
  - Keywords: each page's top terms by BM25 term weight, and the terms whose average
    weight differs most between cited and uncited pages.
"""

import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from .analyse import read_csv, write_csv

K1, B = 1.2, 0.75

STOPWORDS = set("""
a about above after again against all also am an and any are aren't as at be because been
before being below between both but by can could did do does doing down during each few
for from further had has have having he her here hers herself him himself his how i if in
into is it its itself just me more most my myself no nor not now of off on once only or
other our ours ourselves out over own same she should so some such than that the their
theirs them themselves then there these they this those through to too under until up
very was we were what when where which while who whom why will with would you your yours
yourself yourselves s t don won ll ve re m d i'm it's
www com co uk https http html
""".split())


def _fold(text):
    text = unicodedata.normalize("NFKD", text or "")
    return "".join(c for c in text if not unicodedata.combining(c)).lower()


def stem(word):
    """Deliberately light: plural and possessive only, so 'jeans'/'jean' and
    'brands'/'brand' meet, while brand names stay recognisable."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith("es") and word[-3] in "sxz":
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def tokenize(text):
    text = _fold(text).replace("’", "'")
    text = re.sub(r"(\w)'s\b", r"\1s", text)            # levi's -> levis -> stem: levi
    text = re.sub(r"\bsite:([\w.\-]+)", lambda m: " " + m.group(1).split(".")[0] + " ", text)
    words = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text)
    out = []
    for word in words:
        for part in word.split("-") if "-" in word else [word]:
            if part and part not in STOPWORDS and (len(part) > 1 or part.isdigit()):
                out.append(stem(part))
    return out


class BM25:
    def __init__(self, documents, k1=K1, b=B):
        """documents: {doc_id: [tokens]}"""
        self.k1, self.b = k1, b
        self.tf = {d: Counter(tokens) for d, tokens in documents.items()}
        self.length = {d: len(tokens) for d, tokens in documents.items()}
        self.n = len(documents)
        self.avg = (sum(self.length.values()) / self.n) if self.n else 0.0
        df = Counter()
        for counts in self.tf.values():
            df.update(counts.keys())
        self.idf = {t: math.log(1 + (self.n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def term_weight(self, term, doc):
        tf = self.tf[doc].get(term, 0)
        if not tf:
            return 0.0
        norm = self.k1 * (1 - self.b + self.b * self.length[doc] / (self.avg or 1))
        return self.idf.get(term, 0.0) * tf * (self.k1 + 1) / (tf + norm)

    def score(self, query_tokens, doc):
        if doc not in self.tf:
            return None
        return sum(self.term_weight(t, doc) for t in set(query_tokens))

    def keywords(self, doc, top=15):
        weights = {t: self.term_weight(t, doc) for t in self.tf.get(doc, {})}
        return sorted(weights.items(), key=lambda kv: (-kv[1], kv[0]))[:top]


def _load_texts(pages_path):
    pages_path = Path(pages_path)
    rows = read_csv(pages_path / "pages.csv")
    title, body, full, missing = {}, {}, {}, {}
    for row in rows:
        path = pages_path / "extracted" / f"{row['page_id']}.json"
        if row.get("extracted") != "1" or not path.is_file():
            missing[row["url_key"]] = row.get("status") or "not_extracted"
            continue
        ex = json.loads(path.read_text(encoding="utf-8"))
        h1 = " ".join((ex.get("headings") or {}).get("h1") or [])
        title[row["url_key"]] = tokenize(f"{ex.get('title') or ''} {h1}")
        body[row["url_key"]] = tokenize(ex.get("text") or "")
        full[row["url_key"]] = tokenize(ex.get("text_full") or ex.get("text") or "")
    return title, body, full, missing


def _rank(values):
    """1 = best (highest score). Ties share the better rank."""
    order = sorted(values, key=lambda kv: -kv[1])
    ranks, previous, current = {}, None, 0
    for index, (key, value) in enumerate(order, start=1):
        if value != previous:
            current, previous = index, value
        ranks[key] = current
    return ranks


def _spearman(pairs):
    if len(pairs) < 3:
        return None
    def ranks(xs):
        order = sorted(range(len(xs)), key=lambda i: xs[i])
        r = [0.0] * len(xs)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2 + 1
            i = j + 1
        return r
    a, b = ranks([p[0] for p in pairs]), ranks([p[1] for p in pairs])
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    cov = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    va = math.sqrt(sum((x - ma) ** 2 for x in a))
    vb = math.sqrt(sum((y - mb) ** 2 for y in b))
    return round(cov / (va * vb), 4) if va and vb else None


def _mantel_haenszel(rows, feature):
    strata = defaultdict(list)
    for row in rows:
        strata[row["trial_id"]].append(row)
    num = den = 0.0
    for group in strata.values():
        n = len(group)
        a = sum(1 for r in group if r[feature] and r["cited"])
        b_ = sum(1 for r in group if r[feature] and not r["cited"])
        c = sum(1 for r in group if not r[feature] and r["cited"])
        d = sum(1 for r in group if not r[feature] and not r["cited"])
        num += a * d / n
        den += b_ * c / n
    return round(num / den, 3) if den else None


def run_bm25(pages_path, explore_path, analysis_path, out_path, top_keywords=15):
    explore_path, out = Path(explore_path), Path(out_path)
    title_docs, body_docs, full_docs, missing = _load_texts(pages_path)
    if not body_docs:
        raise ValueError("no extracted pages found; run `scrape` first")
    title_index, body_index, full_index = BM25(title_docs), BM25(body_docs), BM25(full_docs)

    trail = read_csv(explore_path / "source_trail.csv")
    queries = defaultdict(list)                 # (trial_id, call) -> [tokens per query]
    all_queries = defaultdict(list)             # trial_id -> [tokens per query]
    for q in read_csv(explore_path / "queries.csv"):
        tokens = tokenize(q["query"])
        queries[(q["trial_id"], int(q["search_action"]))].append(tokens)
        all_queries[q["trial_id"]].append(tokens)
    prompts = {}
    for row in read_csv(Path(analysis_path) / "source_trials.csv"):
        prompts.setdefault(row["trial_id"], tokenize(row.get("prompt") or ""))

    rows = []
    for t in trail:
        key, trial = t["url_key"], t["trial_id"]
        call = int(t["first_call"])
        row = {"trial_id": trial, "prompt_id": t["prompt_id"], "url_key": key,
               "cited": int(t["cited"]), "first_call": call, "openai_position": int(t["position"]),
               "scraped": int(key in body_docs), "missing_reason": missing.get(key, "")}
        if key in body_docs:
            call_queries = queries.get((trial, call)) or [[]]
            for field, index in (("title", title_index), ("body", body_index),
                                 ("full", full_index)):
                row[f"bm25_prompt_{field}"] = round(index.score(prompts.get(trial, []), key), 4)
                row[f"bm25_query_{field}"] = round(max(index.score(q, key) for q in call_queries), 4)
                row[f"bm25_best_query_{field}"] = round(max(
                    (index.score(q, key) for q in all_queries.get(trial, [[]])), default=0.0), 4)
            row["body_words"] = body_index.length[key]
        rows.append(row)

    # re-rank inside each search call (only pages that were scraped can be ranked)
    by_call = defaultdict(list)
    for row in rows:
        if row["scraped"]:
            by_call[(row["trial_id"], row["first_call"])].append(row)
    correlations = []
    for group in by_call.values():
        ranks = _rank([(id(r), r["bm25_query_body"]) for r in group])
        ranks_full = _rank([(id(r), r["bm25_query_full"]) for r in group])
        # OpenAI's order among the SAME scraped pages, so both top-3s compete on equal terms
        openai = _rank([(id(r), -r["openai_position"]) for r in group])
        top = max(r["bm25_query_body"] for r in group) or 1.0
        for r in group:
            r["bm25_rank_in_call"] = ranks[id(r)]
            r["bm25_full_rank_in_call"] = ranks_full[id(r)]
            r["openai_rank_among_scraped"] = openai[id(r)]
            r["bm25_share_of_best_in_call"] = round(r["bm25_query_body"] / top, 4)
            r["bm25_top3_in_call"] = int(ranks[id(r)] <= 3)
            r["bm25_full_top3_in_call"] = int(ranks_full[id(r)] <= 3)
            r["openai_top3_among_scraped"] = int(openai[id(r)] <= 3)
        correlations.append(_spearman([(r["openai_position"], r["bm25_rank_in_call"])
                                       for r in group]))
    write_csv(out / "bm25_scores.csv", rows)

    # keywords per page
    keyword_rows = []
    for key in sorted(body_docs):
        for rank, (term, weight) in enumerate(body_index.keywords(key, top_keywords), start=1):
            keyword_rows.append({"url_key": key, "rank": rank, "term": term,
                                 "bm25_weight": round(weight, 4), "count": body_index.tf[key][term]})
    write_csv(out / "bm25_page_keywords.csv", keyword_rows)

    # terms that separate cited from uncited pages (page-in-response level)
    scored = [r for r in rows if r["scraped"]]
    cited_pages = [r["url_key"] for r in scored if r["cited"]]
    uncited_pages = [r["url_key"] for r in scored if not r["cited"]]
    term_rows = []
    vocabulary = {t for k in set(cited_pages + uncited_pages) for t in body_index.tf[k]}
    for term in vocabulary:
        def mean_weight(keys):
            return sum(body_index.term_weight(term, k) for k in keys) / len(keys) if keys else 0.0
        def share(keys):
            return sum(1 for k in keys if term in body_index.tf[k]) / len(keys) if keys else 0.0
        if share(cited_pages + uncited_pages) * len(cited_pages + uncited_pages) < 5:
            continue                                            # too rare to compare
        term_rows.append({"term": term,
                          "mean_weight_cited": round(mean_weight(cited_pages), 4),
                          "mean_weight_uncited": round(mean_weight(uncited_pages), 4),
                          "difference": round(mean_weight(cited_pages) - mean_weight(uncited_pages), 4),
                          "share_of_cited_pages": round(share(cited_pages), 4),
                          "share_of_uncited_pages": round(share(uncited_pages), 4)})
    term_rows.sort(key=lambda r: -r["difference"])
    write_csv(out / "bm25_terms_cited_vs_uncited.csv", term_rows)

    # summary: does the model cite what best matches the query?
    rate = lambda rs: round(sum(r["cited"] for r in rs) / len(rs), 4) if rs else None  # noqa: E731
    for r in scored:
        r["openai_top3"] = int(r["openai_position"] <= 3)
    web = [r for r in rows if not str(r.get("missing_reason", "")).startswith("skipped")]
    valid = [c for c in correlations if c is not None]
    summary = {
        "pages_scored": len(body_docs), "rows": len(rows), "rows_scored": len(scored),
        "rows_missing_text": len(rows) - len(scored),
        # web pages only: PDFs and Reddit are skipped by design and are never cited
        "missing_rate_cited": rate([{"cited": int(not r["scraped"])} for r in web if r["cited"]]),
        "missing_rate_uncited": rate([{"cited": int(not r["scraped"])} for r in web
                                      if not r["cited"]]),
        "rows_skipped_by_design": len(rows) - len(web),
        "citation_rate_bm25_top3_in_call": rate([r for r in scored if r["bm25_top3_in_call"]]),
        "citation_rate_bm25_not_top3": rate([r for r in scored if not r["bm25_top3_in_call"]]),
        "odds_ratio_bm25_top3_within_response": _mantel_haenszel(scored, "bm25_top3_in_call"),
        "odds_ratio_openai_top3_within_response": _mantel_haenszel(scored, "openai_top3_among_scraped"),
        "odds_ratio_bm25_full_top3_within_response": _mantel_haenszel(scored, "bm25_full_top3_in_call"),
        "median_spearman_openai_position_vs_bm25_rank": (sorted(valid)[len(valid) // 2]
                                                        if valid else None),
        "reading": ("Spearman near 1: OpenAI's order matches BM25 (word matching). Near 0: "
                    "OpenAI ranks on something else. Compare the two odds ratios: if "
                    "OpenAI's top 3 predicts citation better than BM25's top 3, position in "
                    "the search results matters beyond word match."),
        "parameters": {"k1": K1, "b": B, "corpus": "all scraped pages", "stemming": "plural only"},
    }
    (out / "bm25_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"scored {summary['rows_scored']}/{summary['rows']} page-in-response rows "
          f"({summary['pages_scored']} pages with text)")
    print(f"missing text (web pages only; {summary['rows_skipped_by_design']} PDF/Reddit rows "
          f"skipped by design): cited {summary['missing_rate_cited']}, uncited "
          f"{summary['missing_rate_uncited']}  <- should be similar")
    print(f"cited when BM25 top 3 in its call: {summary['citation_rate_bm25_top3_in_call']} "
          f"vs {summary['citation_rate_bm25_not_top3']}")
    print(f"within-response odds ratios, same scraped pages: BM25 main-text top 3 "
          f"{summary['odds_ratio_bm25_top3_within_response']} | BM25 full-text top 3 "
          f"{summary['odds_ratio_bm25_full_top3_within_response']} | OpenAI top 3 "
          f"{summary['odds_ratio_openai_top3_within_response']}")
    print(f"median Spearman, OpenAI position vs BM25 rank: "
          f"{summary['median_spearman_openai_position_vs_bm25_rank']}")
    print(f"tables in {out}")
    return summary
