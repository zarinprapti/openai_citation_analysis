"""Page features for every scraped page, and cited-vs-uncited contrasts.

Three contrasts are written, because they answer different questions:

  all       every scraped cited page vs every scraped never-cited page
  extreme   the N cited pages cited at the highest search positions vs the N never-cited
            pages that only ever appeared lowest (the comparison asked for)
  control   the same N top cited pages vs the N never-cited pages that ALSO appeared at
            the top. The extreme contrast mixes two things: what gets cited, and what
            OpenAI's search ranks first. Only this control holds position roughly equal,
            so a feature that separates the groups here is about citation, not ranking.

Every feature is computed by a rule that can be inspected (no model). A page counts as
"cited" if it was cited in at least one response; "never cited" if it appeared in search
results and was cited in none. Samples are drawn with a fixed seed and at most
`max_per_site` pages per website, so one retailer cannot fill a group.
"""

import json
import math
import random
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit

from .analyse import read_csv, read_json, write_csv
from .explore import page_kind

MIN_WORDS_FOR_SAMPLE = 50

# brands that are also ordinary words: counted only in exact case and not at the start
# of a sentence ("Next, check the inseam" is not the retailer).
AMBIGUOUS = {"Next", "Yours", "Gap", "Frame", "Mother", "Warehouse", "Hush", "Weekday",
             "Mango", "Lee", "AE", "HM", "COS", "Paige", "Whistles", "Boden", "Evans", "Reiss",
             "Howies"}

AFFILIATE_HOSTS = ("awin1.com", "skimresources.com", "skimlinks.com", "go.redirectingat.com",
                   "linksynergy.com", "rakuten", "shareasale.com", "anrdoezrs.net",
                   "tkqlhce.com", "jdoqocy.com", "dpbolvw.net", "kqzyfj.com", "amzn.to",
                   "rstyle.me", "shopstyle.it", "prf.hn", "pntra.com", "pjtra.com",
                   "howl.me", "shop-links.co", "go.skimresources.com", "tidd.ly",
                   "sovrn.co", "viglink.com", "impact.com", "partnerize")
AFFILIATE_PARAMS = re.compile(r"[?&](tag|affid|aff_id|affiliate|awc|irclickid|clickref)=", re.I)
DISCLOSURE = re.compile(
    r"(may|might|could)\s+earn\s+(a\s+|an\s+)?(small\s+)?(affiliate\s+)?commission"
    r"|affiliate\s+(link|commission|partner)|commission\s+(on|from)\s+(purchases|sales|items)"
    r"|sponsored\s+(post|content|by)|paid\s+partnership|in\s+partnership\s+with"
    r"|we\s+earn\s+(a\s+)?commission|contains\s+affiliate", re.I)
FIRST_HAND = re.compile(
    r"\b(I|we)\s+(have\s+|'ve\s+)?(tried|tested|wore|worn|bought|reviewed|ranked|compared"
    r"|put\s+\w+\s+to\s+the\s+test)\b|\bour\s+(testers?|reviewers?|editors?|team)\s+"
    r"(tried|tested|wore|found|loved|rated)|\b(hands-on|road-?tested|tried\s+and\s+tested)\b",
    re.I)
MEASUREMENT = re.compile(r"\b\d{1,3}(?:\.\d)?\s?(?:cm|mm|in\b|inch(?:es)?|\"|”)", re.I)
FIT_TERMS = re.compile(r"\b(inseam|inside\s+leg|leg\s+length|rise|waist|hip|thigh|stretch"
                       r"|elastane|size\s+guide|size\s+chart|true\s+to\s+size|runs\s+(small|large))\b",
                       re.I)
NEED_TERMS = re.compile(r"\b(petite|tall|curvy|curve|plus[- ]size|short\s+leg|durab\w+"
                        r"|sustainab\w+|organic|recycled|workwear|office|budget|affordable"
                        r"|under\s+£\s?\d+)\b", re.I)
RECOMMENDATION = {"best", "top", "favourite", "favorite", "recommend", "recommended", "pick",
                  "picks", "editor", "editors", "tested", "reviewed", "review", "approved",
                  "choice", "winner", "award", "rated", "rating", "tried", "love", "loved"}
LISTICLE = re.compile(r"\b(\d+)\s+(of\s+the\s+)?(best|top|great|favourite|favorite|must)\b"
                      r"|\b(best|top)\s+\d+\b", re.I)
PRICE = re.compile(r"£\s?\d")
PERCENT = re.compile(r"\b\d+(?:\.\d+)?\s?%")
QUOTE = re.compile(r"[\"“][^\"”]{20,300}[\"”]")
UK_TERMS = re.compile(r"\b(UK|U\.K\.|United Kingdom|Britain|British|England|London)\b")


# --------------------------------------------------------------------------- #
# brands
# --------------------------------------------------------------------------- #
def compile_brands(brand_config):
    patterns = []
    for canonical, aliases in brand_config.items():
        for name in [canonical, *aliases]:
            body = re.escape(name).replace(r"\ ", r"\s+").replace("'", "['’]?")
            if name in AMBIGUOUS:
                # exact case, and not the first word of a sentence or line
                pattern = re.compile(r"(?<![\w&])(?<![.!?:]\s)(?<!^)(?<!\n)" + body + r"(?![\w&])")
            else:
                pattern = re.compile(r"(?<![\w&])" + body + r"(?:['’]s)?(?![\w&])", re.I)
            patterns.append((canonical, pattern))
    return patterns


def brand_counts(text, patterns):
    counts, taken = Counter(), []
    for canonical, pattern in patterns:
        for match in pattern.finditer(text):
            span = match.span()
            if any(a < span[1] and span[0] < b for a, b in taken):
                continue                                  # already counted (alias overlap)
            taken.append(span)
            counts[canonical] += 1
    return counts


def brand_slugs(brand_config):
    slugs = {}
    for canonical, aliases in brand_config.items():
        for name in [canonical, *aliases]:
            slug = re.sub(r"[^a-z0-9]", "", name.lower().replace("&", "and"))
            if len(slug) >= 2:
                slugs[slug] = canonical
                if slug.endswith("s") and len(slug) > 4:
                    slugs[slug[:-1]] = canonical           # levis -> levi.com
            compact = re.sub(r"[^a-z0-9]", "", name.lower())
            if len(compact) >= 2:
                slugs.setdefault(compact, canonical)       # h&m -> hm
    return slugs


def brand_owner(host, slugs):
    labels = [l for l in host.lower().split(".") if l not in ("www", "www2", "shop", "co", "com",
                                                               "uk", "net", "org", "eu")]
    for label in labels:
        compact = re.sub(r"[^a-z0-9]", "", label)
        if compact in slugs:
            return slugs[compact]
        for slug, canonical in slugs.items():
            if len(slug) >= 6 and slug in compact:
                return canonical
    return None


# --------------------------------------------------------------------------- #
# one page
# --------------------------------------------------------------------------- #
def _host(url):
    return (urlsplit(url).hostname or "").lower().removeprefix("www.")


def _site_type(host, classes):
    for label, domains in classes.items():
        if any(host == d or host.endswith("." + d) for d in domains):
            return label
    return "other"


def _parse_date(value):
    match = re.match(r"(\d{4})-(\d{2})-(\d{2})", str(value or ""))
    if not match:
        return None
    try:
        return datetime(int(match.group(1)), int(match.group(2)), int(match.group(3)))
    except ValueError:
        return None


def _per_1000(count, words):
    return round(1000 * count / words, 3) if words else 0.0


def page_features(ex, page, patterns, slugs, classes):
    """`ex` is one extracted/<page_id>.json; `page` its pages.csv row."""
    url = page["url_key"]
    host = _host(url)
    main = ex.get("text") or ""
    full = ex.get("text_full") or main
    words_main, words_full = len(main.split()), len(full.split())
    title = ex.get("title") or ""
    headings = ex.get("headings") or {}
    counts = ex.get("counts") or {}
    ld = ex.get("jsonld") or {}
    types = set(ld.get("types") or [])
    links = ex.get("links") or []
    external = [l for l in links if l.get("external")]
    author = ex.get("author") or {}
    dates = ex.get("dates") or {}

    brands = brand_counts(full, patterns)
    total_mentions = sum(brands.values())
    shares = [n / total_mentions for n in brands.values()] if total_mentions else []
    owner = brand_owner(host, slugs)
    title_brands = brand_counts(title + " " + " ".join(headings.get("h1") or []), patterns)

    affiliate_links = sum(1 for l in external if any(h in l.get("href", "").lower()
                                                     for h in AFFILIATE_HOSTS)
                          or AFFILIATE_PARAMS.search(l.get("href", "")))
    sponsored_links = sum(1 for l in links if "sponsored" in (l.get("rel") or ""))
    published = _parse_date(dates.get("jsonld_published") or dates.get("meta_published"))
    modified = _parse_date(dates.get("jsonld_modified") or dates.get("meta_modified"))
    seen = _parse_date(page.get("first_collected"))
    newest = max([d for d in (published, modified) if d], default=None)
    has_author = bool(author.get("jsonld") or author.get("meta") or author.get("trafilatura"))
    kind = page_kind(url)
    lowered = set(re.findall(r"[a-z]+", full.lower()))
    site_type = "brand_own_site" if owner and _site_type(host, classes) == "other" \
        else _site_type(host, classes)

    # one page type per page; what the page declares about itself beats the URL pattern
    n_products = int(ld.get("n_products") or 0)
    if types & {"Article", "NewsArticle", "BlogPosting", "Review", "LiveBlogPosting"}:
        page_type = "article"
    elif n_products == 1 and not types & {"ItemList", "CollectionPage"}:
        page_type = "product"
    elif n_products > 1 or types & {"CollectionPage", "ItemList"}:
        page_type = "category"
    else:
        page_type = {"product page": "product", "category/listing": "category",
                     "editorial/article": "article"}.get(kind, "other")
    return {
        # what kind of page
        "is_product_page": int(page_type == "product"),
        "is_category_page": int(page_type == "category"),
        "is_article": int(page_type == "article"),
        "is_other_page": int(page_type == "other"),
        "is_shop_page": int(page_type in ("product", "category")),
        "is_brand_own_site": int(bool(owner)),
        "is_retailer": int(site_type == "retailer"),
        "is_publisher": int(site_type == "publisher"),
        "is_uk_domain": int(host.endswith(".uk")),
        # size and structure
        "words_main": words_main,
        "words_full": words_full,
        "n_h2": len(headings.get("h2") or []),
        "n_lists": int(counts.get("ul", 0)) + int(counts.get("ol", 0)),
        "n_tables": int(counts.get("table", 0)),
        "n_images": int(counts.get("img", 0)),
        "has_faq": int(bool(ld.get("has_faq")) or bool(re.search(r"\bFAQs?\b|frequently asked", full, re.I))),
        # transparency
        "has_author": int(has_author),
        "has_published_date": int(published is not None),
        "has_modified_date": int(modified is not None),
        "age_days": (seen - newest).days if seen and newest else None,
        # structured data
        "has_jsonld": int(bool(types)),
        "has_product_data": int(int(ld.get("n_products") or 0) > 0),
        "has_offer_price_data": int(int(ld.get("n_offers") or 0) > 0),
        "has_rating_data": int(ld.get("rating_value") not in (None, "")),
        # brands
        "brand_mentions": total_mentions,
        "distinct_brands": len(brands),
        "brand_mentions_per_1000": _per_1000(total_mentions, words_full),
        "top_brand_share": round(max(shares), 4) if shares else None,
        "brand_concentration_hhi": round(sum(s * s for s in shares), 4) if shares else None,
        "single_brand_page": int(len(brands) == 1),
        "multi_brand_page": int(len(brands) >= 3),
        "brand_in_title": int(bool(title_brands)),
        # commercial signals
        "price_mentions_per_1000": _per_1000(len(PRICE.findall(full)), words_full),
        "has_prices": int(bool(PRICE.search(full))),
        "affiliate_links": affiliate_links,
        "has_affiliate_links": int(affiliate_links > 0),
        "has_sponsored_links": int(sponsored_links > 0),
        "has_disclosure": int(bool(DISCLOSURE.search(full))),
        # evidence and detail
        "has_first_hand_testing": int(bool(FIRST_HAND.search(full))),
        "measurements_per_1000": _per_1000(len(MEASUREMENT.findall(full)), words_full),
        "has_measurements": int(bool(MEASUREMENT.search(full))),
        "fit_terms_per_1000": _per_1000(len(FIT_TERMS.findall(full)), words_full),
        "need_terms_per_1000": _per_1000(len(NEED_TERMS.findall(full)), words_full),
        "percentages_per_1000": _per_1000(len(PERCENT.findall(full)), words_full),
        "quotes_per_1000": _per_1000(len(QUOTE.findall(main)), words_main),
        "external_links": len(external),
        "recommendation_words": len(lowered & RECOMMENDATION),
        "is_listicle_title": int(bool(LISTICLE.search(title))),
        "uk_terms_per_1000": _per_1000(len(UK_TERMS.findall(full)), words_full),
    }


# --------------------------------------------------------------------------- #
# statistics
# --------------------------------------------------------------------------- #
def _mean(xs):
    return sum(xs) / len(xs) if xs else None


def _median(xs):
    xs = sorted(xs)
    n = len(xs)
    return None if not n else xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2


def _sd(xs):
    if len(xs) < 2:
        return 0.0
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def permutation_p(a, b, rng, rounds=4000):
    """Two-sided p for the difference in means; add-one so p is never exactly 0."""
    observed = abs(_mean(a) - _mean(b))
    pooled, n = a + b, len(a)
    hits = 0
    for _ in range(rounds):
        rng.shuffle(pooled)
        if abs(sum(pooled[:n]) / n - sum(pooled[n:]) / (len(pooled) - n)) >= observed - 1e-12:
            hits += 1
    return (hits + 1) / (rounds + 1)


def benjamini_hochberg(pvalues):
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    q, running = [0.0] * len(pvalues), 1.0
    for rank in range(len(order), 0, -1):
        i = order[rank - 1]
        running = min(running, pvalues[i] * len(pvalues) / rank)
        q[i] = running
    return q


def contrast(cited, uncited, feature_names, seed, rounds=4000):
    """One row per feature: how cited pages differ from uncited ones."""
    rng = random.Random(seed)
    rows = []
    for name in feature_names:
        a = [float(r[name]) for r in cited if r.get(name) not in (None, "")]
        b = [float(r[name]) for r in uncited if r.get(name) not in (None, "")]
        if len(a) < 3 or len(b) < 3:
            continue
        binary = set(a) | set(b) <= {0.0, 1.0}
        ma, mb = _mean(a), _mean(b)
        pooled_sd = math.sqrt((_sd(a) ** 2 + _sd(b) ** 2) / 2)
        rows.append({
            "feature": name, "type": "yes/no" if binary else "number",
            "n_cited": len(a), "n_uncited": len(b),
            "cited": round(ma, 4), "uncited": round(mb, 4),
            "cited_median": None if binary else _median(a),
            "uncited_median": None if binary else _median(b),
            "difference": round(ma - mb, 4),
            # capped at 9.99: perfect separation has no spread to divide by
            "std_difference": (round(max(-9.99, min(9.99, (ma - mb) / pooled_sd)), 3)
                               if pooled_sd else 0.0 if ma == mb else math.copysign(9.99, ma - mb)),
            "p_value": round(permutation_p(a, b, rng, rounds), 4) if ma != mb else 1.0,
        })
    for row, q in zip(rows, benjamini_hochberg([r["p_value"] for r in rows])):
        row["q_value_fdr"] = round(q, 4)
        size = abs(row["std_difference"])
        row["reading"] = (("more in cited" if row["difference"] > 0 else "more in uncited")
                          + (", large" if size >= 0.8 else ", medium" if size >= 0.5
                             else ", small" if size >= 0.2 else ", negligible")
                          + ("" if row["q_value_fdr"] <= 0.10 else "; could be chance"))
    rows.sort(key=lambda r: -abs(r["std_difference"]))
    return rows


# --------------------------------------------------------------------------- #
# samples
# --------------------------------------------------------------------------- #
def pick(candidates, key, n, max_per_site, rng):
    """Best `n` by `key` (ascending), seeded tie-breaks, at most `max_per_site` per website."""
    pool = list(candidates)
    rng.shuffle(pool)
    pool.sort(key=key)
    chosen, per_site = [], Counter()
    for row in pool:
        if per_site[row["host"]] >= max_per_site:
            continue
        chosen.append(row)
        per_site[row["host"]] += 1
        if len(chosen) == n:
            break
    return chosen


def run_features(pages_path, explore_path, out_path, brands_path="config/brands.json",
                 domain_classes_path="config/domain_classes.json", sample=20, seed=20261112,
                 max_per_site=2, rounds=4000):
    pages_path, out = Path(pages_path), Path(out_path)
    brand_config = read_json(brands_path) if brands_path and Path(brands_path).exists() else {}
    classes = read_json(domain_classes_path) if (domain_classes_path
                                                 and Path(domain_classes_path).exists()) else {}
    patterns, slugs = compile_brands(brand_config), brand_slugs(brand_config)

    trail = defaultdict(lambda: {"rows": 0, "cited_rows": 0, "best": None, "best_cited": None,
                                 "prompts": set()})
    for t in read_csv(Path(explore_path) / "source_trail.csv"):
        entry, position = trail[t["url_key"]], int(t["position"])
        entry["rows"] += 1
        entry["prompts"].add(t["prompt_id"])
        entry["best"] = position if entry["best"] is None else min(entry["best"], position)
        if t["cited"] == "1":
            entry["cited_rows"] += 1
            entry["best_cited"] = (position if entry["best_cited"] is None
                                   else min(entry["best_cited"], position))

    rows = []
    for page in read_csv(pages_path / "pages.csv"):
        path = pages_path / "extracted" / f"{page['page_id']}.json"
        info = trail.get(page["url_key"])
        if page.get("status") != "ok" or not path.is_file() or info is None:
            continue
        ex = json.loads(path.read_text(encoding="utf-8"))
        features = page_features(ex, page, patterns, slugs, classes)
        rows.append({
            "page_id": page["page_id"], "url_key": page["url_key"], "host": page["host"],
            "group": "cited" if info["cited_rows"] else "never_cited",
            "responses_seen_in": info["rows"], "responses_cited_in": info["cited_rows"],
            "best_position": info["best"], "best_position_when_cited": info["best_cited"],
            "prompts": ";".join(sorted(info["prompts"])),
            "fetch_method": page.get("fetch_method"), "title": (ex.get("title") or "")[:160],
            **features})
    if not rows:
        raise ValueError("no scraped pages with a search trail; run scrape and explore first")
    feature_names = list(page_features({}, {"url_key": "https://x.example/", "first_collected": ""},
                                       patterns, slugs, classes))
    cited = [r for r in rows if r["group"] == "cited"]
    never = [r for r in rows if r["group"] == "never_cited"]
    write_csv(out / "page_features.csv", rows)

    rng = random.Random(seed)
    usable = lambda r: r["words_full"] >= MIN_WORDS_FOR_SAMPLE                     # noqa: E731
    top_cited = pick([r for r in cited if usable(r)],
                     lambda r: (r["best_position_when_cited"], -r["responses_cited_in"]),
                     sample, max_per_site, rng)
    bottom_never = pick([r for r in never if usable(r)], lambda r: -r["best_position"],
                        sample, max_per_site, rng)
    top_never = pick([r for r in never if usable(r)], lambda r: r["best_position"],
                     sample, max_per_site, rng)
    sample_rows = ([{"sample": "top_cited", **r} for r in top_cited]
                   + [{"sample": "bottom_never_cited", **r} for r in bottom_never]
                   + [{"sample": "top_never_cited", **r} for r in top_never])
    write_csv(out / "sample_pages.csv", sample_rows)

    results = {
        "all": contrast(cited, never, feature_names, seed, rounds),
        "extreme": contrast(top_cited, bottom_never, feature_names, seed + 1, rounds),
        "control": contrast(top_cited, top_never, feature_names, seed + 2, rounds),
    }
    write_csv(out / "contrast_all_cited_vs_never_cited.csv", results["all"])
    write_csv(out / "contrast_top_cited_vs_bottom_never_cited.csv", results["extreme"])
    write_csv(out / "contrast_top_cited_vs_top_never_cited.csv", results["control"])

    def positions(group, field):
        values = sorted(r[field] for r in group)
        return f"{values[0]}-{values[-1]}" if values else "n/a"

    summary = {
        "pages_with_features": len(rows), "cited_pages": len(cited), "never_cited_pages": len(never),
        "sample_size_requested": sample, "seed": seed, "max_per_site": max_per_site,
        "top_cited": {"n": len(top_cited), "positions": positions(top_cited, "best_position_when_cited")},
        "bottom_never_cited": {"n": len(bottom_never), "positions": positions(bottom_never, "best_position")},
        "top_never_cited": {"n": len(top_never), "positions": positions(top_never, "best_position")},
        "note": ("std_difference is the difference in standard-deviation units (0.2 small, "
                 "0.5 medium, 0.8 large). q_value_fdr corrects for testing many features; "
                 "above 0.10 the difference could be chance. The extreme contrast mixes "
                 "citation with search position; trust a feature most when it also shows "
                 "in the control contrast. Pages from one website are not independent."),
    }
    (out / "features_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"features for {len(rows)} pages: {len(cited)} cited, {len(never)} never cited")
    for label, key, a, b in (
            ("ALL cited vs never cited", "all", cited, never),
            (f"TOP {len(top_cited)} cited (positions {summary['top_cited']['positions']}) vs "
             f"BOTTOM {len(bottom_never)} never cited (positions "
             f"{summary['bottom_never_cited']['positions']})", "extreme", top_cited, bottom_never),
            (f"CONTROL: top {len(top_cited)} cited vs TOP {len(top_never)} never cited "
             f"(positions {summary['top_never_cited']['positions']})", "control", top_cited, top_never)):
        print(f"\n{label}")
        print(f"   {'feature':<28}{'cited':>9}{'uncited':>9}{'std diff':>10}{'q':>8}")
        for r in results[key][:12]:
            print(f"   {r['feature']:<28}{r['cited']:>9}{r['uncited']:>9}"
                  f"{r['std_difference']:>10}{r['q_value_fdr']:>8}")
    print(f"\ntables in {out}")
    return summary
