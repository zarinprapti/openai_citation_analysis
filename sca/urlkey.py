"""Conservative URL identity. Nontrivial equivalence requires reviewed aliases.

Preserve schemes, subdomains, path encoding, trailing slashes and semantic query
parameters. An apparent AMP/mobile/redirect variant is not proof of equivalence.
"""

from urllib.parse import unquote, urlsplit, urlunsplit

# Google's grounding API hands back redirect links, not publisher URLs.
REDIRECT_HOSTS = {
    "vertexaisearch.cloud.google.com",
    "grounding-api-redirect.googleapis.com",
}


def is_redirect_url(url):
    """True for provider redirect wrappers that must be resolved before analysis."""
    try:
        host = (urlsplit(url).hostname or "").lower()
    except ValueError:
        return False
    return host in REDIRECT_HOSTS


def _clean_query(query):
    kept = []
    for component in query.split("&"):
        key = unquote(component.split("=", 1)[0]).lower()
        if key.startswith("utm_") or key in {"gclid", "dclid", "fbclid", "msclkid"}:
            continue
        kept.append(component)
    return "&".join(kept)


def url_key(url):
    """Document key; unsafe/invalid web URLs return None."""
    if not isinstance(url, str) or not url.strip():
        return None
    try:
        parts = urlsplit(url.strip())
    except ValueError:
        return None
    if parts.scheme.lower() not in {"http", "https"}:
        return None
    host = (parts.hostname or "").lower().rstrip(".")
    if not host or "." not in host:
        return None
    if parts.username or parts.password:
        return None
    try:
        parts.port
    except ValueError:
        return None
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), parts.path or "/",
                       _clean_query(parts.query), ""))


def url_display(url):
    """Conservative canonical form, kept so a human reviewer can open the page."""
    if not isinstance(url, str):
        return None
    try:
        parts = urlsplit(url.strip())
    except ValueError:
        return None
    if parts.scheme.lower() not in {"http", "https"} or not parts.hostname:
        return None
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(),
                       parts.path or "/", _clean_query(parts.query), ""))


def registrable_host(key):
    """Best-effort site identity for clustering. Not a full public-suffix parse."""
    host = urlsplit(key).hostname or ""
    bits = host.split(".")
    two_level = {"co", "com", "org", "net", "gov", "ac", "edu"}
    if len(bits) >= 3 and bits[-2] in two_level:
        return ".".join(bits[-3:])
    return ".".join(bits[-2:]) if len(bits) >= 2 else host


# --------------------------------------------------------------------------- #
#  Duplicate-candidate detection (QA addition)
# --------------------------------------------------------------------------- #
#
# `url_key` above is deliberately conservative: it will not merge two URLs
# unless they are obviously the same string. That is the right default, because
# a wrong merge silently fuses two documents' outcomes.
#
# But conservatism has a failure mode of its own. If https://a.com/x and
# https://www.a.com/x/ are the same article, leaving them apart manufactures one
# fake "consulted but never cited" row and one fake "cited" row -- the exact
# artefact this study is trying to measure. `near_duplicates.csv` cannot warn
# about it, because it only lists variants that DID collapse.
#
# `comparison_key` is the aggressive form used ONLY to generate review
# candidates. It never becomes the analysis key. It answers: "which pairs should
# a human look at before I report a denominator?"

_INDEX_LEAVES = {"index.html", "index.htm", "index.php", "default.aspx"}


def comparison_key(url):
    """Aggressive normalisation, used only to PROPOSE pairs for human review."""
    key = url_key(url)
    if not key:
        return None
    parts = urlsplit(key)
    host = (parts.hostname or "").lower().rstrip(".")
    for prefix in ("www.", "amp.", "m."):
        if host.startswith(prefix) and host.count(".") >= 2:
            host = host[len(prefix):]
            break
    path = unquote(parts.path or "/")
    while "//" in path:
        path = path.replace("//", "/")
    leaf = path.rsplit("/", 1)[-1].lower()
    if leaf in _INDEX_LEAVES:
        path = path[: -len(leaf)]
    for suffix in ("/amp/", "/amp", ".amp"):
        if path.lower().endswith(suffix) and len(path) > len(suffix):
            path = path[: -len(suffix)]
            break
    if len(path) > 1:
        path = path.rstrip("/")
    query = "&".join(sorted(p for p in parts.query.split("&") if p))
    return urlunsplit(("https", host, path or "/", query, ""))


def duplicate_candidates(url_keys):
    """Group DISTINCT analysis keys that may be one document.

    Returns rows for human review. Nothing is merged automatically; confirmed
    pairs go into an alias map that `analyse --aliases` applies explicitly.
    """
    groups = {}
    for key in url_keys:
        groups.setdefault(comparison_key(key) or key, set()).add(key)
    rows = []
    for shared, members in sorted(groups.items()):
        if len(members) > 1:
            rows.append({
                "comparison_key": shared,
                "n_distinct_analysis_keys": len(members),
                "analysis_keys": sorted(members),
                "action": ("REVIEW: open each URL. If they are the same document, add an "
                           "alias entry and re-run analyse --aliases. If not, ignore."),
            })
    return rows
