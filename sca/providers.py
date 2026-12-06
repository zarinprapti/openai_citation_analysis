"""Provider adapters.

Each adapter does two things and nothing else:
  ``build_request(config, prompt)`` -> the exact JSON body we will POST
  ``parse(raw)``                    -> a provider-neutral Observation dict

Parsing is deliberately separated from the network call, so a parser bug is
always fixable offline against saved raw responses and never costs money twice.

WHY THESE TWO PROVIDERS
-----------------------
The research question needs a NEGATIVE class: sources the model saw and did
not cite. Only providers that publish their retrieval trace can supply it.

  openai_responses  web_search_call.action.sources  -> retrieved inventory
                    action open_page / find_in_page -> explicit page opens
                    url_citation annotations        -> cited
  gemini_grounding  groundingChunks                 -> retrieved
                    groundingSupports.chunkIndices  -> actually used in the answer

OpenRouter's web plugin is NOT usable here: its annotations contain only the
cited sources, with no field exposing the retrieved-but-uncited remainder.
Using it would leave the negative class empty by construction.
"""

from .urlkey import is_redirect_url, registrable_host, url_display, url_key

OPENAI_ENDPOINT = "https://api.openai.com/v1/responses"
GEMINI_ENDPOINT = ("https://generativelanguage.googleapis.com/v1beta/models/"
                   "{model}:generateContent")


class Source:
    """One document within one response."""

    __slots__ = ("key", "display", "host", "retrieved", "opened", "found", "cited",
                 "retrieved_count", "citation_count", "first_index", "titles",
                 "raw_urls", "needs_resolution", "notes", "inventory_order")

    def __init__(self, key, display):
        self.key, self.display = key, display
        self.host = registrable_host(key)
        self.retrieved = self.opened = self.found = self.cited = 0
        self.retrieved_count = self.citation_count = 0
        self.first_index = None
        self.inventory_order = None
        self.titles, self.raw_urls, self.notes = [], [], []
        self.needs_resolution = 0

    def add_raw(self, url, index=None):
        if url and url not in self.raw_urls:
            self.raw_urls.append(url)
        if index is not None and (self.first_index is None or index < self.first_index):
            self.first_index = index

    def add_title(self, title):
        if title and title not in self.titles:
            self.titles.append(title)

    def as_row(self):
        return {
            "url_key": self.key, "url": self.display, "host": self.host,
            "retrieved": self.retrieved, "opened": self.opened, "found_in_page": self.found,
            "cited": self.cited, "retrieved_count": self.retrieved_count,
            "citation_count": self.citation_count, "first_index": self.first_index,
            "inventory_order": self.inventory_order,
            "tool_titles": self.titles, "raw_urls": self.raw_urls,
            "raw_url_variants": len(self.raw_urls),
            "needs_url_resolution": self.needs_resolution,
            "observed": int(bool(self.retrieved or self.opened or self.found)),
            "source_notes": sorted(set(self.notes)),
        }


class Observation(dict):
    """Provider-neutral parse result."""


def _finish(sources, citations, events, queries, answer, response_flags, warnings):
    """Shared assembly. Eligibility is decided PER SOURCE, never per response."""
    rows = [s.as_row() for s in sources.values()]
    # A response is usable if it produced an answer and any retrieval at all.
    reasons = list(response_flags)
    if not answer.strip():
        reasons.append("no_final_answer")
    if not any(r["observed"] for r in rows):
        reasons.append("no_observed_sources")
    response_usable = not reasons
    for row in rows:
        # A source contributes to the comparison when the response is usable AND
        # we actually recorded exposure for that specific document.
        row["source_usable"] = int(response_usable and row["observed"])
        row["cited_without_exposure"] = int(row["cited"] and not row["observed"])
    return Observation(
        sources=rows, citations=citations, events=events, search_queries=queries,
        answer=answer, response_usable=int(response_usable),
        exclusion_reasons=sorted(set(reasons)), warnings=sorted(set(warnings)),
        n_observed=sum(r["observed"] for r in rows),
        n_cited=sum(r["cited"] for r in rows),
        n_uncited_observed=sum(r["observed"] and not r["cited"] for r in rows),
    )


# --------------------------------------------------------------------------- #
#  OpenAI Responses API + native web_search
# --------------------------------------------------------------------------- #

class OpenAIResponses:
    name = "openai_responses"
    endpoint = OPENAI_ENDPOINT
    key_env = "OPENAI_API_KEY"

    @staticmethod
    def build_request(config, prompt):
        body = {
            "model": config["model"],
            "input": prompt,
            "tools": [{
                "type": "web_search",
                "search_context_size": config["search_context_size"],
                "user_location": {
                    "type": "approximate",
                    "country": config["country"],
                    "timezone": config["timezone"],
                },
            }],
            "tool_choice": config["tool_choice"],
            "include": ["web_search_call.action.sources"],
            "max_output_tokens": config["max_output_tokens"],
            "store": False,
        }
        if config.get("reasoning_effort"):
            body["reasoning"] = {"effort": config["reasoning_effort"]}
        if config.get("max_tool_calls"):
            body["max_tool_calls"] = config["max_tool_calls"]
        return body

    @staticmethod
    def headers(key):
        return {"Authorization": "Bearer " + key, "Content-Type": "application/json"}

    @staticmethod
    def url(config):
        return OPENAI_ENDPOINT

    @staticmethod
    def parse(raw):
        sources, citations, events, queries, warnings = {}, [], [], [], []
        flags = []
        first_queries = {}
        failed_open_keys = set()
        complete_inventory = True
        last_search_keys = []

        def get(url, index=None):
            key = url_key(url)
            if not key:
                return None
            if key not in sources:
                sources[key] = Source(key, url_display(url) or url)
            record = sources[key]
            record.add_raw(url, index)
            return record

        output = raw.get("output")
        if not isinstance(output, list):
            return _finish({}, [], [], [], "", ["output_missing_or_malformed"], warnings)

        messages = []
        for index, item in enumerate(output):
            if not isinstance(item, dict):
                warnings.append("non_dict_output_item")
                continue
            kind = item.get("type")

            if kind == "web_search_call":
                action = item.get("action")
                if not isinstance(action, dict):
                    warnings.append("malformed_action")
                    complete_inventory = False
                    action = {}
                action_type = action.get("type", "unknown")
                if item.get("status") not in (None, "completed"):
                    # Per-call warning only. One failed search must not delete
                    # the other, perfectly good sources in the same response.
                    warnings.append(f"tool_call_status_{item.get('status')}")
                if action_type not in {"search", "open_page", "find_in_page"}:
                    warnings.append(f"unknown_action_{action_type}")
                    complete_inventory = False
                action_queries = action.get("queries")
                if not isinstance(action_queries, list):
                    action_queries = [action["query"]] if action.get("query") else []
                action_queries = [q for q in action_queries if isinstance(q, str)]
                queries.extend(action_queries)
                events.append({"output_index": index, "call_id": item.get("id"),
                               "status": item.get("status"), "action_type": action_type,
                               "query": action.get("query"), "queries": action_queries,
                               "url": action.get("url"), "action": action})

                if item.get("status") != "completed":
                    warnings.append("tool_event_not_completed")
                    if action_type == "open_page":
                        failed = get(action.get("url"), index)
                        if failed:
                            failed_open_keys.add(failed.key)
                    if action_type == "search":
                        complete_inventory = False
                    continue

                inventory = action.get("sources")
                if action_type == "search" and not isinstance(inventory, list):
                    warnings.append("search_call_without_source_inventory")
                    complete_inventory = False
                if action_type == "search":
                    last_search_keys = []      # resolved keys of THIS call, in order
                for entry_position, entry in enumerate(
                    inventory if isinstance(inventory, list) else []):
                    if not isinstance(entry, dict):
                        warnings.append("malformed_source_entry")
                        complete_inventory = False
                        continue
                    record = get(entry.get("url"), index)
                    if record is None:
                        warnings.append("unresolvable_inventory_url")
                        if entry.get("type") == "url" or entry.get("url"):
                            complete_inventory = False
                        continue
                    record.retrieved = 1
                    record.retrieved_count += 1
                    if action_type == "search":
                        last_search_keys.append(record.key)
                    if record.inventory_order is None:
                        # Position within action.sources. OpenAI does NOT document
                        # this as a relevance rank, so it is stored under a name
                        # that does not claim to be one.
                        record.inventory_order = entry_position + 1
                    record.add_title(entry.get("title"))
                    first_queries.setdefault(record.key, action_queries)

                if action_type in {"open_page", "find_in_page"}:
                    record = get(action.get("url"), index)
                    if record is None:
                        warnings.append("unresolvable_page_event_url")
                    elif action_type == "open_page":
                        record.opened = 1
                    else:
                        record.found = 1

            elif kind == "message" and item.get("role") == "assistant":
                messages.append((index, item))

        # Pick the final answer explicitly rather than concatenating every
        # assistant message: reasoning models emit commentary mid-run, and its
        # citations are NOT final-answer citations.
        final = [m for m in messages if m[1].get("phase") == "final_answer"]
        if not final and messages:
            if any(m[1].get("phase") for m in messages):
                flags.append("no_final_answer_phase")
            final = [messages[-1]]
        if len(messages) > 1 and not any(m[1].get("phase") for m in messages):
            warnings.append("multiple_assistant_messages_without_phase")

        parts, offset = [], 0
        for index, item in final:
            if item.get("status") not in (None, "completed"):
                flags.append("final_message_not_completed")
            for content_index, part in enumerate(item.get("content") or []):
                if not isinstance(part, dict) or part.get("type") != "output_text":
                    continue
                text = part.get("text", "")
                # Annotation offsets are relative to THIS part; record the shift so
                # they also address the concatenated answer we store.
                part_offset = offset
                parts.append(text)
                offset += len(text) + 2          # the "\n\n" join below
                annotations = part.get("annotations")
                if not isinstance(annotations, list):
                    warnings.append("annotations_missing")
                    flags.append("citation_metadata_missing")
                    annotations = []
                for annotation in annotations:
                    if not isinstance(annotation, dict) or annotation.get("type") != "url_citation":
                        continue
                    record = get(annotation.get("url"), index)
                    start, end = annotation.get("start_index"), annotation.get("end_index")
                    citations.append({
                        "output_index": index, "content_index": content_index,
                        "url": annotation.get("url"),
                        "url_key": record.key if record else None,
                        "title": annotation.get("title"),
                        "start_index": start, "end_index": end,
                        "answer_start": None if start is None else start + part_offset,
                        "answer_end": None if end is None else end + part_offset,
                    })
                    if record is None:
                        warnings.append("unresolvable_citation_url")
                        flags.append("citation_metadata_unresolvable")
                        continue
                    record.cited = 1
                    record.citation_count += 1

        # ---- appended citation tail ------------------------------------- #
        # Observed in every pilot response (8/8, October 2026): OpenAI appends
        # the URLs that end up cited to the END of the final search call's
        # `sources` list, after the genuine results. Those entries are a copy
        # of the outcome, not an exposure event. Left in, every cited source
        # gains one free "appearance", so any count- or position-based feature
        # (times_served, retrieved_count, "returned by 2+ calls") leaks the
        # citation outcome. We remove exactly that block, only when it matches
        # the cited set exactly, and record that we did.
        cited_keys = {k for k, s in sources.items() if s.cited}
        tail_length, only_in_tail = 0, set()
        n = len(cited_keys)
        if n and len(last_search_keys) >= n:
            tail = last_search_keys[-n:]
            if len(set(tail)) == n and set(tail) == cited_keys:
                tail_length = n
                for key in tail:
                    record = sources[key]
                    record.retrieved_count -= 1
                    record.notes.append("appended_citation_tail_removed")
                    if record.retrieved_count <= 0:
                        # Cited, but its only inventory entry was the appended
                        # copy. Still in the documented inventory, so kept as
                        # retrieved, but flagged: no genuine result position.
                        record.retrieved_count = 0
                        record.inventory_order = None
                        only_in_tail.add(key)

        if raw.get("status") != "completed":
            flags.append(f"response_status_{raw.get('status')}")
        if not any(e["action_type"] == "search" for e in events):
            flags.append("no_search_performed")
        observation = _finish(sources, citations, events, queries,
                              "\n\n".join(parts), flags, warnings)
        observation["inventory_complete"] = int(complete_inventory)
        observation["citation_tail_length"] = tail_length
        observation["citation_tail_detected"] = int(tail_length > 0)
        observation["cited_only_in_citation_tail"] = len(only_in_tail)

        # These are recorded actions, not a complete impression or reading trace.
        # A consulted URL need not have an explicit open action. Successful tool
        # completion does not establish that the entire page was read.
        for row in observation["sources"]:
            row.update({
                "telemetry_tier": "native",
                "serve_title": (row["tool_titles"] or [None])[0],
                "serve_snippet": None,
                "serve_rank": None,           # never returned by this API
                "serve_query": (first_queries.get(row["url_key"]) or [None])[0]
                    if len(first_queries.get(row["url_key"], [])) == 1 else None,
                "source_queries": first_queries.get(row["url_key"], []),
                "inventory_complete": int(complete_inventory),
                "recorded_subset_usable": row["source_usable"],
                "primary_usable": int(row["source_usable"] and complete_inventory),
                "failed_open_attempt_recorded": int(row["url_key"] in failed_open_keys),
                "only_in_citation_tail": int(row["url_key"] in only_in_tail),
                "stage1_eligible": int(row["source_usable"] and complete_inventory and row["retrieved"]),
                "stage1_outcome_opened": row["opened"],
                "stage2_eligible": int(row["source_usable"] and complete_inventory and row["opened"]),
                "stage2_outcome_cited": row["cited"] if row["opened"] else 0,
                "cited_without_open": int(row["cited"] and not row["opened"]),
            })
            # Keep the known subset in the table; primary analyses require a
            # complete returned inventory. No metadata is silently discarded.
            row["source_usable"] = row["primary_usable"]
        if not complete_inventory:
            observation["response_usable"] = 0
            observation["exclusion_reasons"].append("primary_inventory_incomplete")
        observation["n_opened"] = sum(s["opened"] for s in observation["sources"])
        observation["n_served"] = sum(s["retrieved"] for s in observation["sources"])
        return observation


# --------------------------------------------------------------------------- #
#  Google Gemini + Grounding with Google Search
# --------------------------------------------------------------------------- #

class GeminiGrounding:
    name = "gemini_grounding"
    endpoint = GEMINI_ENDPOINT
    key_env = "GEMINI_API_KEY"

    @staticmethod
    def build_request(config, prompt):
        # NOTE: Grounding with Google Search has no user_location equivalent, so
        # `country` cannot be sent. Locale must be carried by the prompt text
        # ("...in the UK"). The study's country setting is still hashed into the
        # protocol id so two locales never pool into one comparison group.
        return {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "tools": [{"google_search": {}}],
            "generationConfig": {"maxOutputTokens": config["max_output_tokens"]},
        }

    @staticmethod
    def headers(key):
        return {"x-goog-api-key": key, "Content-Type": "application/json"}

    @staticmethod
    def url(config):
        return GEMINI_ENDPOINT.format(model=config["model"])

    @staticmethod
    def parse(raw):
        sources, citations, events, queries, warnings = {}, [], [], [], []
        flags = []
        candidates = raw.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            return _finish({}, [], [], [], "", ["no_candidates"], warnings)
        candidate = candidates[0]
        if candidate.get("finishReason") not in (None, "STOP"):
            flags.append(f"finish_reason_{candidate.get('finishReason')}")

        parts = [p.get("text", "") for p in (candidate.get("content") or {}).get("parts", [])
                 if isinstance(p, dict) and "text" in p]
        answer = "".join(parts)

        meta = candidate.get("groundingMetadata") or {}
        queries = list(meta.get("webSearchQueries") or [])
        chunks = meta.get("groundingChunks")
        if not isinstance(chunks, list):
            flags.append("grounding_chunks_missing")
            chunks = []

        index_to_key = {}
        for position, chunk in enumerate(chunks):
            web = (chunk or {}).get("web") or {}
            raw_uri = web.get("uri")
            key = url_key(raw_uri)
            if not key:
                warnings.append("unresolvable_grounding_chunk")
                continue
            if key not in sources:
                sources[key] = Source(key, url_display(raw_uri) or raw_uri)
            record = sources[key]
            record.add_raw(raw_uri, position)
            record.retrieved = 1
            record.retrieved_count += 1
            record.add_title(web.get("title"))
            # Google returns redirect wrappers; the real publisher URL must be
            # resolved before any domain-level feature is trusted.
            if is_redirect_url(raw_uri):
                record.needs_resolution = 1
                record.notes.append("redirect_uri_requires_resolution")
            index_to_key[position] = key
            events.append({"output_index": position, "call_id": None, "status": "completed",
                           "action_type": "search", "query": None, "url": raw_uri})

        supports = meta.get("groundingSupports")
        if not isinstance(supports, list):
            if chunks:
                warnings.append("grounding_supports_missing")
            supports = []
        for support in supports:
            segment = (support or {}).get("segment") or {}
            for chunk_index in (support or {}).get("groundingChunkIndices") or []:
                key = index_to_key.get(chunk_index)
                if key is None:
                    warnings.append("support_references_unknown_chunk")
                    continue
                record = sources[key]
                record.cited = 1
                record.citation_count += 1
                citations.append({
                    "output_index": chunk_index, "content_index": 0,
                    "url": record.display, "url_key": key,
                    "title": record.titles[0] if record.titles else None,
                    "start_index": segment.get("startIndex", 0),
                    "end_index": segment.get("endIndex"),
                    "answer_start": segment.get("startIndex", 0),
                    "answer_end": segment.get("endIndex"),
                })
        if not chunks:
            flags.append("no_search_performed")
        observation = _finish(sources, citations, events, queries, answer, flags, warnings)
        for row in observation["sources"]:
            # Gemini exposes retrieved vs used, but has no page-opening stage at
            # all, so stage 1 does not exist for this provider.
            row.update({"telemetry_tier": "grounding", "serve_snippet": "",
                        "serve_rank": row["inventory_order"], "serve_query": "",
                        "serve_title": (row["tool_titles"] or [""])[0],
                        "stage1_eligible": 0, "stage2_eligible": row["retrieved"],
                        "stage2_outcome_cited": row["cited"],
                        "cited_without_open": 0})
        observation["n_served"] = sum(s["retrieved"] for s in observation["sources"])
        return observation


PROVIDERS = {p.name: p for p in (OpenAIResponses, GeminiGrounding)}
