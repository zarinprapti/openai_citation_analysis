"""Study configuration, planning and the frozen protocol.

A batch is immutable once planned. Editing the config afterwards can only
create a NEW batch, so a table can never silently mix two protocols.
"""

import hashlib
import json
import random
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from . import instrumented as _instrumented

_instrumented.register()  # make 'instrumented_agent' selectable in study.json
from .providers import PROVIDERS

SCHEMA = "sca-v2"

REQUIRED = {"study_name", "provider", "model", "tool_choice", "country", "timezone",
            "search_context_size", "max_output_tokens", "repeats_per_prompt",
            "schedule_seed", "prompts"}
OPTIONAL = {"reasoning_effort", "max_tool_calls", "notes", "arm",
            "search_backend", "max_steps", "max_page_chars"}


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def digest(value):
    blob = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()[:20]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def validate(config):
    missing = REQUIRED - config.keys()
    unknown = config.keys() - REQUIRED - OPTIONAL
    if missing:
        raise ValueError(f"study config is missing: {sorted(missing)}")
    if unknown:
        raise ValueError(f"study config has unknown keys: {sorted(unknown)}")
    if config["provider"] not in PROVIDERS:
        raise ValueError(f"provider must be one of {sorted(PROVIDERS)}")
    if config["tool_choice"] not in {"auto", "required"}:
        raise ValueError("tool_choice must be 'auto' or 'required'")
    if config["search_context_size"] not in {"low", "medium", "high"}:
        raise ValueError("search_context_size must be low, medium or high")
    if config.get("reasoning_effort") not in {None, "none", "low", "medium", "high", "xhigh"}:
        raise ValueError("reasoning_effort must be none/low/medium/high/xhigh")
    if not isinstance(config["model"], str) or "/" in config["model"]:
        raise ValueError("use a direct provider model id, not an openrouter-style 'vendor/model'")
    if not isinstance(config["country"], str) or len(config["country"]) != 2:
        raise ValueError("country must be a two-letter code, e.g. GB")
    for key in ("max_output_tokens", "repeats_per_prompt"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if config.get("max_tool_calls") is not None:
        if type(config["max_tool_calls"]) is not int or config["max_tool_calls"] < 1:
            raise ValueError("max_tool_calls must be a positive integer or null")
    if not config["prompts"]:
        raise ValueError("add at least one prompt")
    seen = set()
    for prompt in config["prompts"]:
        if set(prompt) != {"id", "text"}:
            raise ValueError("each prompt needs exactly 'id' and 'text'")
        if not prompt["id"] or not prompt["text"].strip():
            raise ValueError("prompt id and text must be non-empty")
        if prompt["id"] in seen:
            raise ValueError(f"duplicate prompt id: {prompt['id']}")
        seen.add(prompt["id"])
    # Limits define a protocol; no universal minimum guarantees a complete
    # response or a realistic browsing session. Inspect observed completion.
    return config


def protocol_id(config):
    """Hash every setting that could change behaviour, not just the request body.

    Hashing only the body would let two configs that differ in a field a given
    provider ignores (Gemini has no user_location, for example) share one
    protocol id, and their rows would then silently pool into one comparison
    group. Settings are part of the protocol whether or not the provider reads
    them, so they all go into the hash.
    """
    provider = PROVIDERS[config["provider"]]
    body = provider.build_request(config, "")
    body.pop("input", None)
    body.pop("contents", None)
    settings = {k: v for k, v in sorted(config.items()) if k not in {
        "prompts", "study_name", "repeats_per_prompt", "schedule_seed", "notes"}}
    return digest({"schema": SCHEMA, "provider": provider.name,
                   "endpoint": provider.url(config), "request": body, "settings": settings})


def plan(config_path, batch_path):
    config = validate(read_json(config_path))
    batch = Path(batch_path)
    if (batch / "manifest.json").exists():
        raise ValueError(f"batch already exists: {batch}. Use 'collect' or choose a new --batch.")
    trials = [
        {"trial_id": str(uuid4()), "prompt_id": p["id"], "prompt": p["text"],
         "prompt_hash": digest(p["text"]), "repeat": r}
        for p in config["prompts"] for r in range(1, config["repeats_per_prompt"] + 1)
    ]
    random.Random(config["schedule_seed"]).shuffle(trials)
    manifest = {"schema": SCHEMA, "batch_id": str(uuid4()), "created_at": now(),
                "protocol_id": protocol_id(config), "config": config, "trials": trials}
    write_json(batch / "manifest.json", manifest)
    return manifest


def load_manifest(batch):
    manifest = read_json(Path(batch) / "manifest.json")
    if manifest.get("schema") != SCHEMA:
        raise ValueError(f"{batch}: not an {SCHEMA} batch")
    validate(manifest["config"])
    config = manifest["config"]
    provider = PROVIDERS[config["provider"]]
    old_body = provider.build_request(config, "")
    old_body.pop("input", None)
    old_body.pop("contents", None)
    legacy_id = digest({"schema": SCHEMA, "provider": provider.name,
                       "endpoint": provider.url(config), "request": old_body,
                       "settings": {k: v for k, v in sorted(config.items())
                                    if k not in {"prompts", "study_name"}}})
    if manifest["protocol_id"] not in {protocol_id(config), legacy_id}:
        raise ValueError(f"{batch}: frozen protocol no longer matches its config; plan a new batch")
    for trial in manifest["trials"]:
        if trial["prompt_hash"] != digest(trial["prompt"]):
            raise ValueError(f"{batch}: a frozen prompt was edited; plan a new batch")
    return manifest
